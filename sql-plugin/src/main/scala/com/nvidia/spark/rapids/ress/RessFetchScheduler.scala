/*
 * Copyright (c) 2026, NVIDIA CORPORATION.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

package com.nvidia.spark.rapids.ress

import scala.collection.mutable

/** One reduce-side source: a peer (or the local node) this reducer pulls from. */
case class SourceRequest(id: Int, totalBytes: Long)

/** What the scheduler wants done. The scheduler decides; the caller performs the I/O, so the
 *  decision logic stays free of Spark and RESS types and can be driven directly in a test. */
sealed trait FetchAction
/** Open a stream to this source (today: `fetchAndDecode`). */
case class IssueSource(source: SourceRequest) extends FetchAction
/** Ask an already-open source for its next chunk (today: `fetchNextChunk`). */
case class FetchNext(sourceId: Int) extends FetchAction

/**
 * Decides which reduce-side sources to fetch from, and when.
 *
 * <p>Extracted from `RessShuffleReader.read()`, which was 370 lines with every piece of this
 * state as a local closing over `TaskContext` — so none of it could be exercised without booting
 * Spark (FR-042, FR-044).
 *
 * <p><b>This class is deliberately behavior-preserving.</b> It reproduces what the reader does
 * today, including the two properties known to be wrong:
 *
 *  1. (FIXED by T021) A source is re-armed the moment its chunk lands: [[onChunkReady]] returns the
 *     next request, already reserved, so depth no longer waits on the consumer.
 *  2. (FIXED by T084) Depth is decided from BYTES owed against the single reduce budget, never from
 *     a count of outstanding chunks -- FR-046. A count window bounds no memory.
 *
 * The seam these tests describe is the scheduler/caller contract: anything this class reserves,
 * the caller MUST perform or abort, or the consumer hangs on a phantom in-flight request.
 *
 * <p>Admission mirrors the current `issueUpToBudget`: sources are admitted in order while they fit
 * the budget, with a >=1 guarantee so a single source larger than the whole budget still starts
 * (it then streams chunk by chunk). Budget is released when a source drains.
 */
class RessFetchScheduler(
    sources: Seq[SourceRequest],
    budget: RessRecvBudget,
    val taskAttemptId: Long = 0L,
    val chunkEstimateBytes: Long = Long.MaxValue,
    /** Bytes reserved before each chunk request (FR-056). Defaults to 0 for tests and for the
     *  unshared single-task case, where there is nothing to bound against. */
    val chunkReserveBytes: Long = 0L) {

  require(chunkEstimateBytes > 0, "chunkEstimateBytes must be > 0")

  /** Convenience for the single-task case and for tests that do not care about sharing. */
  def this(sources: Seq[SourceRequest], budgetBytes: Long, chunkEstimateBytes: Long) =
    this(sources, new UnsharedRecvBudget(budgetBytes), 0L, chunkEstimateBytes)
  def this(sources: Seq[SourceRequest], budgetBytes: Long) =
    this(sources, new UnsharedRecvBudget(budgetBytes), 0L, Long.MaxValue)

  def budgetBytes: Long = budget.limitBytes

  private val pending = mutable.Queue(sources: _*)
  private val issuedBytesBySource = mutable.Map.empty[Int, Long]
  private val inFlight = mutable.Map.empty[Int, Int].withDefaultValue(0)
  private val received = mutable.Map.empty[Int, Long].withDefaultValue(0L)
  private val drained = mutable.Set.empty[Int]
  /** Actions handed out by tick() but not yet confirmed, so repeated ticks do not double-count. */
  private val proposed = mutable.Map.empty[FetchAction, Int]

  /** Bytes reserved by sources that have been opened and not yet drained. */
  def issuedBytes: Long = issuedBytesBySource.values.sum

  /** Chunk requests outstanding across all sources. */
  def inFlightRequests: Int = inFlight.values.sum

  /** Bytes delivered per source so far — the per-source progress SC-014 needs, and what
   *  `RessGauges.setFetchBudgetGauges` should publish (T023). */
  def perSourceProgress: Map[Int, Long] = received.toMap

  /** Sources that are open, not drained, and have nothing outstanding. With budget available
   *  these are being starved — the FR-041 condition. */
  def starvedSources: Seq[Int] =
    issuedBytesBySource.keys.filter(id => !drained.contains(id) && inFlight(id) == 0).toSeq.sorted

  def openSources: Seq[Int] = issuedBytesBySource.keys.filterNot(drained.contains).toSeq.sorted
  /** Human-readable state, for diagnosing a reader that cannot make progress. */
  def stateSummary: String =
    s"pending=[${pending.map(_.id).mkString(",")}] " +
    s"open=[${openSources.mkString(",")}] " +
    s"inFlight={${inFlight.filter(_._2 != 0).map { case (k, v) => s"$k->$v" }.mkString(",")}} " +
    s"proposed={${proposed.map { case (k, v) => s"$k->$v" }.mkString(",")}} " +
    s"drained=[${drained.toSeq.sorted.mkString(",")}] isDone=$isDone"

  /**
   * How many chunk requests this source's ALREADY-RESERVED bytes justify.
   *
   * <p>Byte-driven, never a chunk count (FR-046). Admission reserved the source's whole size, so
   * every byte still owed is already paid for and needs no further budget. A count window was
   * rejected because N chunks of unspecified size bound no memory at all -- Constitution II.
   * `chunkEstimateBytes` is what converts owed bytes into a number of requests; at its default of
   * Long.MaxValue this yields one outstanding request, the historical behaviour.
   */
  /** The size each source DECLARED up front. This is the only honest denominator for "how much of
   *  this source is still coming": the reservation is what was granted, which under partial
   *  admission is deliberately less. */
  private val declaredBytesBySource: Map[Int, Long] =
    sources.map(sr => sr.id -> sr.totalBytes).toMap

  private val chunksSeen = mutable.Map.empty[Int, Int].withDefaultValue(0)
  /** Chunks received but not yet consumed. `inFlight` counts requests issued and not yet CONSUMED,
   *  so requests actually outstanding on the wire are `inFlight - arrived`. Keeping these separate
   *  is what lets the next fetch be issued the moment a chunk lands, instead of waiting for the
   *  task thread to come back from compute (FR-053.3). */
  private val arrived = mutable.Map.empty[Int, Int].withDefaultValue(0)

  // Observable for SC-014 (T088). Registration is weak, so a missed close costs a stale slot
  // rather than leaking this scheduler for the executor's lifetime. Registered after every field
  // of this class is initialized: the metrics reporter thread reads a registered scheduler at once, and
  // reading it mid-construction threw NullPointerException on issuedBytesBySource (f131).
  RessSchedulerRegistry.register(this)

  /** FR-056: never request bytes you have not reserved.
   *
   *  A chunk request may return up to `SERVE_MAX_CHUNK_BYTES`, and `onChunkReady` accounts whatever
   *  actually arrives via `budget.expand`, which cannot refuse -- the bytes are already in host
   *  memory when it is called. So the ONLY place the bound can be enforced is here, before the
   *  request goes out.
   *
   *  Measured 2026-08-27 (application_1787842084579_0039): without this gate three tasks grew from
   *  4MiB floors to ~3.2GB each, taking `used` to 9722570889 against a limit of 8589934592 -- 113%,
   *  with discrepancyBytes=0, so real budget rather than a leak. Free budget was then negative and
   *  the 11 waiters behind them could not be admitted by any rule.
   *
   *  Refusing here is safe and is NOT a stall: the task keeps whatever is already on the wire,
   *  consumes it, releases, and re-arms on the next tick. Refusing to PREFETCH is not refusing to
   *  progress.
   */
  private def canReserveForRequest(id: Int): Boolean = {
    if (chunkReserveBytes <= 0L) return true          // unshared / tests: nothing to bound
    // Remaining must be measured against the source's DECLARED SIZE, not against
    // `issuedBytesBySource`. The reservation is only what has been GRANTED so far, and under
    // partial admission a source routinely receives more than it has reserved -- that is the whole
    // point of `expand`. Using the reservation made `remaining` negative, `math.max(1L, ...)`
    // collapsed it to ONE BYTE, and the gate then authorised every request while reserving nothing.
    // Measured 2026-08-27 (application_1787842084579_0046): usedBytes=11385332120 against
    // limitBytes=8589934592 -- 132%, WORSE than with no gate at all, with four holders near 3GB.
    val declared = declaredBytesBySource.getOrElse(id, 0L)
    val remainingOfSource = math.max(0L, declared - received(id))
    if (remainingOfSource <= 0L) return true          // nothing left to receive; the ask is a probe

    // PER-SOURCE PROGRESS GUARANTEE (FR-078). A source with NOTHING on the wire must always be
    // allowed one request, whether or not the reservation succeeds.
    //
    // Without this the gate wedges permanently. `expand()` cannot refuse bytes that are already in
    // host memory, so `used` can drift just past `limitBytes` -- measured 77 times in
    // application_1787842084579_0095, e.g. usedBytes=8616181517 against limitBytes=8589934592.
    // From that moment `tryReserveNoWait` can NEVER succeed, because it requires
    // used + bytes <= limitBytes. So no request is ever issued again, no chunk ever arrives, and
    // every reader blocks forever in `completedReady.take()`. The budget reported waiters=0
    // throughout, because those tasks are stuck on the CHUNK QUEUE, not on the budget -- which is
    // why this looked like a budget that was behaving.
    //
    // Granting one request per starved source is bounded: at most one in-flight chunk per open
    // source, which is the depth `chunksWanted` already guarantees. It is the same rule as FR-050b
    // (a holder never blocks) expressed at the request level.
    if (inFlight.getOrElse(id, 0) <= 0) {
      val need = math.min(chunkReserveBytes, remainingOfSource)
      budget.expand(taskAttemptId, need)              // account it honestly, even over the bound
      issuedBytesBySource(id) = issuedBytesBySource.getOrElse(id, 0L) + need
      return true
    }

    val need = math.min(chunkReserveBytes, remainingOfSource)
    budget.tryReserveNoWait(taskAttemptId, need) && {
      issuedBytesBySource(id) = issuedBytesBySource.getOrElse(id, 0L) + need
      true
    }
  }

  private def chunksWanted(id: Int): Int = {
    // Owed is measured against the source's DECLARED size, not its current reservation.
    //
    // These were the same number while a reservation covered the whole source. Under FR-071 the
    // reservation is released chunk by chunk as bytes are consumed, so it now tracks bytes in
    // FLIGHT -- deriving prefetch depth from it would shrink depth every time a chunk landed,
    // which is the opposite of what should happen. How much is still coming is a property of the
    // source, not of what happens to be reserved this instant.
    val owed = declaredBytesBySource.getOrElse(id, issuedBytesBySource.getOrElse(id, 0L)) -
      received(id)
    // An OPEN source always justifies at least one request, even at zero bytes owed. It only
    // learns it is finished by being asked: the end arrives as isLast, or as the StreamEnded that
    // the server documents as the expected "trailing prefetch past the final chunk". Returning 0
    // here stranded every zero-byte source on the cluster -- 7 sources open, nothing in flight,
    // isDone false forever. Bytes may only ADD depth above this baseline, never remove it.
    if (owed <= 0) 1
    else if (chunkEstimateBytes >= owed) 1
    else {
      // chunkEstimateBytes < owed here, so this cannot overflow for any realistic shuffle size.
      val n = (owed + chunkEstimateBytes - 1) / chunkEstimateBytes
      math.max(1, math.min(n, Int.MaxValue.toLong).toInt)
    }
  }

  def isDone: Boolean =
    pending.isEmpty && proposed.isEmpty && issuedBytesBySource.keys.forall(drained.contains)

  /**
   * Decide what should happen now. Returns the actions the caller should perform; performing them
   * is the caller's job, so this stays pure and deterministic.
   *
   * <p>Order matches the reader: re-arm already-open sources first, then admit new ones.
   */
  def tick(): Seq[FetchAction] = {
    val actions = mutable.ArrayBuffer.empty[FetchAction]

    // Top open sources up to their allowance, counting anything already proposed but not yet
    // confirmed so two ticks in a row do not ask for the same slot twice.
    openSources.foreach { id =>
      val outstanding = inFlight(id) + proposed.getOrElse(FetchNext(id), 0)
      // A source that has not yet delivered a chunk has NO OPEN STREAM, so it cannot be asked to
      // continue: the reader has no stream id and must reject the action. Depth may only grow
      // once the first chunk has come back. Proposing a second request before then threw
      // "scheduler asked to continue source N but no stream is open for it" across a whole
      // cluster run the first time a depth above 1 was actually used.
      val allowed = if (chunksSeen(id) == 0) 1 else chunksWanted(id)
      (0 until (allowed - outstanding)).foreach(_ => actions += FetchNext(id))
    }

    // Then propose admissions. `speculative` accumulates what earlier proposals in THIS tick would
    // consume, so one tick cannot over-propose past the budget. The >=1 progress guarantee applies
    // only when nothing is held and nothing is already proposed -- otherwise every source looks
    // admissible and the budget stops being a bound.
    var speculative = 0L
    var proposedAny = proposed.keys.exists(_.isInstanceOf[IssueSource])
    pending.foreach { src =>
      if (!proposed.contains(IssueSource(src))) {
        val nothingOutstanding = budget.usedBytes == 0L && speculative == 0L && !proposedAny
        val fits = budget.wouldFit(taskAttemptId, speculative + src.totalBytes)
        if (nothingOutstanding || fits) {
          speculative += src.totalBytes
          proposedAny = true
          actions += IssueSource(src)
        }
      }
    }

    actions.foreach(a => proposed(a) = proposed.getOrElse(a, 0) + 1)
    actions.toSeq
  }

  /**
   * The caller performed `action`. Only now is it counted.
   *
   * <p>Confirm-back exists because the previous contract mutated state inside `tick()` and handed
   * back work the caller might not perform. A dropped action left a permanent phantom in-flight,
   * `isDone` never became true, and the consumer blocked forever — a real deadlock on a cluster.
   */
  def onIssued(action: FetchAction): Boolean = {
    unpropose(action)
    action match {
      case IssueSource(src) =>
        if (budget.tryAcquire(taskAttemptId, src.totalBytes)) {
          pending.dequeueFirst(_.id == src.id)
          issuedBytesBySource(src.id) = src.totalBytes
          inFlight(src.id) += 1
          true
        } else {
          false   // budget refused between decide and reserve; the next tick decides again
        }
      case FetchNext(id) =>
        if (issuedBytesBySource.contains(id) && !drained.contains(id)) {
          inFlight(id) += 1
          true
        } else {
          false
        }
    }
  }

  /** The caller never attempted `action`. Nothing was reserved, so only the proposal is dropped. */
  def onIssueFailed(action: FetchAction): Unit = unpropose(action)

  /**
   * The caller reserved `action` via [[onIssued]] and then failed to perform it. Undo the
   * reservation, or the source keeps a phantom in-flight forever and the consumer hangs.
   */
  def onIssueAborted(action: FetchAction): Unit = action match {
    case IssueSource(src) =>
      if (issuedBytesBySource.contains(src.id)) {
        inFlight(src.id) = math.max(0, inFlight(src.id) - 1)
        issuedBytesBySource.remove(src.id).foreach(budget.release(taskAttemptId, _))
        pending.enqueue(src)
      }
    case FetchNext(id) =>
      inFlight(id) = math.max(0, inFlight(id) - 1)
  }

  private def unpropose(action: FetchAction): Unit = {
    val n = proposed.getOrElse(action, 0)
    if (n <= 1) proposed.remove(action) else proposed(action) = n - 1
  }

  /**
   * A chunk arrived. `isLast` drains the source and releases its budget.
   *
   * <p>Returns nothing: the caller ticks and confirms. Returning actions here was what coupled
   * decision to commit in the first place.
   */
  /**
   * A chunk has ARRIVED on the wire; the consumer has not looked at it yet.
   *
   * <p>Called from the network completion callback, NOT the task thread. Issuing the next fetch
   * here is what decouples transfer from compute: previously every fetch was issued from inside
   * `fill()`, so while the consumer computed -- measured at 89% of a task's reduce time -- no new
   * request went out at all and the reduce byte budget sat untouched (`budgetWaitMs` 0).
   *
   * <p>Deliberately does NO byte accounting: `received`, `drained` and the budget are still
   * updated by [[onChunkReady]] when the consumer actually takes the chunk, so the budget keeps
   * measuring bytes held rather than bytes delivered.
   */
  def onChunkArrived(sourceId: Int): Seq[FetchAction] = {
    if (!issuedBytesBySource.contains(sourceId) || drained.contains(sourceId)) return Nil
    // INVARIANT: `arrived` counts chunks that have landed but are NOT yet consumed, so it can
    // never exceed the number of outstanding requests. If it already equals inFlight this
    // announcement is for a chunk onChunkReady has ALREADY accounted for -- counting it again
    // creates a phantom that nothing pairs off, and inFlight drifts away from the real
    // outstanding futures for the rest of the task. The reader arms before publishing so this
    // should not happen; the guard means a future reordering degrades to a missed prefetch
    // instead of a stranded reader.
    if (arrived(sourceId) >= inFlight(sourceId)) return Nil
    arrived(sourceId) += 1
    // NOT chunksSeen here: onChunkReady counts this same chunk. Counting in both double-counts.
    // Do NOT discount `arrived` here. A chunk that has landed but is not yet consumed still
    // occupies host memory, so it must still count against depth. Subtracting it made depth
    // RAMP WITHOUT BOUND: chunksWanted derives from `owed = issued - received`, and `received`
    // only advances on CONSUMPTION, so while the task computes, every arrival shrank onWire
    // while chunksWanted stayed large -- each arrival armed one more request, whose arrival
    // armed one more, up to owed/chunkEstimateBytes (dozens) per source across 8 sources per
    // task. On the cluster that queued the executor's dispatch pools hard enough to take q21
    // from 18.4s to 67.9s with 195s tasks; it hid locally because small sources make
    // chunksWanted 1. `arrived` remains ONLY to detect double-arming in onChunkReady.
    val onWire = inFlight(sourceId) + proposed.getOrElse(FetchNext(sourceId), 0)
    if (onWire < chunksWanted(sourceId) && canReserveForRequest(sourceId)) {
      inFlight(sourceId) += 1
      Seq(FetchNext(sourceId))
    } else {
      Nil
    }
  }

  def onChunkReady(sourceId: Int, bytes: Long, isLast: Boolean): Seq[FetchAction] = {
    if (!issuedBytesBySource.contains(sourceId)) {
      // A LATE arrival for a source that has already drained. With a prefetch depth above 1 there
      // are several requests outstanding when the final chunk lands; isLast retires the source and
      // the stragglers arrive afterwards. That is expected -- the server documents the trailing
      // fetch past the last chunk -- so account for it and move on. Failing here killed every
      // reduce task the first time a depth above 1 ran on a cluster.
      inFlight(sourceId) = math.max(0, inFlight(sourceId) - 1)
      if (arrived(sourceId) > 0) arrived(sourceId) -= 1
      return Nil
    }
    inFlight(sourceId) = math.max(0, inFlight(sourceId) - 1)
    // If this chunk was already announced by onChunkArrived, arming was done there and MUST NOT
    // happen again here, or every chunk would arm twice and depth would drift upward.
    val cameFromArrival = arrived(sourceId) > 0
    if (cameFromArrival) arrived(sourceId) -= 1
    received(sourceId) += bytes
    chunksSeen(sourceId) += 1
    // The reservation came from the map-output size, an ESTIMATE. If more arrived than that, this
    // task is already holding the extra, so grow the reservation against the same budget (FR-046)
    // to keep the executor-wide total honest. Done before the isLast branch so the release below
    // gives back exactly what is held.
    val reserved = issuedBytesBySource.getOrElse(sourceId, 0L)
    if (received(sourceId) > reserved) {
      budget.expand(taskAttemptId, received(sourceId) - reserved)
      issuedBytesBySource(sourceId) = received(sourceId)
    }
    if (isLast) {
      drained += sourceId
      issuedBytesBySource.remove(sourceId).foreach(budget.release(taskAttemptId, _))
      Nil
    } else {
      // FR-071: the budget tracks bytes RESIDENT IN FLIGHT, not whole sources.
      //
      // Releasing only at `isLast` means a 3313733561-byte source is held in full until its very
      // last chunk lands. Two such tasks then own 6.6GB of an 8.59GB budget and everything else
      // queues behind them -- the shape in EVERY stall captured for this feature
      // (0039/0042/0046/0051/0052/0053: consistently two holders at 3.2-3.58GB).
      //
      // This chunk has arrived and been handed to the consumer, so the bytes it reserved are no
      // longer in flight and must go back. What the task still needs reserved is what is still ON
      // THE WIRE, which `canReserveForRequest` reserves per request. Budget then reflects
      // concurrent transfer, which is the thing it exists to bound.
      // Release the WHOLE reservation this source still holds, not one chunk's worth.
      //
      // The expand above sets `issuedBytesBySource(sourceId) = received(sourceId)`, which is the
      // CUMULATIVE bytes received. Giving back only `bytes` therefore left
      // `cumulative - thisChunk` reserved after every chunk, so the reservation ratcheted upward
      // for the life of the source and was never returned. Measured in
      // application_1787842084579_0097 (q202): three tasks holding 2323549530B and 2090xxxxxxB
      // with 2.2GB still free and waiters=0 -- budget consumed by sources that had already handed
      // every byte to the consumer.
      //
      // Once a chunk is handed over, nothing for this source is resident: what is still owed is
      // covered by `canReserveForRequest`, which reserves before each new request. So the correct
      // amount to hold here is zero.
      val stillHeld = issuedBytesBySource.getOrElse(sourceId, 0L)
      if (stillHeld > 0L) {
        issuedBytesBySource(sourceId) = 0L
        budget.release(taskAttemptId, stillHeld)
      }
      rearmAfterConsume(sourceId, cameFromArrival)
    }
  }

  /** Arm the next request for a source, if depth and budget allow. Split out of `onChunkReady` so
   *  the consume-release above reads as one step. */
  private def rearmAfterConsume(sourceId: Int, cameFromArrival: Boolean): Seq[FetchAction] = {
    if (!cameFromArrival && inFlight(sourceId) < chunksWanted(sourceId) &&
               canReserveForRequest(sourceId)) {
      // Self-arm (FR-040/FR-041). Re-arming HERE, rather than waiting for the consumer to call
      // tick(), is what keeps a fetch in flight across the consumer's whole compute window and
      // stops a slow peer from gating a fast one. The returned action is already RESERVED, on the
      // same confirm-back contract as onIssued: the caller MUST perform it or call
      // onIssueAborted, or the source keeps a phantom in-flight and the consumer hangs.
      inFlight(sourceId) += 1
      Seq(FetchNext(sourceId))
    } else {
      Nil
    }
  }

  /** The next source awaiting admission, if any. */
  def pendingHead: Option[SourceRequest] = pending.headOption

  /**
   * Register a source whose budget the caller has ALREADY acquired via a blocking
   * [[RessRecvBudget.acquire]]. Used on the path where the reader waits for budget rather than
   * being refused and left with nothing to wait for.
   */
  /** @param reservedBytes what the budget ACTUALLY granted. Under partial admission (spec 009
   *  FR-036) this is less than `src.totalBytes`; the `onChunkReady` expand path above grows it as
   *  chunks arrive. Recording `totalBytes` here when only part was granted would make the release
   *  hand back budget this task never held -- and `release` clamps against the task's TOTAL held,
   *  not this source's, so the over-release would silently come out of a sibling source. */
  def onAdmitted(src: SourceRequest, reservedBytes: Long = -1L): Unit = {
    unpropose(IssueSource(src))
    pending.dequeueFirst(_.id == src.id)
    issuedBytesBySource(src.id) = if (reservedBytes >= 0L) reservedBytes else src.totalBytes
    inFlight(src.id) += 1
  }

  /** A source failed; release its budget so the others can proceed. */
  def onSourceFailed(sourceId: Int): Unit = {
    inFlight.remove(sourceId)
    issuedBytesBySource.remove(sourceId).foreach(budget.release(taskAttemptId, _))
    drained += sourceId
  }

  /** The task is finished: hand back everything it holds so peers are not starved. */
  def close(): Unit = {
    RessSchedulerRegistry.unregister(this)
    issuedBytesBySource.clear()
    inFlight.clear()
    budget.taskDone(taskAttemptId)
  }
}
