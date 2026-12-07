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

import org.scalatest.funsuite.AnyFunSuite

/**
 * Characterization tests for the extracted fetch scheduler (T080).
 *
 * <p>These pin down what the reduce reader does **today**, so the extraction can be shown to be
 * behavior-preserving. Two of them assert behavior that is known to be wrong; they are marked and
 * will be inverted by T021/T022. Asserting the defect is deliberate — it makes the change visible
 * as a diff rather than as a silent difference.
 *
 * <p>No SparkContext, no Spark installation, no GPU (FR-044).
 */
class RessFetchSchedulerSuite extends AnyFunSuite {

  private def srcs(sizes: Long*): Seq[SourceRequest] =
    sizes.zipWithIndex.map { case (b, i) => SourceRequest(i, b) }

  /** Tick and confirm everything, i.e. a caller that performs what it is told. */
  private def driveAll(s: RessFetchScheduler): Seq[FetchAction] = {
    val actions = s.tick()
    actions.foreach(s.onIssued)
    actions
  }

  test("admits sources in order while they fit the budget") {
    val s = new RessFetchScheduler(srcs(100, 100, 100), budgetBytes = 250)
    val issued = driveAll(s).collect { case IssueSource(x) => x.id }
    assert(issued == Seq(0, 1), "third source does not fit 250 and must wait")
    assert(s.issuedBytes == 200)
  }

  test("a source larger than the whole budget still starts (>=1 progress guarantee)") {
    val s = new RessFetchScheduler(srcs(1000), budgetBytes = 10)
    val issued = driveAll(s).collect { case IssueSource(x) => x.id }
    assert(issued == Seq(0),
      "a skewed reduce whose single source exceeds the budget must still begin, or it never starts")
  }

  test("draining a source releases its budget and admits the next") {
    val s = new RessFetchScheduler(srcs(100, 100, 100), budgetBytes = 250)
    driveAll(s)
    assert(s.openSources == Seq(0, 1))
    s.onChunkReady(0, bytes = 100, isLast = true)
    val issued = driveAll(s).collect { case IssueSource(x) => x.id }
    assert(issued == Seq(2), "source 0 drained, so source 2 now fits")
  }

  test("per-source progress is tracked (the SC-014 metric)") {
    val s = new RessFetchScheduler(srcs(100, 100), budgetBytes = 1000)
    driveAll(s)
    s.onChunkReady(0, bytes = 30, isLast = false)
    s.onChunkReady(1, bytes = 70, isLast = false)
    assert(s.perSourceProgress == Map(0 -> 30L, 1 -> 70L))
  }

  test("a failed source releases its budget so peers can proceed") {
    val s = new RessFetchScheduler(srcs(100, 100, 100), budgetBytes = 250)
    driveAll(s)
    s.onSourceFailed(0)
    val issued = driveAll(s).collect { case IssueSource(x) => x.id }
    assert(issued == Seq(2), "a failure must not strand the remaining sources")
  }

  // ---------------------------------------------------------------------------------------------
  // Behavior fixed by T021. These previously asserted the defect and were inverted when the
  // scheduler began re-arming on chunk arrival rather than on the next consumer-driven tick.
  // ---------------------------------------------------------------------------------------------

  test("a source at its in-flight allowance is not re-issued (no unbounded fan-out)") {
    val s = new RessFetchScheduler(srcs(1000), budgetBytes = 10000)
    driveAll(s)                       // opens source 0, one request outstanding
    val again = driveAll(s)        // nothing has completed, so nothing more is owed
    assert(again.isEmpty, "depth is bounded; a tick with nothing completed must not pile on requests")
    assert(s.inFlightRequests == 1)
  }

  test("FIXED (FR-040): a source is re-armed the moment its chunk lands, not when the consumer asks") {
    val s = new RessFetchScheduler(srcs(1000), budgetBytes = 10000)
    driveAll(s)
    // The chunk itself re-arms the source: onChunkReady hands back the next request, already
    // reserved. No consumer tick() is involved -- that is precisely what FR-040 requires.
    assert(s.onChunkReady(0, bytes = 10, isLast = false) == Seq(FetchNext(0)),
      "the arriving chunk must re-arm the source without waiting on the consumer")
    assert(driveAll(s).isEmpty,
      "and being already reserved, a later tick must not propose the same work twice")
    assert(s.starvedSources.isEmpty,
      "budget remains and the source is open, so it must not be left idle")
    assert(s.inFlightRequests == 1,
      "a fetch stays in flight while the consumer computes -- FR-040 satisfied")
  }

  test("T084 (FR-046): depth comes from bytes owed, not from a chunk count") {
    // 1000 bytes owed at a 400-byte chunk estimate justifies 3 requests (ceil(1000/400)).
    val s = new RessFetchScheduler(srcs(1000), budgetBytes = 10000, chunkEstimateBytes = 400)
    driveAll(s)                                      // opens the source
    assert(s.inFlightRequests == 1,
      "before any chunk has landed the source has NO open stream, so only the opening request " +
      "may be outstanding -- proposing a continuation here throws in the reader")
    s.onChunkReady(0, bytes = 100, isLast = false)   // the stream now exists; 900 still owed
    driveAll(s)
    assert(s.inFlightRequests == 3, "ceil(900 owed / 400 per chunk) = 3 once the stream is open")
  }

  test("T084 (FR-046): depth shrinks as bytes are delivered, and stops at zero owed") {
    val s = new RessFetchScheduler(srcs(1000), budgetBytes = 10000, chunkEstimateBytes = 400)
    driveAll(s)
    s.onChunkReady(0, bytes = 100, isLast = false)   // open the stream first
    driveAll(s)
    assert(s.inFlightRequests == 3)
    // 600 of 1000 delivered -> 400 owed -> one request justified; the two already in flight
    // cannot be recalled, so depth decays rather than dropping instantly.
    s.onChunkReady(0, bytes = 500, isLast = false)
    assert(s.inFlightRequests == 2, "depth decays as bytes arrive; in-flight requests stand")
    assert(s.tick().isEmpty, "and no further request may be added while owed bytes are covered")
    // Nothing owed, but the source is still OPEN: it must be asked once more to discover its
    // end-of-stream. Returning zero here stranded every zero-byte source on the cluster.
    s.onChunkReady(0, bytes = 200, isLast = false)
    assert(s.inFlightRequests == 1,
      "an open source with nothing owed still gets exactly one request -- that trailing fetch is " +
      "how it learns it is finished (isLast, or the server's expected StreamEnded)")
  }

  test("T084 (FR-046): a zero-byte source is still fetched, or it can never drain") {
    // Regression: empty partitions are real. With depth derived purely from bytes owed, a
    // zero-byte source was never asked, never drained, and isDone never turned true -- 7 such
    // sources deadlocked q21 on sparkh (open=[1..7], inFlight={}).
    val s = new RessFetchScheduler(srcs(0L, 0L), budgetBytes = 10000, chunkEstimateBytes = 400)
    driveAll(s)
    assert(s.starvedSources.isEmpty, "a zero-byte source must still have a request outstanding")
    s.onChunkReady(0, bytes = 0, isLast = true)
    s.onChunkReady(1, bytes = 0, isLast = true)
    assert(s.isDone, "zero-byte sources must be able to drain")
  }

  test("T084 (FR-046): the default estimate keeps depth at one outstanding request") {
    val s = new RessFetchScheduler(srcs(1000), budgetBytes = 10000)
    driveAll(s); driveAll(s)
    assert(s.inFlightRequests == 1,
      "with no per-chunk estimate a source keeps exactly one request outstanding -- the " +
      "historical behaviour, so removing the count knob changes nothing by default")
  }

  // ---------------------------------------------------------------------------------------------
  // TARGET BEHAVIOR — T016 / T017 / T019. These state what US2 requires and FAIL today.
  // They are the executable form of the defect; T021/T022 make them pass.
  // ---------------------------------------------------------------------------------------------

  test("T016 (FR-041, US2/AC1): every open source advances while budget remains") {
    val s = new RessFetchScheduler(srcs(1000, 1000, 1000), budgetBytes = 100000)
    driveAll(s)                                                   // open all three
    (0 to 2).foreach(id => s.onChunkReady(id, bytes = 10, isLast = false))
    // NOTE: deliberately no tick() here. Calling one would be the consumer driving fetch, which
    // is the very coupling FR-040/FR-041 forbid, and would mask the defect.
    assert(s.starvedSources.isEmpty,
      "budget remains and all three sources are open, so none may be sitting idle")
  }

  test("T017 (FR-040, US2/AC2): fetches stay in flight while the consumer is busy") {
    val s = new RessFetchScheduler(srcs(1000, 1000), budgetBytes = 100000)
    driveAll(s)
    s.onChunkReady(0, bytes = 10, isLast = false)
    s.onChunkReady(1, bytes = 10, isLast = false)
    // consumer is computing; no one calls tick() on its behalf
    assert(s.inFlightRequests > 0,
      "with budget available, fetch must continue while the task thread is in compute")
  }

  test("T019 (US2/AC4): one slow source does not hold back sources already ready") {
    val s = new RessFetchScheduler(srcs(1000, 1000), budgetBytes = 100000)
    driveAll(s)                                                   // open both
    s.onChunkReady(1, bytes = 10, isLast = false)              // fast peer delivers
    // source 0 is slow and silent. Again no tick(): the fast peer must be re-armed on its own,
    // not because a consumer happened to ask for more data.
    assert(!s.starvedSources.contains(1),
      "a ready source must be advanced again without waiting on a slow peer or on the consumer")
  }

  test("T095: depth above 1 is never proposed before a source has an open stream") {
    // Regression. chunksWanted derives depth from bytes owed, and a freshly admitted source owes
    // its whole size -- so a naive tick() proposed several FetchNext at once, before the first
    // chunk had returned and therefore before any stream id existed. The reader can only reject
    // those, and it threw across an entire cluster run.
    val s = new RessFetchScheduler(srcs(1000), budgetBytes = 10000, chunkEstimateBytes = 100)
    driveAll(s)                       // admits the source: 1 outstanding, nothing received yet
    assert(s.inFlightRequests == 1, "only the opening request may be outstanding")
    assert(driveAll(s).isEmpty,
      "no continuation may be proposed while the source has delivered nothing -- it has no stream")
    s.onChunkReady(0, bytes = 100, isLast = false)   // stream now exists
    assert(driveAll(s).nonEmpty, "once a chunk has landed, depth may grow")
    assert(s.inFlightRequests > 1, "900 bytes owed at 100/chunk justifies real prefetch depth")
  }

  test("T095: a late chunk on an already-drained source is tolerated, not fatal") {
    // Regression. At depth > 1 several requests are outstanding when the stream ends. The final
    // chunk retires the source; the stragglers then arrive for a source the scheduler has already
    // forgotten. Requiring the source to still exist killed every reduce task on the cluster.
    val s = new RessFetchScheduler(srcs(1000), budgetBytes = 10000, chunkEstimateBytes = 100)
    driveAll(s)
    s.onChunkReady(0, bytes = 100, isLast = false)   // open the stream
    driveAll(s)
    assert(s.inFlightRequests > 1, "depth must actually be above 1 for this to be meaningful")
    s.onChunkReady(0, bytes = 900, isLast = true)    // drains the source
    assert(s.isDone)
    // stragglers land afterwards
    assert(s.onChunkReady(0, bytes = 0, isLast = false).isEmpty,
      "a late chunk must be absorbed silently, never throw, and never re-arm a dead source")
    assert(s.isDone, "and must not resurrect the source")
  }

  // FR-053.3: transfer must not wait on compute. Arrival arms the next fetch; consumption does the
  // byte accounting. Previously both happened on the task thread, so nothing was requested while
  // the consumer computed -- 89% of a task's reduce time -- and the byte budget went untouched.
  test("T121: a chunk ARRIVING arms the next fetch without the consumer") {
    val s = new RessFetchScheduler(srcs(1000), budgetBytes = 100000, chunkEstimateBytes = 100)
    driveAll(s)
    val armed = s.onChunkArrived(0)
    assert(armed == Seq(FetchNext(0)),
      "arrival alone must issue the next fetch -- the consumer has not run yet")
    assert(s.inFlightRequests > 1, "the armed continuation must be reserved")
  }

  test("T121: arrival does NOT do byte accounting -- consumption still does") {
    val s = new RessFetchScheduler(srcs(1000), budgetBytes = 100000, chunkEstimateBytes = 100)
    driveAll(s)
    val before = s.perSourceProgress.getOrElse(0, 0L)
    s.onChunkArrived(0)
    assert(s.perSourceProgress.getOrElse(0, 0L) == before,
      "arrival must not count bytes: the budget measures bytes HELD, not bytes delivered")
    s.onChunkReady(0, bytes = 250, isLast = false)
    assert(s.perSourceProgress.getOrElse(0, 0L) == before + 250,
      "consumption does the accounting")
  }

  test("T121: arrival then consumption does not double-count in-flight") {
    val s = new RessFetchScheduler(srcs(1000), budgetBytes = 100000, chunkEstimateBytes = 100)
    driveAll(s)
    val afterOpen = s.inFlightRequests
    s.onChunkArrived(0)                       // +1 armed
    s.onChunkReady(0, bytes = 100, isLast = false)  // -1 consumed
    assert(s.inFlightRequests == afterOpen,
      "one arrival plus one consumption must be net neutral, or depth drifts")
  }

  test("T121: a drained source is not re-armed on a late arrival") {
    val s = new RessFetchScheduler(srcs(1000), budgetBytes = 100000, chunkEstimateBytes = 100)
    driveAll(s)
    s.onChunkReady(0, bytes = 1000, isLast = true)
    assert(s.isDone)
    assert(s.onChunkArrived(0).isEmpty, "a retired source must never be re-armed")
    assert(s.isDone, "and must stay retired")
  }
  test("T121 regression: an arrival with nothing outstanding cannot create a phantom") {
    // Background -- the cluster regression that took q21 from 18.4s to 67.9s with 192s tasks.
    // The reader published each chunk to the consumer BEFORE announcing its arrival, so the task
    // thread could run onChunkReady for a chunk before onChunkArrived ran for that SAME chunk.
    // onChunkReady saw arrived==0, concluded the chunk was not from an arrival, and self-armed;
    // the late arrival then armed AGAIN and left an `arrived` count nothing would ever pair off.
    // inFlight drifted from the real outstanding futures until the reader was stranded holding
    // inFlight=1 with no future to wait on -- the "nothing outstanding" tripwire.
    //
    // The FIX is ordering, in RessShuffleReader.enqueueReady: arm before publishing, so arrival
    // strictly precedes consumption for a given chunk. The scheduler CANNOT detect the inversion
    // itself -- it has no chunk identity, so it cannot tell the chunk just consumed from the one
    // just armed. What it can enforce is the bound below: `arrived` counts chunks that landed
    // and are not yet consumed, so it may never exceed the outstanding request count. That turns
    // any future reordering into a missed prefetch rather than a stranded reader.
    val s = new RessFetchScheduler(srcs(1000), budgetBytes = 100000, chunkEstimateBytes = 100)
    driveAll(s)
    // Drop the source to zero outstanding while leaving it open, as an aborted issue does.
    s.onIssueAborted(FetchNext(0))
    assert(s.inFlightRequests == 0, "precondition: the source is open with nothing outstanding")
    assert(s.onChunkArrived(0).isEmpty,
      "an arrival with nothing outstanding is an announcement for an already-accounted chunk " +
      "and must neither arm nor be counted")
    assert(s.inFlightRequests == 0, "and must leave no phantom in-flight behind")
  }

  test("T121/SC-047: re-arm still happens when the budget is over its bound") {
    // application_1787842084579_0095 (q202): expand() drifted used to 8616181517 against a
    // limitBytes of 8589934592 -- 77 BOUND BREACHED events. tryReserveNoWait requires
    // used + bytes <= limitBytes, so from then on it could NEVER succeed; canReserveForRequest
    // refused every re-arm, no chunk was ever requested again, and three readers blocked forever
    // in completedReady.take(). The budget showed waiters=0 the whole time, because those tasks
    // were stuck on the CHUNK QUEUE, which the budget cannot see.
    val budget = new UnsharedRecvBudget(1000)
    val s = new RessFetchScheduler(srcs(10000), budget, 0L, 400L, 400L)
    // Admit directly. Calling driveAll() first would ALSO put a request on the wire, leaving
    // inFlight=2, so after one chunk it would be 1 and the starved-source guarantee would
    // correctly not fire -- the test would then be measuring the wrong state.
    s.onAdmitted(SourceRequest(0, 10000), 400L)     // admitted on a partial reservation
    // Push the budget past its bound, exactly as expand() does for bytes already resident.
    budget.expand(0L, 5000)
    assert(budget.usedBytes > 1000,
      s"precondition: budget is over its bound; used=${budget.usedBytes}")
    // A chunk lands and is consumed, leaving nothing on the wire for this source. The next request
    // MUST still be armed, or the reader waits on an empty queue forever.
    val actions = s.onChunkReady(0, bytes = 400L, isLast = false)
    assert(actions.nonEmpty,
      "a source with nothing on the wire must be re-armed even when the budget is over its bound")
  }

}
