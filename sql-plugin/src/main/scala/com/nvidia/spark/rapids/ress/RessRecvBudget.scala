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

import org.apache.spark.internal.Logging

/**
 * Host-memory admission for reduce-side fetch.
 *
 * <p>Deliberately **not** `GpuSemaphore`'s recv permit dimension. That dimension exists
 * (`recvPermitsUsed`) but is taken in the same `acquire()` as GPU permits, so holding recv budget
 * means holding a GPU slot — exactly the coupling FR-040 forbids. RESS keeps its own accounting so
 * fetch can progress while the task is not on the GPU.
 *
 * <p>Ordering still has to agree with GPU admission, or the two can invert each other and a
 * low-priority task can starve a high-priority one. So admission is ordered by the same
 * `TaskPriority` the GPU path uses.
 */
trait RessRecvBudget {
  /** Try to reserve `bytes` for `taskAttemptId`. Non-blocking: returns false if it does not fit.
   *  The caller retries on the next tick rather than holding a lock across I/O. */
  def tryAcquire(taskAttemptId: Long, bytes: Long): Boolean
  /** Would `bytes` be admitted right now? Used to decide without committing. */
  def wouldFit(taskAttemptId: Long, bytes: Long): Boolean
  /** Bytes currently held by this task. Zero means the task has nothing in flight. */
  def heldBytes(taskAttemptId: Long): Long
  /** Give back a previous reservation. */
  def release(taskAttemptId: Long, bytes: Long): Unit

  /**
   * Grow a reservation this task already holds, against the SAME budget (FR-046).
   *
   * <p>Deliberately NOT refusable. A source's reservation comes from the map-output size, which is
   * an estimate; when the bytes actually delivered exceed it, the task is already holding that
   * memory. Refusing here would not un-receive it, it would only make the accounting lie and let
   * the executor-wide total understate real host memory. Granting it instead makes the budget
   * truthful, and the consequence -- other tasks wait until it drains -- is the correct one.
   *
   * <p>A second, separate prefetch budget MUST NOT be introduced: a second pool makes the
   * executor-wide limit unenforceable, which is exactly what the per-task budget got wrong.
   */
  def expand(taskAttemptId: Long, bytes: Long): Unit
  /**
   * Reserve `bytes`, waiting until it is admitted. Priority-ordered, so a lower-priority task
   * cannot overtake a waiting higher-priority one.
   *
   * <p>This is what makes an executor-wide budget safe. With only a non-blocking `tryAcquire`, a
   * task refused admission has nothing in flight and nothing to wait for -- its reader then blocks
   * on a chunk queue that will never fill. That deadlocked a cluster run twice. A caller that can
   * wait on the budget itself cannot get into that state.
   *
   * @throws InterruptedException if the task is cancelled while waiting
   */
  def acquire(taskAttemptId: Long, bytes: Long): Unit

  /** Release everything held by a finished task. */
  def taskDone(taskAttemptId: Long): Unit
  def limitBytes: Long
  def usedBytes: Long
  def waiters: Int

  /** One line stating limit, usage, every holder with its bytes, every waiter with its request and
   *  how long it has waited, and the reconciliation delta between usage and the sum of holdings.
   *
   *  Exists because the q58 stall could not be diagnosed from a complete 12-executor capture WITH
   *  jstacks: the only budget figure in the logs was the LIMIT. Three explanations were proposed;
   *  two were refuted and the third could be neither confirmed nor refuted, because nobody could
   *  say who held the budget (spec 009 US0, Constitution IV). */
  def stateReport: String

  /** Take up to `bytes`, but accept less if that is all that is free — provided the grant clears
   *  `floorBytes`, the least that lets the caller issue one unit of work. Returns what was granted,
   *  0 if nothing usable was available (spec 009 FR-036, FR-040a).
   *
   *  This is what FR-046 always described and was only half-implemented: expansion existed
   *  (`RessFetchScheduler.onChunk` grows a reservation when arrivals exceed the estimate) but
   *  initial acquisition was all-or-nothing per source, while delivery has always been per-chunk.
   *  Asking for a whole source when only part of it fits is what let a task sit in `waiting` with an
   *  unsatisfiable request and block everyone behind it. */
  /** Reserve `bytes` if they are free RIGHT NOW, without registering the caller as a waiter.
   *
   *  `tryAcquire` cannot be used as a probe: on failure it records the caller in `waiting`, which
   *  is how it holds off lower-priority tasks while the caller sleeps. A speculative prefetch probe
   *  is not sleeping and will not retry, so that entry becomes a PHANTOM WAITER -- never satisfied,
   *  never removed, and blocking every lower-priority task behind it forever.
   *
   *  Measured 2026-08-27 (application_1787842084579_0040): usedBytes=0, holders=0, and yet 5 real
   *  waiters were refused, one of them asking for 4194304B against 8589934592B free. The budget was
   *  entirely EMPTY and still granting nothing, because phantom waiters left by prefetch probes
   *  outranked everyone.
   */
  def tryReserveNoWait(taskAttemptId: Long, bytes: Long): Boolean

  def acquirePartial(taskAttemptId: Long, bytes: Long, floorBytes: Long): Long

  /** Block until at least `floorBytes` can be granted, then take as much of `bytes` as is free.
   *  Returns what was granted, always > 0.
   *
   *  This exists because "try partial, else wait for the whole thing" is NOT a fix. Falling back to
   *  the all-or-nothing wait reinstates the exact deadlock partial admission was added to remove --
   *  measured on 2026-08-27, application_1787842084579_0035, where 13 task threads sat in
   *  `acquire` reached from the fallback branch of the reader. A task must never wait on the FULL
   *  amount; it waits only for the floor. */
  def acquireAtLeast(taskAttemptId: Long, bytes: Long, floorBytes: Long): Long

  /** How many times a task was admitted past the limit under the FR-040 progress guarantee. */
  def exceedanceCountForTests: Long

  /** How many contention reports have been emitted. For tests: FR-034 requires that an uncontended
   *  run emits nothing, which is only assertable if the count is observable. */
  def contentionReportCountForTests: Long
}

/** Per-task budget with no sharing. Test double, and the degenerate single-task case. */
class UnsharedRecvBudget(val limitBytes: Long) extends RessRecvBudget with Logging {
  private var used = 0L
  override def wouldFit(taskAttemptId: Long, bytes: Long): Boolean = synchronized {
    // Pure fit check. The ">=1 progress" escape lives in tryAcquire/acquire only: if wouldFit
    // also granted it, every source in a single tick would look admissible and the scheduler
    // would over-propose past the limit.
    used + bytes <= limitBytes
  }
  override def tryAcquire(taskAttemptId: Long, bytes: Long): Boolean = synchronized {
    // >=1 progress: a source larger than the whole budget must still start, or a skewed reduce
    // never begins.
    if (wouldFitLocked(bytes)) { used += bytes; true } else false
  }
  private def wouldFitLocked(bytes: Long): Boolean = used == 0L || used + bytes <= limitBytes
  override def expand(taskAttemptId: Long, bytes: Long): Unit = synchronized {
    if (bytes > 0) used += bytes
  }
  override def release(taskAttemptId: Long, bytes: Long): Unit = synchronized {
    used = math.max(0L, used - bytes)
    notifyAll()
  }
  override def acquire(taskAttemptId: Long, bytes: Long): Unit = synchronized {
    while (!tryAcquireLocked(bytes)) wait()
  }
  private def tryAcquireLocked(bytes: Long): Boolean =
    if (used == 0L || used + bytes <= limitBytes) { used += bytes; true } else false
  override def taskDone(taskAttemptId: Long): Unit = synchronized { used = 0L; notifyAll() }
  override def heldBytes(taskAttemptId: Long): Long = synchronized { used }
  override def usedBytes: Long = synchronized { used }
  override def waiters: Int = 0
  override def stateReport: String = synchronized {
    s"[RESS_BUDGET] scope=unshared usedBytes=$used limitBytes=$limitBytes holders=1 waiters=0 " +
      s"discrepancyBytes=0"
  }
  override def contentionReportCountForTests: Long = 0L
  override def exceedanceCountForTests: Long = 0L
  override def tryReserveNoWait(taskAttemptId: Long, bytes: Long): Boolean = synchronized {
    if (used + bytes <= limitBytes) { used += bytes; true } else false
  }
  override def acquirePartial(taskAttemptId: Long, bytes: Long, floorBytes: Long): Long =
    synchronized {
      val free = math.max(0L, limitBytes - used)
      val take = math.min(bytes, if (free <= 0L) bytes else free)
      if (take < floorBytes && used > 0L) 0L else { used += take; take }
    }
  override def acquireAtLeast(taskAttemptId: Long, bytes: Long, floorBytes: Long): Long =
    synchronized {
      // Unshared: there is no contention, so the whole request always succeeds.
      used += bytes
      bytes
    }
}

/**
 * Executor-wide budget shared by every concurrent reduce task.
 *
 * <p>Admission is priority-ordered: a task may take budget only if no **strictly higher-priority**
 * task is currently waiting for it. Priority comes from the injected `priorityOf`, which in
 * production is `com.nvidia.spark.rapids.jni.TaskPriority.getTaskPriority` — the same source
 * `GpuSemaphore` uses, where a higher value means higher priority. It is injected rather than
 * called directly so this class stays testable without the JNI library loaded (FR-044).
 *
 * <p>Progress guarantee: the highest-priority waiter is always allowed through even if its request
 * exceeds the entire budget, so a single skewed source cannot deadlock the executor.
 */
class ExecutorRecvBudget(val limitBytes: Long, priorityOf: Long => Long)
  extends RessRecvBudget with Logging {
  private var used = 0L
  private val held = mutable.Map.empty[Long, Long].withDefaultValue(0L)
  private val waiting = mutable.Map.empty[Long, Long]   // taskAttemptId -> bytes wanted
  // When each waiter began waiting. budgetWaitMs is accumulated only AFTER a successful acquire
  // (research R7), so it cannot describe a wait that never ends -- which is precisely the case the
  // q58 stall consists of. Tracking the start here is what lets the report state waits IN PROGRESS.
  private val waitingSinceNs = mutable.Map.empty[Long, Long]
  private var reportsEmitted = 0L
  private var lastReportNs = 0L
  // Test-only: forces used != sum(held) so the reconciliation path can be exercised. Never set in
  // production; a real discrepancy arises from a leaked reservation, which is what FR-033 hunts.
  private var testDiscrepancy = 0L
  // At most one task at a time may exceed the bound under FR-043; cleared when it releases.
  private var exceedingTask: Option[Long] = None
  private var exceedances = 0L

  /** Is some higher-priority waiter one that could EVER be satisfied? Callers must hold the lock.
   *
   *  Not "fits right now": a higher waiter that merely does not fit at this instant is still
   *  satisfiable, because the current holders will release and it gets in, and holding lower-
   *  priority tasks back meanwhile is precisely the ordering this budget exists to impose.
   *
   *  What made q58 different is WHO held the budget. On 2026-08-27 tasks 4484 and 4424 held 6.63GB
   *  and were themselves blocked -- neither could release without first being granted -- so 4400's
   *  3313733561-byte request could never be reached, yet it still outranked and refused the 830145
   *  bytes that would have unblocked both holders. Budget held by a task that is itself waiting
   *  cannot be counted on to come back, so it does not count toward satisfiability.
   */
  private def blockedBySatisfiableHigherLocked(taskAttemptId: Long): Boolean = {
    val myPriority = priorityOf(taskAttemptId)
    waiting.exists { case (other, _) =>
      other != taskAttemptId && priorityOf(other) > myPriority
    } && satisfiableHigherWaiterLocked(taskAttemptId)
  }

  private def satisfiableHigherWaiterLocked(taskAttemptId: Long): Boolean = {
    val myPriority = priorityOf(taskAttemptId)
    lazy val freeable = (limitBytes - used) + held.foldLeft(0L) { case (acc, (h, hb)) =>
      if (waiting.contains(h)) acc else acc + hb
    }
    waiting.exists { case (other, want) =>
      other != taskAttemptId && priorityOf(other) > myPriority && want <= freeable
    }
  }

  override def wouldFit(taskAttemptId: Long, bytes: Long): Boolean = synchronized {
    val myPriority = priorityOf(taskAttemptId)
    val blockedByHigher = waiting.exists { case (other, _) =>
      other != taskAttemptId && priorityOf(other) > myPriority
    }
    (used + bytes <= limitBytes) && !blockedByHigher
  }

  override def heldBytes(taskAttemptId: Long): Long = synchronized { held(taskAttemptId) }

  /** Probe-and-take with NO waiter registration. See the trait doc: using `tryAcquire` here left
   *  phantom waiters that emptied the budget and still refused everyone (0040). */
  override def tryReserveNoWait(taskAttemptId: Long, bytes: Long): Boolean = synchronized {
    // A prefetch probe must also respect priority: it may not take budget a genuinely waiting
    // higher-priority task could use. But it must never JOIN the waiting set.
    val blocked = blockedBySatisfiableHigherLocked(taskAttemptId)
    if (!blocked && used + bytes <= limitBytes) {
      used += bytes
      held(taskAttemptId) += bytes
      true
    } else false
  }

  override def acquire(taskAttemptId: Long, bytes: Long): Unit = synchronized {
    // All-or-nothing acquisition. Callers on the reduce-read path use `acquireAtLeast` instead;
    // this remains for callers that genuinely need the whole amount before proceeding.
    while (!tryAcquire(taskAttemptId, bytes)) {
      // tryAcquire has already recorded us as waiting, which is what holds off lower-priority
      // tasks while we sleep. release()/taskDone() wake us.
      wait()
    }
  }

  override def tryAcquire(taskAttemptId: Long, bytes: Long): Boolean = synchronized {
    val myPriority = priorityOf(taskAttemptId)
    val blockedByHigher = waiting.exists { case (other, _) =>
      other != taskAttemptId && priorityOf(other) > myPriority
    }
    val fits = used + bytes <= limitBytes
    // FR-038. Priority ordering may only hold back a request when the higher-priority waiter COULD
    // actually be satisfied. On 2026-08-27 two tasks holding 6.63GB were each refused 830145 bytes
    // against 1962467470 free, because a 3313733561-byte request outranked them -- a request that
    // could not fit no matter what, and could only ever fit once those two released. That is the
    // whole q58 deadlock: the gate held back the only admissions that could have unblocked it.
    //
    // So: a higher-priority waiter blocks others only if granting it is possible. An unsatisfiable
    // waiter does not get to freeze the executor. It is not starved either -- FR-042 below gives it
    // the progress guarantee it was always supposed to have.
    //
    // "Satisfiable" means CAN EVER BE, not can-be-right-now. A higher waiter that merely does not
    // fit at this instant is still satisfiable: the current holders will release and it gets in,
    // and refusing lower-priority tasks meanwhile is exactly the ordering the budget is for.
    // What makes q58 different is WHO holds the budget. 4484 and 4424 held 6.63GB and were
    // themselves blocked, so neither could release without first being granted -- their bytes were
    // not freeable, and 4400's 3.31GB could never be reached. Budget held by a task that is itself
    // waiting cannot be counted on to come back.
    val blockedBySatisfiableHigher = blockedByHigher && satisfiableHigherWaiterLocked(taskAttemptId)
    
    // FR-042/FR-043/FR-044: the progress guarantee, able to fire when the budget is HELD.
    //
    // This was `used == 0L && !blockedByHigher`, which only fires when the entire budget is free --
    // never true in the situation the guarantee exists for, because in a deadlock the deadlocked
    // tasks ARE the holders. On 2026-08-27 `used` was 6.63GB for exactly that reason, so the
    // guarantee that the class doc promises and spec 001 FR-040 requires could not fire at all.
    //
    // The top waiter progresses when its request cannot fit however long it waits. Exactly one task
    // at a time (FR-043), and the exceedance is reported (FR-044, Constitution II). Preferred only
    // after partial admission (FR-045), which breaks the deadlock without exceeding the bound.
    // The conditions are deliberately narrow, because exceeding the bound is the one thing this
    // class exists to prevent. All of them must hold:
    //   - nothing outranks us, so we really are the top waiter;
    //   - the request is larger than the WHOLE budget, so no amount of releasing can ever admit it
    //     -- this is spec 001 FR-040's "source larger than the entire budget";
    //   - we hold nothing, so this is a genuine standstill and not a task topping up;
    //   - no other task is already over the bound (FR-043).
    //   - partial admission cannot resolve it. Either nothing is free, so there is nothing to grant
    //     short of the bound, or nothing is held at all, so this task is alone and no release will
    //     ever come. While some budget is free AND others hold the rest, `acquirePartial` makes
    //     progress WITHOUT exceeding the bound and FR-045 requires that route be taken first;
    val partialCannotHelp = used >= limitBytes || used == 0L
    val topWaiterMustProgress = !blockedByHigher && bytes > limitBytes && partialCannotHelp &&
      held(taskAttemptId) == 0L && exceedingTask.isEmpty
    if ((fits && !blockedBySatisfiableHigher) || topWaiterMustProgress) {
      if (topWaiterMustProgress) {
        exceedances += 1
        exceedingTask = Some(taskAttemptId)
        logWarning(s"[RESS_BUDGET] EXCEEDED under the FR-040 progress guarantee: task=" +
          s"$taskAttemptId took ${bytes}B with ${limitBytes - used}B free; used will be " +
          s"${used + bytes}B against limit=$limitBytes. Its request cannot fit however long it " +
          s"waits, so waiting would deadlock the executor.")
      }
      used += bytes
      held(taskAttemptId) += bytes
      waiting.remove(taskAttemptId)
      waitingSinceNs.remove(taskAttemptId)
      true
    } else {
      waiting(taskAttemptId) = bytes
      // Record WHEN the wait began, not merely that it exists. budgetWaitMs is accumulated only
      // after a successful acquire (research R7), so it cannot describe a wait that never ends --
      // exactly the case the q58 stall consists of. Observability only; no behaviour change.
      if (!waitingSinceNs.contains(taskAttemptId)) {
        waitingSinceNs(taskAttemptId) = System.nanoTime()
      }
      maybeReportContentionLocked()
      false
    }
  }

  override def expand(taskAttemptId: Long, bytes: Long): Unit = synchronized {
    if (bytes > 0) {
      val wasWithin = used <= limitBytes
      used += bytes
      held(taskAttemptId) += bytes
      // FR-058. expand() CANNOT refuse -- the bytes are already in host memory by the time it is
      // called -- so it must at least be loud. On 2026-08-27 this path silently took `used` to
      // 9722570889 against a limit of 8589934592 (113%), three tasks at ~3.2GB each, and the 11
      // waiters behind them could then never be admitted by any rule because free budget was
      // negative. It logged nothing at all while doing it.
      //
      // Under FR-056 this must never fire: a task may not request bytes it has not reserved, so
      // arrivals cannot outrun the reservation. If it does fire, FR-056 has a hole and this line
      // is the evidence.
      if (wasWithin && used > limitBytes) {
        logWarning(s"[RESS_BUDGET] BOUND BREACHED by expand: task=$taskAttemptId added ${bytes}B, " +
          s"used=$used now exceeds limit=$limitBytes by ${used - limitBytes}B. A request was " +
          s"issued for bytes that were never reserved (FR-056). $stateReportLocked")
      }
      // No notifyAll: this takes budget, it never frees any, so no waiter can become admissible.
    }
  }

  override def release(taskAttemptId: Long, bytes: Long): Unit = synchronized {
    val give = math.min(bytes, held(taskAttemptId))
    held(taskAttemptId) -= give
    if (held(taskAttemptId) == 0L) held.remove(taskAttemptId)
    used = math.max(0L, used - give)
    // FR-043 admits one task past the bound at a time. Clear the slot once that task is back
    // inside it, otherwise the guarantee fires exactly once per executor lifetime and the next
    // oversized source deadlocks exactly as before.
    if (exceedingTask.contains(taskAttemptId) && used <= limitBytes) exceedingTask = None
    notifyAll()
  }

  override def taskDone(taskAttemptId: Long): Unit = synchronized {
    used = math.max(0L, used - held.getOrElse(taskAttemptId, 0L))
    held.remove(taskAttemptId)
    waiting.remove(taskAttemptId)
    waitingSinceNs.remove(taskAttemptId)
    if (exceedingTask.contains(taskAttemptId)) exceedingTask = None
    notifyAll()
  }

  override def usedBytes: Long = synchronized { used }
  override def waiters: Int = synchronized { waiting.size }

  // ---- spec 009 US0: the budget reports itself -------------------------------------------------

  override def contentionReportCountForTests: Long = synchronized { reportsEmitted }
  override def exceedanceCountForTests: Long = synchronized { exceedances }

  /** FR-036/FR-040a: take what is free rather than all-or-nothing, provided it clears the floor.
   *  Returns the granted amount, 0 if nothing usable is available. Admitting below the floor would
   *  leave the caller holding a sliver it cannot issue work with -- no progress and budget consumed,
   *  which converts a deadlock into a livelock. */
  override def acquirePartial(taskAttemptId: Long, bytes: Long, floorBytes: Long): Long =
    synchronized {
      val free =
        if (satisfiableHigherWaiterLocked(taskAttemptId)) 0L else math.max(0L, limitBytes - used)
      val take = math.min(bytes, free)
      if (take <= 0L || take < floorBytes) {
        // Nothing usable. Stay a waiter so release() wakes us, and keep the request recorded as the
        // FLOOR rather than the full amount (FR-041a) -- recording the full remainder is what let an
        // unsatisfiable request block tasks that fit.
        waiting(taskAttemptId) = math.min(bytes, math.max(floorBytes, 1L))
        if (!waitingSinceNs.contains(taskAttemptId)) {
          waitingSinceNs(taskAttemptId) = System.nanoTime()
        }
        maybeReportContentionLocked()
        0L
      } else {
        used += take
        held(taskAttemptId) += take
        waiting.remove(taskAttemptId)
        waitingSinceNs.remove(taskAttemptId)
        take
      }
    }

  override def acquireAtLeast(taskAttemptId: Long, bytes: Long, floorBytes: Long): Long =
    synchronized {
      // FR-050b: HOLD-AND-WAIT IS ELIMINATED, not detected and not timed out.
      //
      // The rule is one line: a task that already holds budget NEVER blocks here. It takes whatever
      // is free -- possibly nothing -- and proceeds with what it has. That is safe because delivery
      // is per-chunk and `RessFetchScheduler.onChunkReady` expands the reservation as chunks land
      // (spec 001 FR-046), so a reservation smaller than the estimate is already a supported state.
      //
      // Why this makes the guarantee PROVABLE rather than probable:
      //   - every budget holder is always runnable, since it never blocks on this budget;
      //   - therefore some holder always makes progress;
      //   - therefore a release always follows;
      //   - therefore a waiter always wakes.
      // A task holding nothing may block, and that wait is well-founded precisely because it owns
      // no resource anyone else is waiting for -- it cannot be a link in a cycle.
      //
      // This replaces a detector and a stall timeout, both of which were wrong in kind. The
      // detector could only recognise cycle shapes it modelled, and q58 produced two it did not
      // (a holder blocked on the GPU semaphore, a holder blocked on the ingest budget). The
      // timeout turned the hang into a bound violation and left the defect in place.
      val floor = math.min(bytes, math.max(1L, floorBytes))
      if (held(taskAttemptId) > 0L) {
        // A HOLDER. Never blocks. Takes what is free, down to nothing.
        val free = math.max(0L, limitBytes - used)
        val take = math.min(bytes, free)
        if (take > 0L) {
          used += take
          held(taskAttemptId) += take
          waiting.remove(taskAttemptId)
          waitingSinceNs.remove(taskAttemptId)
        }
        take
      } else {
        // Holds nothing. May block, and will be woken: see the argument above.
        var granted = acquirePartial(taskAttemptId, bytes, floor)
        var waits = 0
        while (granted <= 0L) {
          // FR-042: a source larger than the entire budget can never fit however long we wait, so
          // the highest-priority waiter is admitted outright. This is the ONLY overshoot that
          // remains, it is required by spec 001 FR-040, and it is reported.
          if (tryAcquire(taskAttemptId, bytes)) {
            granted = bytes
          } else {
            // FR-051. Log the state on ENTERING the wait and on every WAKE. No timer is involved
            // and none is permitted (FR-050a) -- these are the only two moments this thread runs,
            // and they are exactly the moments worth recording. Without this the executor budget
            // is invisible: [RESS_ACCT] is emitted by RessShuffleService in the NodeManager JVM,
            // while this budget lives in the executor JVM, so it can never appear there.
            if (waits < 3 || (waits % 64) == 0) {
              logWarning(s"[RESS_BUDGET] tid=$taskAttemptId blocking for want=${bytes}B " +
                s"floor=${floor}B (wake #$waits). $stateReportLocked")
            }
            waits += 1
            wait()
            granted = acquirePartial(taskAttemptId, bytes, floor)
          }
        }
        if (waits > 0) {
          logWarning(s"[RESS_BUDGET] tid=$taskAttemptId admitted ${granted}B after $waits " +
            s"wake(s). $stateReportLocked")
        }
        granted
      }
    }

  /** Test-only. Forces `used` away from `sum(held)` so the reconciliation path is exercisable.
   *  A real discrepancy means budget is held by something with no live task behind it. */
  private[ress] def injectAccountingDiscrepancyForTests(bytes: Long): Unit = synchronized {
    testDiscrepancy += bytes
    used += bytes
  }

  /** Test-only. Records a waiter with a synthetic elapsed time and runs the reporting decision, so
   *  FR-032's threshold-and-rate-limit behaviour is assertable without real sleeping. */
  private[ress] def noteWaitingForTests(taskAttemptId: Long, bytes: Long, elapsedMs: Long): Unit =
    synchronized {
      waiting(taskAttemptId) = bytes
      waitingSinceNs(taskAttemptId) = System.nanoTime() - elapsedMs * 1000000L
      maybeReportContentionLocked()
    }

  override def stateReport: String = synchronized { stateReportLocked }

  /** MUST be called with the monitor held: the report reads used/held/waiting under the same lock
   *  that maintains them, so it cannot describe a state the accounting was never in. */
  private def stateReportLocked: String = {
    val nowNs = System.nanoTime()
    val heldSum = held.values.sum
    // The reconciliation delta (FR-033). used should equal sum(held); a non-zero delta means budget
    // is consumed by something that no longer maps to a live task -- a LEAKED RESERVATION, the
    // reduce-side analogue of the server-side leak fixed under spec 008. It is reported, never
    // clamped: the discrepancy is the finding.
    val discrepancy = used - heldSum
    val holders = held.filter(_._2 > 0).toSeq.sortBy(-_._2)
      .map { case (tid, b) => s"$tid:${b}B" }.mkString(",")
    val waits = waiting.toSeq.sortBy(_._1).map { case (tid, want) =>
      val ms = waitingSinceNs.get(tid).map(t => (nowNs - t) / 1000000L).getOrElse(0L)
      s"$tid:want=${want}B:waitingMs=$ms"
    }.mkString(",")
    s"[RESS_BUDGET] scope=executor usedBytes=$used limitBytes=$limitBytes " +
      s"holders=${held.count(_._2 > 0)} waiters=${waiting.size} discrepancyBytes=$discrepancy " +
      s"held=[$holders] waiting=[$waits]"
  }

  /** Emit the state when contention is worth reporting: a wait past the threshold, rate limited.
   *  NOT per acquisition -- one q58 run performs ~5773 of those, and a report an operator turns off
   *  is a report that is absent when the stall happens (FR-034, data-model I-5/I-6). */
  private def maybeReportContentionLocked(): Unit = {
    val nowNs = System.nanoTime()
    val longestWaitMs = waitingSinceNs.values.foldLeft(0L) { (acc, t) =>
      math.max(acc, (nowNs - t) / 1000000L)
    }
    val overThreshold = longestWaitMs >= ExecutorRecvBudget.reportThresholdMs
    val rateOk = lastReportNs == 0L ||
      (nowNs - lastReportNs) / 1000000L >= ExecutorRecvBudget.reportIntervalMs
    if (overThreshold && rateOk) {
      lastReportNs = nowNs
      reportsEmitted += 1
      logWarning(s"${stateReportLocked} longestWaitMs=$longestWaitMs -- a reduce task has been " +
        s"waiting for budget past the reporting threshold")
    }
  }
  def heldBy(taskAttemptId: Long): Long = synchronized { held(taskAttemptId) }

  /** Over-bound grants made by `acquireNoBlock`. */
  private var noBlockOvershoots = 0L
  def noBlockOvershootCount: Long = synchronized { noBlockOvershoots }

  /**
   * Two-gate admission: the grant path for a task that is already admitted to the GPU (it holds
   * the device gate). It never blocks. It takes what is free if that clears `floorBytes`, otherwise
   * it takes the floor even over the bound.
   *
   * <p>Why: before admission, tasks prefetch against this budget and keep those bytes until they
   * are admitted and consume them. An admitted task that blocked here would wait for bytes held by
   * tasks that are themselves waiting for the device gate it holds -- a cycle. Taking the floor
   * instead bounds the overshoot to one floor per admitted task.
   */
  def acquireNoBlock(taskAttemptId: Long, bytes: Long, floorBytes: Long): Long = synchronized {
    val floor = math.min(bytes, math.max(1L, floorBytes))
    val free = math.max(0L, limitBytes - used)
    val take = if (free >= floor) math.min(bytes, free) else floor
    if (used + take > limitBytes) noBlockOvershoots += 1
    used += take
    held(taskAttemptId) += take
    waiting.remove(taskAttemptId)
    waitingSinceNs.remove(taskAttemptId)
    take
  }
}

/**
 * Two-gate admission: the host budget as seen by one task's fetch scheduler. Until the task is
 * admitted to the GPU it may hold at most `preAdmissionCapBytes()` (re-evaluated on every call,
 * so it can follow the task's place in the admission queue); after admission the cap no longer
 * applies. A cap refusal never registers a waiter -- a task that is not admitted is not
 * waiting on this budget, it is waiting on the device gate.
 */
class PreAdmissionCappedBudget(
    underlying: RessRecvBudget,
    preAdmissionCapBytes: () => Long,
    isAdmitted: () => Boolean) extends RessRecvBudget {
  def this(underlying: RessRecvBudget, capBytes: Long, isAdmitted: () => Boolean) =
    this(underlying, () => capBytes, isAdmitted)

  private def capped(tid: Long, bytes: Long): Boolean =
    !isAdmitted() && underlying.heldBytes(tid) + bytes > preAdmissionCapBytes()

  override def tryAcquire(taskAttemptId: Long, bytes: Long): Boolean =
    !capped(taskAttemptId, bytes) && underlying.tryAcquire(taskAttemptId, bytes)
  override def wouldFit(taskAttemptId: Long, bytes: Long): Boolean =
    !capped(taskAttemptId, bytes) && underlying.wouldFit(taskAttemptId, bytes)
  override def tryReserveNoWait(taskAttemptId: Long, bytes: Long): Boolean =
    !capped(taskAttemptId, bytes) && underlying.tryReserveNoWait(taskAttemptId, bytes)
  override def heldBytes(taskAttemptId: Long): Long = underlying.heldBytes(taskAttemptId)
  override def release(taskAttemptId: Long, bytes: Long): Unit =
    underlying.release(taskAttemptId, bytes)
  override def expand(taskAttemptId: Long, bytes: Long): Unit =
    underlying.expand(taskAttemptId, bytes)
  override def acquire(taskAttemptId: Long, bytes: Long): Unit =
    underlying.acquire(taskAttemptId, bytes)
  override def taskDone(taskAttemptId: Long): Unit = underlying.taskDone(taskAttemptId)
  override def limitBytes: Long = underlying.limitBytes
  override def usedBytes: Long = underlying.usedBytes
  override def waiters: Int = underlying.waiters
  override def stateReport: String = underlying.stateReport
  override def acquirePartial(taskAttemptId: Long, bytes: Long, floorBytes: Long): Long =
    underlying.acquirePartial(taskAttemptId, bytes, floorBytes)
  override def acquireAtLeast(taskAttemptId: Long, bytes: Long, floorBytes: Long): Long =
    underlying.acquireAtLeast(taskAttemptId, bytes, floorBytes)
  override def exceedanceCountForTests: Long = underlying.exceedanceCountForTests
  override def contentionReportCountForTests: Long = underlying.contentionReportCountForTests
}

object ExecutorRecvBudget {
  /** A wait longer than this is worth reporting: short enough to catch a forming stall, long enough
   *  that ordinary contention -- frequent and harmless -- stays quiet (FR-032). */
  val reportThresholdMs: Long =
    Option(System.getProperty("spark.rapids.ress.reduce.budgetReportThresholdMs"))
      .map(_.toLong).getOrElse(5000L)

  /** Minimum gap between contention reports. One q58 run performs ~5773 acquisitions; without this
   *  a sustained stall would emit a report per attempt (FR-034). */
  val reportIntervalMs: Long =
    Option(System.getProperty("spark.rapids.ress.reduce.budgetReportIntervalMs"))
      .map(_.toLong).getOrElse(10000L)

}
