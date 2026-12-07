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
 * Executor-wide reduce-fetch budget (FR-040).
 *
 * <p>Priority is injected rather than calling `TaskPriority.getTaskPriority` directly, so these run
 * without the JNI library loaded — no SparkContext, no GPU (FR-044). Production wires the real one,
 * which is the same source `GpuSemaphore` uses; higher value means higher priority.
 */
class RessRecvBudgetSuite extends AnyFunSuite {

  /** taskAttemptId -> priority. Higher wins, matching TaskPriority semantics. */
  private def budget(limit: Long, prio: Map[Long, Long]) =
    new ExecutorRecvBudget(limit, tid => prio.getOrElse(tid, 0L))

  test("budget is shared across tasks, not per task") {
    val b = budget(1000, Map(1L -> 5L, 2L -> 5L))
    assert(b.tryAcquire(1L, 600))
    assert(!b.tryAcquire(2L, 600), "600+600 exceeds the executor-wide limit of 1000")
    assert(b.usedBytes == 600)
  }

  test("a higher-priority waiter blocks a lower-priority task from taking budget") {
    val b = budget(1000, Map(1L -> 1L, 2L -> 9L))
    assert(b.tryAcquire(1L, 900))            // low priority gets in first
    assert(!b.tryAcquire(2L, 500), "does not fit yet; task 2 is now recorded as waiting")
    assert(b.waiters == 1)
    // task 1 asks for more while a higher-priority task waits -> refused
    assert(!b.tryAcquire(1L, 50),
      "a lower-priority task must not take budget ahead of a waiting higher-priority task")
  }

  test("releasing lets the higher-priority waiter through") {
    val b = budget(1000, Map(1L -> 1L, 2L -> 9L))
    b.tryAcquire(1L, 900)
    b.tryAcquire(2L, 500)                    // refused, registers as waiter
    b.release(1L, 900)
    assert(b.tryAcquire(2L, 500), "budget freed, higher-priority waiter proceeds")
  }

  test("taskDone returns everything the task held") {
    val b = budget(1000, Map(1L -> 5L))
    b.tryAcquire(1L, 400); b.tryAcquire(1L, 300)
    assert(b.usedBytes == 700)
    b.taskDone(1L)
    assert(b.usedBytes == 0, "a finished task must not keep holding budget")
  }

  test("a source larger than the whole budget still starts (no deadlock on skew)") {
    val b = budget(100, Map(1L -> 5L))
    assert(b.tryAcquire(1L, 10000),
      "a single source bigger than the executor budget must still begin, or a skewed reduce hangs")
  }

  test("release never drives usage negative") {
    val b = budget(1000, Map(1L -> 5L))
    b.tryAcquire(1L, 100)
    b.release(1L, 999999)
    assert(b.usedBytes == 0)
  }

  // Liveness tests removed: they asserted an unconditional per-task pass, which destroys the
  // executor-wide bound (N tasks => N first-sources past the limit). The liveness gap is real --
  // an executor-wide budget can leave a task with nothing in flight and nothing to wait for --
  // but the fix belongs in the reader being able to wait on budget, not in the budget giving up
  // its bound. Open design decision; see tasks.md T020.

  // T023 (SC-014, FR-031). setFetchBudgetGauges had no callers, so its samplers never fired: the
  // reduce budget reported nothing, which on a dashboard is indistinguishable from healthy. These
  // gauges otherwise appear only as NVTX counters in an nsys profile, so this asserts the wiring
  // through a test-only read-back rather than trusting it.
  test("T023: the reduce budget gauges report real state, not nothing") {
    RessReaderBudget.resetForTests()
    try {
      val mb = 1024L * 1024L
      val b = RessReaderBudget.executorBudget(64L * mb)
      val before = metrics.RessGauges.fetchBudgetSampleForTests()
      assert(before != null, "creating the executor budget must register the gauges")
      assert(before(1) == 64L, "total must report the configured limit in MB")
      assert(before(0) == 0L, "nothing acquired yet")
      assert(b.tryAcquire(1L, 16L * mb))
      val after = metrics.RessGauges.fetchBudgetSampleForTests()
      assert(after(0) == 16L, "in-flight must track real usage, not a constant")
      assert(after(1) == 64L, "the limit must not drift")
      b.release(1L, 16L * mb)
      assert(metrics.RessGauges.fetchBudgetSampleForTests()(0) == 0L, "release must show up too")
    } finally {
      RessReaderBudget.resetForTests()
    }
  }

  // T085 (FR-046). A source's reservation comes from the map-output size, an ESTIMATE. When more
  // arrives than that, the task already holds the memory -- so expansion is deliberately NOT
  // refusable. Refusing would not un-receive the bytes, it would only make the executor-wide total
  // understate real host memory. The bound is preserved by expanding the SAME budget, never by
  // opening a second pool.
  test("T085: expanding grows the one budget, it does not create a second pool") {
    val b = new ExecutorRecvBudget(1000L, _ => 0L)
    assert(b.tryAcquire(1L, 600L))
    assert(b.usedBytes == 600L)
    b.expand(1L, 300L)
    assert(b.usedBytes == 900L, "expansion must land in the same budget")
    assert(b.heldBy(1L) == 900L, "and must be attributed to the expanding task")
    assert(b.limitBytes == 1000L, "the limit itself must never move")
  }

  test("T085: expansion is not refusable, and the overage is visible rather than hidden") {
    val b = new ExecutorRecvBudget(1000L, _ => 0L)
    assert(b.tryAcquire(1L, 900L))
    b.expand(1L, 500L)   // more arrived than the estimate said; the memory is already held
    assert(b.usedBytes == 1400L,
      "the budget must report what is actually held, even past the limit -- an accounting lie " +
      "would be worse than a visible overage")
    assert(!b.tryAcquire(2L, 1L),
      "and the consequence must be real: other tasks wait until it drains")
  }

  test("T085: release and taskDone give back the expanded amount") {
    val b = new ExecutorRecvBudget(1000L, _ => 0L)
    assert(b.tryAcquire(1L, 400L))
    b.expand(1L, 200L)
    b.release(1L, 600L)
    assert(b.usedBytes == 0L, "release must return the reservation INCLUDING its expansion")

    assert(b.tryAcquire(2L, 400L))
    b.expand(2L, 200L)
    b.taskDone(2L)
    assert(b.usedBytes == 0L, "taskDone must not leak the expanded bytes")
    assert(b.heldBy(2L) == 0L)
  }

  test("T085: a task that expands frees the budget for a waiter once it finishes") {
    val b = new ExecutorRecvBudget(1000L, _ => 0L)
    assert(b.tryAcquire(1L, 500L))
    b.expand(1L, 400L)
    assert(!b.tryAcquire(2L, 500L), "900 held of 1000 leaves no room")
    b.taskDone(1L)
    assert(b.tryAcquire(2L, 500L), "expansion must not permanently strand budget")
  }

  test("T085: the unshared budget expands the same way") {
    val u = new UnsharedRecvBudget(1000L)
    assert(u.tryAcquire(1L, 600L))
    u.expand(1L, 300L)
    assert(u.usedBytes == 900L)
  }

  // ------------------------------------------------------------------ spec 009 US0: observability
  //
  // The q58 investigation could not answer "who holds the 8 GiB?" from a complete 12-executor
  // capture WITH jstacks, because the only budget figure anywhere in the logs was the LIMIT.
  // Three diagnoses were offered; two were refuted and the third could be neither confirmed nor
  // refuted. These tests exist so the next capture answers the question instead of raising it.

  test("T005/FR-029: the report states usage as well as the limit") {
    val b = budget(1000, Map(1L -> 5L))
    assert(b.tryAcquire(1L, 400))
    val r = b.stateReport
    assert(r.contains("1000"), s"the limit must be reported: $r")
    assert(r.contains("400"), s"USAGE must be reported, not just the limit -- reporting only the " +
      s"limit is exactly what made the q58 stall undiagnosable: $r")
  }

  test("T006/FR-030: the report names every holder and what it holds") {
    val b = budget(1000, Map(1L -> 5L, 2L -> 5L))
    assert(b.tryAcquire(1L, 300))
    assert(b.tryAcquire(2L, 250))
    val r = b.stateReport
    assert(r.contains("1") && r.contains("300"), s"task 1 and its 300 bytes must appear: $r")
    assert(r.contains("2") && r.contains("250"), s"task 2 and its 250 bytes must appear: $r")
  }

  test("T007/FR-031: the report names every waiter, its request, and how long it has waited") {
    val b = budget(1000, Map(1L -> 1L, 2L -> 9L))
    assert(b.tryAcquire(1L, 900))
    assert(!b.tryAcquire(2L, 500), "does not fit; task 2 is now waiting")
    val r = b.stateReport
    assert(r.contains("2"), s"the waiting task must appear: $r")
    assert(r.contains("500"), s"what it is waiting FOR must appear: $r")
    // budgetWaitMs is accumulated only after a successful acquire (research R7), so the existing
    // metric cannot describe a wait that never ends. The report must not inherit that blind spot.
    assert(r.toLowerCase.contains("wait"), s"waits IN PROGRESS must be reported: $r")
  }

  test("T008/FR-033: a discrepancy between usage and the sum of holdings is REPORTED") {
    // The single most valuable line in the feature. used == sum(held) is invariant I-1; a violation
    // means budget is held by something that no longer maps to a live task -- a leaked reservation,
    // which is the reduce-side analogue of the server-side leak fixed under spec 008. Normalising
    // it away would hide the one thing that distinguishes leakage from real demand.
    val b = budget(1000, Map(1L -> 5L))
    assert(b.tryAcquire(1L, 400))
    b.injectAccountingDiscrepancyForTests(150)
    val r = b.stateReport
    assert(r.toLowerCase.contains("discrepan") || r.contains("delta"),
      s"the reconciliation delta must be reported, not silently clamped: $r")
    assert(r.contains("150"), s"the magnitude of the discrepancy must be visible: $r")
  }

  test("T009/FR-034: an uncontended sequence produces no per-acquisition output") {
    // ~5773 acquisitions happen in one q58 run. Per-call logging would be noise and cost, and would
    // make the report something an operator turns OFF -- which is how the stall stayed invisible.
    val b = budget(1000000, Map(1L -> 5L))
    val before = b.contentionReportCountForTests
    var i = 0
    while (i < 500) { assert(b.tryAcquire(1L, 100)); b.release(1L, 100); i += 1 }
    assert(b.contentionReportCountForTests == before,
      "500 uncontended acquire/release cycles must emit nothing")
  }

  test("T010/FR-032: a wait past the threshold reports once, and is rate limited") {
    val b = budget(1000, Map(1L -> 1L, 2L -> 9L))
    assert(b.tryAcquire(1L, 1000))
    val before = b.contentionReportCountForTests
    var i = 0
    while (i < 50) { b.noteWaitingForTests(2L, 500, elapsedMs = 60000); i += 1 }
    val emitted = b.contentionReportCountForTests - before
    assert(emitted >= 1, "a long wait must be reported at least once")
    assert(emitted < 50, s"reporting must be rate limited, got $emitted reports from 50 observations")
  }

  // ---------------------------------------------------- spec 009 US1: the captured q58 deadlock
  //
  // Measured live from application_1787842084579_0029 on 2026-08-27, hung ~5 min against an 88s
  // baseline, with discrepancyBytes=0 (so the accounting was exact -- not a leak):
  //
  //   used=6627467122 limit=8589934592 free=1962467470
  //   held=[4484:3313733561, 4424:3313733561]
  //   waiting=[4400:want=3313733561, 4424:want=830145, 4484:want=830145] waitingMs=293737
  //
  // Two tasks hold 6.63GB and are each blocked on 830KB against 1.96GB free -- it fits ~2400x over.
  // They are refused only because 4400 wants 3.31GB, which does NOT fit, and outranks them.

  private val Q58_LIMIT = 8589934592L
  private val Q58_HELD  = 3313733561L
  private val Q58_SMALL = 830145L

  test("T034/SC-023: the captured q58 deadlock -- a holder blocked on 830KB against 1.96GB free") {
    // 4400 highest, then the two holders.
    val prio = Map(4400L -> 30L, 4424L -> 20L, 4484L -> 10L)
    val b = budget(Q58_LIMIT, prio)
    assert(b.tryAcquire(4484L, Q58_HELD), "4484 takes its 3.31GB")
    assert(b.tryAcquire(4424L, Q58_HELD), "4424 takes its 3.31GB")
    assert(b.usedBytes == 2 * Q58_HELD, s"expected 6.63GB used, got ${b.usedBytes}")
    val free = Q58_LIMIT - b.usedBytes
    assert(free > Q58_SMALL * 2000, s"the small requests must fit by a wide margin; free=$free")

    // 4400 asks for more than is free. It cannot fit, and becomes a waiter.
    assert(!b.tryAcquire(4400L, Q58_HELD), "4400's 3.31GB does not fit in 1.96GB free")

    // Both holders then ask for their 830145 and are refused, so all three are waiting. This is
    // the state the executor was actually captured in on 2026-08-27:
    //   waiting=[4400:want=3313733561:waitingMs=293737, 4424:want=830145:waitingMs=293736,
    //            4484:want=830145:waitingMs=293736]
    // It matters that the two HOLDERS are also waiters: their 6.63GB cannot come back while they
    // are blocked, which is exactly why 4400's 3.31GB was unreachable rather than merely delayed.
    assert(!b.tryAcquire(4424L, Q58_SMALL), "refused on the current build -- the defect")
    assert(!b.tryAcquire(4484L, Q58_SMALL), "refused on the current build -- the defect")
    assert(b.waiters == 3, s"all three tasks are waiting, as captured; got ${b.waiters}")

    // THE DEFECT: 830145 bytes against 1962467470 free is refused, because 4400 outranks them.
    // This is the whole q58 hang. Both holders block, so neither can release, so 4400 never gets
    // its budget either -- and nothing on the executor moves for 293 seconds.
    assert(b.tryAcquire(4424L, Q58_SMALL),
      "FR-038: a request that FITS must not be refused because a larger, unsatisfiable request " +
        "outranks it. 830145B against 1962467470B free was refused on 2026-08-27 and deadlocked q58")
    assert(b.usedBytes <= Q58_LIMIT, "admitting it must not exceed the bound")

    // Breaking the cycle for ONE holder is what matters, and it is deliberately not more than one:
    // 4424 is now running, so its 3.31GB is freeable again and 4400's request is genuinely
    // satisfiable rather than unreachable. 4484 therefore waits its turn -- which is ordering
    // working as intended, not the deadlock. Liveness is the claim, so prove it by finishing:
    b.taskDone(4424L)
    assert(b.tryAcquire(4400L, Q58_HELD), "4400 gets the budget it waited for once 4424 finishes")
    b.taskDone(4400L)
    assert(b.tryAcquire(4484L, Q58_SMALL), "and the second holder finally gets its 830KB")
    assert(b.usedBytes <= Q58_LIMIT, "the bound held throughout")
  }

  test("T035/SC-024: a fitting request is admitted even when a larger unsatisfiable one outranks it") {
    val b = budget(1000, Map(1L -> 99L, 2L -> 1L))
    assert(b.tryAcquire(2L, 900), "low-priority task takes most of the budget")
    assert(!b.tryAcquire(1L, 5000), "the high-priority request cannot fit and becomes a waiter")
    assert(b.tryAcquire(2L, 50),
      "50 fits in the 100 remaining and must be admitted; refusing it because an unsatisfiable " +
        "5000 outranks it is the q58 deadlock in miniature")
  }

  test("T037/SC-022: a task asking for more than is free receives the available amount") {
    val b = budget(1000, Map(1L -> 5L, 2L -> 5L))
    assert(b.tryAcquire(1L, 800))
    val granted = b.acquirePartial(2L, 500, floorBytes = 100)
    assert(granted > 0, "a partial grant must be made rather than refusing outright")
    assert(granted <= 200, s"cannot grant more than the 200 free; got $granted")
    assert(b.usedBytes <= 1000, s"the executor-wide bound must hold; used=${b.usedBytes}")
  }

  test("T038/SC-026: a task is never admitted below the floor it needs to make progress") {
    val b = budget(1000, Map(1L -> 5L, 2L -> 5L))
    assert(b.tryAcquire(1L, 990), "only 10 bytes remain")
    val granted = b.acquirePartial(2L, 500, floorBytes = 100)
    assert(granted == 0,
      "10 free is below the 100 floor: granting it would leave the task holding an unusable " +
        "sliver -- no progress and budget consumed, which is a livelock rather than a fix")
  }

  test("T042/SC-025: the top waiter progresses when its request exceeds the WHOLE budget and the budget is held") {
    // `used == 0L && !blockedByHigher` can never fire here: used is non-zero precisely because the
    // deadlocked tasks are the holders. That is why the guarantee never fired on 2026-08-27.
    val b = budget(1000, Map(1L -> 99L, 2L -> 1L))
    assert(b.tryAcquire(2L, 1000), "another task holds the entire budget")
    assert(b.usedBytes == 1000)
    assert(b.tryAcquire(1L, 5000),
      "FR-042: the highest-priority waiter must progress even when its request exceeds the entire " +
        "budget AND the budget is fully held -- the only case the guarantee exists for")
    assert(b.exceedanceCountForTests > 0,
      "FR-044: exceeding the bound must be REPORTED, never silent (Constitution II)")
  }
  test("T050: acquireAtLeast never waits for the full amount -- the 0035 stall") {
    // application_1787842084579_0035 hung with 13 task threads parked in the reader's fallback to
    // the all-or-nothing acquire. Partial admission that falls back to waiting for everything is
    // not partial admission; this pins that the blocking path itself is partial.
    val b = budget(1000, Map(1L -> 5L, 2L -> 5L))
    assert(b.tryAcquire(1L, 800), "800 of 1000 held")
    val granted = b.acquireAtLeast(2L, 500, floorBytes = 100)
    assert(granted > 0, "must return a usable grant rather than blocking for all 500")
    assert(granted <= 200, s"cannot exceed the 200 free; got $granted")
    assert(b.usedBytes <= 1000, s"bound holds; used=${b.usedBytes}")
  }

  test("T051/SC-027a: the closed cycle cannot FORM -- holders never become waiters") {
    // Previously this asserted a detector broke the cycle by exceeding the bound. FR-050c removed
    // that detector: it could only recognise cycle shapes it modelled, and q58 produced two it did
    // not (a holder blocked on the GPU semaphore, a holder blocked on the ingest budget). Under
    // FR-050b there is nothing to detect -- a holder never blocks, so it never enters `waiting`,
    // so the cycle has no links.
    val prio = Map(1L -> 10L, 2L -> 20L, 3L -> 30L)
    val b = budget(1000, prio)
    assert(b.tryAcquire(1L, 500), "task 1 holds 500")
    assert(b.tryAcquire(2L, 499), "task 2 holds 499; 1 byte free")
    // Both holders ask for far more than the 1 byte free. Neither may block; both get 0 or 1.
    for (tid <- Seq(1L, 2L)) {
      val t0 = System.nanoTime()
      val g = b.acquireAtLeast(tid, 400, floorBytes = 100)
      assert((System.nanoTime() - t0) / 1000000L < 1000, s"holder $tid must not block")
      assert(g <= 1L, s"at most the 1 free byte was available; $tid got $g")
    }
    assert(b.waiters == 0, s"no holder may be recorded as waiting; got ${b.waiters}")
    assert(b.usedBytes <= 1000, "the bound held -- no stall-break, no exceedance")
    assert(b.exceedanceCountForTests == 0, "FR-050a: nothing exceeded the bound")
  }

  test("T057/SC-027: a task holding budget NEVER blocks acquiring more") {
    // FR-050b. This is the whole deadlock-freedom argument, and it is structural: if no holder
    // ever blocks, no holder can be a link in a cycle, so there is no cycle. It replaces both the
    // detector (which only recognised shapes it modelled -- q58 produced two it did not) and the
    // stall timeout (which converted a hang into a bound violation and left the defect in place).
    //
    // Task 1 holds the ENTIRE budget and never releases: the shape that hung 0036. A holder asking
    // for more must return immediately with what is free, not wait.
    val b = budget(1000, Map(1L -> 10L, 2L -> 20L))
    assert(b.tryAcquire(2L, 400), "task 2 becomes a holder")
    assert(b.tryAcquire(1L, 600), "task 1 takes the rest; nothing is free")
    assert(b.usedBytes == 1000)
    val t0 = System.nanoTime()
    val granted = b.acquireAtLeast(2L, 500, floorBytes = 100)
    val elapsedMs = (System.nanoTime() - t0) / 1000000L
    assert(granted == 0L, s"nothing is free, so nothing is granted; got $granted")
    assert(elapsedMs < 1000, s"a holder must NOT block; it waited ${elapsedMs}ms")
    assert(b.usedBytes == 1000, "and the bound is untouched -- no exceedance, no stall-break")
    assert(b.exceedanceCountForTests == 0, "FR-050a: no timeout, so no timeout-driven overshoot")
  }

  test("T057b/SC-027a: the captured 0029 shape drains with no holder ever waiting") {
    // The 0029 deadlock: two holders at 3.31GB each, both needing 830145B, outranked by a 3.31GB
    // request that could not be satisfied until they released. Under FR-050b the holders never
    // block, so the cycle cannot form.
    val prio = Map(4400L -> 30L, 4424L -> 20L, 4484L -> 10L)
    val b = budget(Q58_LIMIT, prio)
    assert(b.tryAcquire(4484L, Q58_HELD))
    assert(b.tryAcquire(4424L, Q58_HELD))
    assert(!b.tryAcquire(4400L, Q58_HELD), "4400 cannot fit and becomes a waiter")
    // Both holders ask for their 830145B. Neither may block, and both fit in the 1.96GB free.
    for (tid <- Seq(4424L, 4484L)) {
      val t0 = System.nanoTime()
      val g = b.acquireAtLeast(tid, Q58_SMALL, floorBytes = Q58_SMALL)
      assert((System.nanoTime() - t0) / 1000000L < 1000, s"holder $tid must not block")
      assert(g == Q58_SMALL, s"830145B fits in the free budget; $tid got $g")
    }
    assert(b.usedBytes <= Q58_LIMIT, "the bound held")
    // The holders now complete and release, which is what lets 4400 through.
    b.taskDone(4424L); b.taskDone(4484L)
    assert(b.tryAcquire(4400L, Q58_HELD), "4400 gets its 3.31GB once the holders finish")
  }

  test("T071/SC-031: the 0039 overshoot -- three tasks on floors must not blow the bound") {
    // Measured: usedBytes=9722570889 against limitBytes=8589934592 (113%), discrepancyBytes=0,
    // held=[4700:3313733561B, 4781:3209604984B, 4874:3199232344B]. Three tasks admitted on 4MiB
    // floors grew to ~3.2GB each via unconditional expand(). Free budget went NEGATIVE, so the 11
    // waiters behind them could not be admitted by any rule.
    val floor = 4194304L
    val prio = Map(4700L -> 10L, 4781L -> 20L, 4874L -> 30L)
    val b = budget(Q58_LIMIT, prio)
    for (tid <- Seq(4700L, 4781L, 4874L)) {
      val g = b.acquireAtLeast(tid, Q58_HELD, floorBytes = floor)
      assert(g >= floor, s"$tid must be admitted on at least the floor; got $g")
    }
    // Each now grows toward its full 3.31GB source. Growth must be REFUSED once the budget is
    // exhausted -- that is what `canReserveForRequest` enforces before a request is ever issued.
    var refusals = 0
    for (_ <- 0 until 4000; tid <- Seq(4700L, 4781L, 4874L)) {
      if (b.tryAcquire(tid, floor)) { /* reserved, request may go out */ } else refusals += 1
    }
    assert(refusals > 0, "growth must be refused once the budget is exhausted")
    assert(b.usedBytes <= Q58_LIMIT,
      s"THE BOUND: used=${b.usedBytes} must not exceed limit=$Q58_LIMIT (0039 reached 9722570889)")
  }

  test("T072/SC-032: a request is refused when the reservation cannot cover it") {
    val b = budget(1000, Map(1L -> 10L, 2L -> 20L))
    assert(b.tryAcquire(1L, 900), "task 1 holds 900 of 1000")
    // Task 1 wants to prefetch another 200-byte chunk. Only 100 is free, so the request must not
    // be authorised -- issuing it would let 200 bytes arrive against a 100-byte headroom, and
    // expand() cannot refuse them once they are in host memory.
    assert(!b.tryAcquire(1L, 200), "a request larger than the free budget must not be reserved")
    assert(b.tryAcquire(1L, 100), "a request that fits is reserved")
    assert(b.usedBytes == 1000, s"used=${b.usedBytes} must equal the limit exactly, never exceed")
  }

  test("T079: a prefetch probe must not leave a phantom waiter (the 0040 empty-budget stall)") {
    // Measured: usedBytes=0, limitBytes=8589934592, holders=0, and yet 5 tasks were refused, one
    // asking for 4194304B against the whole budget free. The budget was EMPTY and granting nothing.
    //
    // Cause: the scheduler probed with `tryAcquire`, which on failure REGISTERS the caller in
    // `waiting` -- that registration is what holds off lower-priority tasks while a real waiter
    // sleeps. A prefetch probe never sleeps and never retries, so its entry is a phantom that is
    // never satisfied and never removed, and it outranks every real waiter behind it forever.
    val b = budget(1000, Map(1L -> 99L, 2L -> 1L))
    // A high-priority task probes for more than the budget and is refused.
    assert(!b.tryReserveNoWait(1L, 5000), "the probe fails; it does not fit")
    assert(b.waiters == 0, s"a PROBE must not register as a waiter; waiters=${b.waiters}")
    // The budget is untouched and empty, so a low-priority task must be admitted immediately.
    assert(b.usedBytes == 0, s"the failed probe must take nothing; used=${b.usedBytes}")
    val t0 = System.nanoTime()
    val g = b.acquireAtLeast(2L, 100, floorBytes = 100)
    assert((System.nanoTime() - t0) / 1000000L < 1000, "must not block against an empty budget")
    assert(g >= 100, s"100B against 1000B free must be granted; got $g")
  }

  test("T080: a successful probe takes budget and is accounted to the task") {
    val b = budget(1000, Map(1L -> 10L))
    assert(b.tryReserveNoWait(1L, 400), "400 fits in 1000")
    assert(b.usedBytes == 400, s"used=${b.usedBytes}")
    assert(b.heldBytes(1L) == 400, s"held must be attributed to the task; got ${b.heldBytes(1L)}")
    assert(b.waiters == 0, "still no waiter registered")
    b.taskDone(1L)
    assert(b.usedBytes == 0, "and it is released on task completion")
  }

  test("T086/SC-031: reserving the TYPICAL chunk instead of the worst case breaks the bound") {
    // application_1787842084579_0042: usedBytes=9508494992 against limitBytes=8589934592 (110%),
    // held=[4717:3205354912B, 4908:3199231264B, 4823:2088578552B, 4898:1015330264B]. The request
    // gate was in place and still lost the bound, because it reserved the 4MiB TARGET chunk while
    // a single reply may be up to serveMaxChunkBytes (~1.94GiB). A gate sized to the typical case
    // bounds nothing.
    val maxChunk = 256L * 1024 * 1024                   // serveMaxChunkBytes default, 256MiB
    val b = budget(Q58_LIMIT, (1L to 40L).map(t => t -> t).toMap)
    // Each task reserves a worst-case chunk before issuing. 8589934592 / 268435456 = 32 fit --
    // the point of sizing the chunk down: at the old ~1.94GiB only 4 could be seated, and a free
    // budget of 2.07GiB still could not seat a fifth (application_1787842084579_0044).
    val admitted = (1L to 40L).count(tid => b.tryReserveNoWait(tid, maxChunk))
    assert(admitted == 32, s"32 worst-case chunks fit in the budget; admitted=$admitted")
    assert(b.usedBytes <= Q58_LIMIT,
      s"THE BOUND: used=${b.usedBytes} must not exceed $Q58_LIMIT (0042 reached 9508494992)")
    // The fifth is refused and, being a probe, leaves no phantom behind it.
    assert(b.waiters == 0, s"a refused probe registers no waiter; waiters=${b.waiters}")
  }

  test("T101: budget held by a task with no live thread is a leak discrepancyBytes cannot see") {
    // application_1787842084579_0052: 8 holders, usedBytes=8589934592 (exactly the limit), and
    // EVERY live task thread on that executor held nothing -- 12 parked at the first GPU acquire
    // (before any budget call) and 3 waiting on the budget. The budget was owned entirely by tasks
    // that no longer existed, because the cleanup listener was registered inside the iterator body,
    // which is built AFTER driveBlocking() has already acquired.
    //
    // This pins the property that matters: taskDone must fully release, so a task that ends at ANY
    // point after acquiring leaves nothing behind.
    val b = budget(1000, Map(1L -> 10L, 2L -> 20L))
    assert(b.tryAcquire(1L, 600), "task 1 acquires")
    b.expand(1L, 200)
    assert(b.usedBytes == 800, s"used=${b.usedBytes}")
    // The task dies here -- no further acquire, no release, just completion.
    b.taskDone(1L)
    assert(b.usedBytes == 0, s"taskDone must release EVERYTHING; used=${b.usedBytes}")
    assert(b.heldBytes(1L) == 0, "and hold nothing on its behalf")
    // A second task must then get the whole budget, which is the symptom that failed on 0052.
    assert(b.tryAcquire(2L, 1000), "the full budget is available again")
  }

  test("T102: taskDone is idempotent, so registering cleanup twice is safe") {
    // The fix registers a completion listener early AND leaves the original one in place; both
    // call close() -> taskDone(). A second call must not corrupt the accounting.
    val b = budget(1000, Map(1L -> 10L, 2L -> 20L))
    assert(b.tryAcquire(1L, 400))
    assert(b.tryAcquire(2L, 400))
    b.taskDone(1L)
    b.taskDone(1L)
    assert(b.usedBytes == 400, s"only task 1's 400 is released; used=${b.usedBytes}")
    assert(b.heldBytes(2L) == 400, "task 2 is untouched")
  }

}
