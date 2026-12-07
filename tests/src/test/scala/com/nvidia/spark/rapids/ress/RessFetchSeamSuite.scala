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

import org.scalatest.funsuite.AnyFunSuite

/**
 * The scheduler/caller **seam**.
 *
 * <p>These exist because a previous design mutated state inside `tick()` and returned work the
 * caller might not perform. The reader dropped a `FetchNext` whenever it had no stream id yet, so
 * the scheduler counted an in-flight request that never existed, `isDone` never became true, and
 * the consuming task blocked forever in `completedReady.take()`. It deadlocked a real cluster run.
 *
 * <p>**Seventeen passing unit tests did not catch it**, because every one drove the scheduler
 * directly and none modelled a caller that fails to do what it is told. Path coverage was not
 * behavioural coverage. These tests model exactly that caller.
 */
class RessFetchSeamSuite extends AnyFunSuite {

  private def srcs(sizes: Long*): Seq[SourceRequest] =
    sizes.zipWithIndex.map { case (b, i) => SourceRequest(i, b) }

  /** A caller that performs only the actions it is willing to, like the real reader. */
  private class FakeReader(sched: RessFetchScheduler, willPerform: FetchAction => Boolean) {
    val performed = mutable.ArrayBuffer.empty[FetchAction]
    def drive(): Unit = sched.tick().foreach { a =>
      if (willPerform(a)) { performed += a; sched.onIssued(a) } else sched.onIssueFailed(a)
    }

    /** Deliver a chunk and honour the self-armed continuation the scheduler hands back. Unlike a
     *  tick() proposal this action is ALREADY reserved, so a caller that will not perform it must
     *  abort it -- the real reader does exactly this in performReserved's finally-block. */
    def chunkReady(sourceId: Int, bytes: Long, isLast: Boolean): Unit =
      sched.onChunkReady(sourceId, bytes, isLast).foreach { a =>
        if (willPerform(a)) performed += a else sched.onIssueAborted(a)
      }
  }

  test("a caller that drops every FetchNext must not strand the scheduler") {
    val s = new RessFetchScheduler(srcs(1000), budgetBytes = 100000)
    // refuse every FetchNext, exactly as the reader did when it had no stream id
    val reader = new FakeReader(s, { case FetchNext(_) => false; case _ => true })
    reader.drive()
    reader.chunkReady(0, bytes = 10, isLast = false)
    reader.drive()
    reader.drive()
    assert(s.inFlightRequests == 0,
      "dropped actions must never be counted as outstanding -- that phantom is what hung the reader")
  }

  test("dropping an action degrades to a re-decide, not a permanent loss") {
    val s = new RessFetchScheduler(srcs(1000), budgetBytes = 100000)
    var accept = false
    val reader = new FakeReader(s, _ => accept)
    reader.drive()                                   // everything refused
    assert(reader.performed.isEmpty)
    accept = true
    reader.drive()                                   // same work must be offered again
    assert(reader.performed.nonEmpty,
      "work refused once must be re-proposed on a later tick, not dropped forever")
  }

  test("a caller that drops everything leaves the scheduler not-done, and recoverable") {
    val s = new RessFetchScheduler(srcs(1000, 1000), budgetBytes = 100000)
    val refuse = new FakeReader(s, _ => false)
    refuse.drive(); refuse.drive()
    assert(!s.isDone, "nothing was performed, so there is still work to do")
    val accept = new FakeReader(s, _ => true)
    accept.drive()
    assert(accept.performed.nonEmpty, "a willing caller must be able to pick the work back up")
  }

  test("repeated ticks without confirmation do not multiply the work") {
    val s = new RessFetchScheduler(srcs(1000, 1000), budgetBytes = 100000)
    val first = s.tick()
    val second = s.tick()
    assert(second.isEmpty,
      "a tick with nothing confirmed since the last must not re-propose the same work")
    first.foreach(s.onIssued)
    assert(s.inFlightRequests == first.size)
  }

  test("budget is only consumed by confirmed issues, never by proposals") {
    val budget = new UnsharedRecvBudget(1000)
    val s = new RessFetchScheduler(srcs(600, 600), budget, 0L, Long.MaxValue)
    val proposals = s.tick()
    assert(budget.usedBytes == 0, "proposing must not reserve budget")
    proposals.foreach(s.onIssued)
    assert(budget.usedBytes > 0, "confirming must")
  }

  // T021 seam: onChunkReady now RESERVES a continuation and hands it back. That puts it under the
  // same confirm-back contract as onIssued, and the same way of getting it wrong -- a caller that
  // drops the armed action strands a phantom in-flight and the consumer hangs. Both cluster
  // deadlocks were this bug, so it gets an explicit test.
  test("a self-armed continuation is reserved, so dropping it strands the source") {
    val s = new RessFetchScheduler(srcs(1000), budgetBytes = 100000)
    s.tick().foreach(s.onIssued)
    val armed = s.onChunkReady(0, bytes = 10, isLast = false)
    assert(armed == Seq(FetchNext(0)), "an open source with room must self-arm")
    assert(s.inFlightRequests == 1, "the armed action must be reserved, not merely suggested")
    assert(s.tick().isEmpty, "already reserved, so a tick must not propose it a second time")
    armed.foreach(s.onIssueAborted)
    assert(s.inFlightRequests == 0, "aborting must give the slot back")
    assert(s.tick() == Seq(FetchNext(0)), "and the work must become proposable again")
  }

  test("a drained source does not self-arm") {
    val s = new RessFetchScheduler(srcs(1000), budgetBytes = 100000)
    s.tick().foreach(s.onIssued)
    assert(s.onChunkReady(0, bytes = 10, isLast = true).isEmpty,
      "the last chunk must not arm another fetch on a finished source")
    assert(s.isDone)
  }
}
