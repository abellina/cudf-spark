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

import java.util.concurrent.{CompletableFuture, ConcurrentLinkedQueue, CountDownLatch, TimeUnit}
import java.util.concurrent.atomic.AtomicReference

import org.apache.spark.shuffle.sort.io.RessShuffleMapOutputWriter
import org.scalatest.funsuite.AnyFunSuite

/**
 * Spec 008 (RESS triage), User Story 2 — the writer-side durable-commit barrier.
 *
 * This path had NO test coverage. On 2026-08-27 it was the parked frame in BOTH DNF'd queries:
 *
 *   CompletableFuture.get
 *     RessShuffleMapOutputWriter.awaitAndDrainPending(RessShuffleMapOutputWriter.scala:87)
 *     RessShuffleMapOutputWriter.awaitDurableCommit(RessShuffleMapOutputWriter.scala:109)
 *
 * The `f.get()` had no timeout, so when server-side ingest parked behind its own unbounded
 * admission gate the writer parked behind it forever. One query needed a manual cancel after
 * ~11 minutes; another was killed by an external 120% cutoff.
 *
 * Constitution II: every wait must terminate in a defined way, and a waiter must either proceed or
 * fail with an error naming what it waited for.
 *
 * Every test is bounded by its own deadline, because the defect under test is an unbounded wait --
 * without one, a regression would hang CI instead of reporting.
 */
class RessDurableCommitSuite extends AnyFunSuite {

  private def neverCompletes(): CompletableFuture[AnyRef] = new CompletableFuture[AnyRef]()

  private def completed(): CompletableFuture[AnyRef] = {
    val f = new CompletableFuture[AnyRef]()
    f.complete(null)
    f
  }

  private def queueOf(fs: CompletableFuture[AnyRef]*)
      : ConcurrentLinkedQueue[CompletableFuture[AnyRef]] = {
    val q = new ConcurrentLinkedQueue[CompletableFuture[AnyRef]]()
    fs.foreach(q.add)
    q
  }

  /** Fail rather than hang if the drain does not return -- the hang IS the defect. */
  private def withinDeadline[T](ms: Long, what: String)(body: => T): T = {
    val done = new CountDownLatch(1)
    val out = new AtomicReference[Either[Throwable, T]]()
    val t = new Thread(() => {
      try out.set(Right(body)) catch { case e: Throwable => out.set(Left(e)) } finally done.countDown()
    }, s"durable-commit-suite-$what")
    t.setDaemon(true)
    t.start()
    if (!done.await(ms, TimeUnit.MILLISECONDS)) {
      t.interrupt()
      fail(s"$what did not terminate within ${ms}ms -- the durable-commit barrier is unbounded. " +
        s"This is the durable-commit hang.")
    }
    out.get() match {
      case Right(v) => v
      case Left(e) => throw e
    }
  }

  test("T021/SC-002: an acknowledgement that never arrives ends the barrier instead of parking") {
    val q = queueOf(neverCompletes())
    val err = withinDeadline(30000, "drain-never-acked") {
      RessShuffleMapOutputWriter.drainAcksWithDeadline(q, 500L, 3, 42L)
    }
    assert(err != null, "a never-completing ack must surface an error, not return success")
    assert(err.isInstanceOf[java.io.IOException], s"expected IOException, got ${err.getClass}")
  }

  test("T021b/FR-009+FR-010: the timeout diagnostic names the wait, the bound, shuffle and map") {
    val q = queueOf(neverCompletes())
    val err = withinDeadline(30000, "drain-diagnostic") {
      RessShuffleMapOutputWriter.drainAcksWithDeadline(q, 500L, 7, 99L)
    }
    val m = err.getMessage
    assert(m.contains("durable-commit barrier"), s"must name the wait: $m")
    assert(m.contains("500ms"), s"must state the bound it exceeded: $m")
    assert(m.contains("shuffle=7"), s"must identify the shuffle: $m")
    assert(m.contains("map=99"), s"must identify the map: $m")
  }

  test("T021c: the barrier keeps draining after a failure so no retained buffer is stranded") {
    // First ack fails, second is fine. Both must be polled -- the drain exists to release buffers,
    // so stopping at the first error would strand every later one.
    val bad = new CompletableFuture[AnyRef]()
    bad.completeExceptionally(new IllegalStateException("ingest blew up"))
    val q = queueOf(bad, completed())
    val err = withinDeadline(30000, "drain-after-failure") {
      RessShuffleMapOutputWriter.drainAcksWithDeadline(q, 5000L, 1, 1L)
    }
    assert(err != null, "the first failure must be surfaced")
    assert(q.isEmpty, "every ack must be polled even after a failure, or buffers are stranded")
  }

  test("T021d: the FIRST error is the one reported, not the last") {
    val first = new CompletableFuture[AnyRef]()
    first.completeExceptionally(new IllegalStateException("FIRST"))
    val second = new CompletableFuture[AnyRef]()
    second.completeExceptionally(new IllegalStateException("SECOND"))
    val err = withinDeadline(30000, "drain-first-error") {
      RessShuffleMapOutputWriter.drainAcksWithDeadline(queueOf(first, second), 5000L, 1, 1L)
    }
    assert(err.getMessage.contains("FIRST"), s"expected the first error, got: ${err.getMessage}")
  }

  test("T021e: an all-acked drain returns cleanly and empties the queue") {
    val q = queueOf(completed(), completed(), completed())
    val err = withinDeadline(30000, "drain-clean") {
      RessShuffleMapOutputWriter.drainAcksWithDeadline(q, 5000L, 1, 1L)
    }
    assert(err == null, s"a fully-acked drain must report no error, got: $err")
    assert(q.isEmpty, "the queue must be drained")
  }

  test("T021f: with the bound disabled the wait never returns -- the pre-fix behaviour") {
    // timeoutMs <= 0 restores the untimed f.get(). This documents WHY the bound exists: the same
    // input that now fails in 500ms would otherwise hang forever.
    val q = queueOf(neverCompletes())
    val done = new CountDownLatch(1)
    val t = new Thread(() => {
      try RessShuffleMapOutputWriter.drainAcksWithDeadline(q, 0L, 1, 1L)
      catch { case _: Throwable => () }
      finally done.countDown()
    }, "durable-commit-suite-unbounded")
    t.setDaemon(true)
    t.start()
    assert(!done.await(3000, TimeUnit.MILLISECONDS),
      "with the bound disabled this MUST still be parked -- if it returned, the test no longer " +
        "reproduces the defect the bound was added to fix")
    t.interrupt()
  }

  test("awaitAck returns only after the ack completes") {
    val f = neverCompletes()
    val ackAfterMs = 300L
    val completer = new Thread(() => { Thread.sleep(ackAfterMs); f.complete(null) },
      "await-ack-completer")
    completer.setDaemon(true)
    val startNs = System.nanoTime()
    completer.start()
    withinDeadline(30000, "await-ack-completes") {
      RessShuffleMapOutputWriter.awaitAck(f, 20000L)
    }
    val waitedMs = TimeUnit.NANOSECONDS.toMillis(System.nanoTime() - startNs)
    assert(f.isDone, "awaitAck returned before the ack completed")
    assert(waitedMs >= ackAfterMs - 50, s"awaitAck returned after ${waitedMs}ms, before the ack")
  }

  test("awaitAck returns at the deadline when no ack arrives, leaving the ack pending") {
    val f = neverCompletes()
    withinDeadline(30000, "await-ack-deadline") {
      RessShuffleMapOutputWriter.awaitAck(f, 300L)
    }
    assert(!f.isDone, "the timed-out ack must stay pending for the commit barrier to report")
  }

  test("awaitAck does not throw on a failed ack; the commit barrier reports it") {
    val f = neverCompletes()
    f.completeExceptionally(new java.io.IOException("ingest failed"))
    withinDeadline(30000, "await-ack-failed") {
      RessShuffleMapOutputWriter.awaitAck(f, 300L)
    }
    val err = RessShuffleMapOutputWriter.drainAcksWithDeadline(queueOf(f), 500L, 1, 2L)
    assert(err != null, "the barrier must still surface the failed ack")
  }
}
