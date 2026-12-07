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

package com.nvidia.spark.rapids.ress.handoff

import java.util.concurrent.Executor

import scala.collection.mutable.ArrayBuffer

import org.scalatest.funsuite.AnyFunSuite

/** FetchGate byte accounting: a release returns exactly what its dispatch charged. */
class FetchGateSuite extends AnyFunSuite {

  private val inline: Executor = (r: Runnable) => r.run()

  private def submit(gate: FetchGate, ran: ArrayBuffer[String], name: String): FetchGate.Permit = {
    val p = new FetchGate.Permit()
    gate.submit(p, () => ran += name)
    p
  }

  test("release returns the dispatch charge after the estimate moves") {
    // A burst of ~950 MB chunks raises the estimate; 4 fetches are charged at it; their chunks
    // are 1 MB, so the estimate falls while they release. Releasing the estimate current at
    // release (instead of the charge) left 2700 MiB charged with nothing in flight here.
    val gate = new FetchGate(inline, 4L << 30, 16L << 20)
    val ran = ArrayBuffer[String]()
    for (cycle <- 0 until 20) {
      for (i <- 0 until 30) {
        val p = submit(gate, ran, s"big-$cycle-$i")
        gate.release(p, 950L << 20)
      }
      val small = (0 until 4).map(i => submit(gate, ran, s"small-$cycle-$i"))
      assert(gate.inFlightBytes() > 0L)
      small.foreach(gate.release(_, 1L << 20))
      assert(gate.inFlightBytes() == 0L, s"cycle $cycle")
    }
    assert(ran.size == 20 * 34)
  }

  test("a permit released before dispatch is never charged or run") {
    val gate = new FetchGate(inline, 100L, 100L)
    val ran = ArrayBuffer[String]()
    val a = submit(gate, ran, "a")
    assert(gate.inFlightBytes() == 100L)
    val b = submit(gate, ran, "b")          // does not fit: stays pending
    assert(ran == Seq("a"))
    gate.release(b, 0L)                     // caller gave up while b was queued
    assert(gate.inFlightBytes() == 100L)
    gate.release(a, 100L)
    assert(gate.inFlightBytes() == 0L)
    assert(ran == Seq("a"))                 // b was skipped, not dispatched
    submit(gate, ran, "c")
    assert(ran == Seq("a", "c"))
    assert(gate.inFlightBytes() == 100L)
  }

  test("a second release of the same permit is a no-op") {
    val gate = new FetchGate(inline, 1000L, 100L)
    val ran = ArrayBuffer[String]()
    val a = submit(gate, ran, "a")
    submit(gate, ran, "b")
    assert(gate.inFlightBytes() == 200L)
    gate.release(a, 100L)
    gate.release(a, 100L)
    assert(gate.inFlightBytes() == 100L)
  }

  test("a failed dispatch returns its charge") {
    val failing: Executor = (_: Runnable) => throw new IllegalStateException("rejected")
    val gate = new FetchGate(failing, 1000L, 100L)
    val p = new FetchGate.Permit()
    intercept[IllegalStateException](gate.submit(p, () => ()))
    assert(gate.inFlightBytes() == 0L)
  }

  // ---- admitted-first dispatch (spark.rapids.ress.fetch.prefetchInFlightBytes > 0) ----

  private def gate2(limit: Long, est: Long, cap: Long,
      admitted: scala.collection.mutable.Set[Long]): FetchGate =
    new FetchGate(inline, limit, est, cap, (t: Long) => t < 0 || admitted.contains(t))

  private def submitT(gate: FetchGate, ran: ArrayBuffer[String], name: String,
      task: Long): FetchGate.Permit = {
    val p = new FetchGate.Permit(task)
    gate.submit(p, () => ran += name)
    p
  }

  test("an admitted task's fetch dispatches before an earlier prefetch fetch") {
    val admitted = scala.collection.mutable.Set[Long](20L)
    val gate = gate2(limit = 10L, est = 10L, cap = 100L, admitted)   // one fetch in flight at a time
    val ran = ArrayBuffer[String]()
    val first = submitT(gate, ran, "a0", 20L)          // admitted, in flight
    submitT(gate, ran, "p1", 10L)                      // prefetch, queued first
    submitT(gate, ran, "a1", 20L)                      // admitted, queued second
    assert(ran == Seq("a0"))
    gate.release(first, 10L)
    assert(ran == Seq("a0", "a1"))
  }

  test("prefetch fetches stop at the prefetch in-flight cap; admitted ones do not") {
    val admitted = scala.collection.mutable.Set[Long](20L)
    val gate = gate2(limit = 1000L, est = 10L, cap = 20L, admitted)
    val ran = ArrayBuffer[String]()
    val p1 = submitT(gate, ran, "p1", 10L)
    submitT(gate, ran, "p2", 10L)
    submitT(gate, ran, "p3", 10L)                      // over the 20-byte prefetch cap
    submitT(gate, ran, "a1", 20L)
    assert(ran == Seq("p1", "p2", "a1"))
    gate.release(p1, 10L)
    assert(ran == Seq("p1", "p2", "a1", "p3"))
  }

  test("a task admitted while queued moves ahead of prefetch") {
    val admitted = scala.collection.mutable.Set[Long](20L)
    val gate = gate2(limit = 10L, est = 10L, cap = 100L, admitted)
    val ran = ArrayBuffer[String]()
    val first = submitT(gate, ran, "a0", 20L)
    submitT(gate, ran, "p1", 10L)
    submitT(gate, ran, "q1", 30L)                      // not admitted yet
    admitted += 30L
    gate.release(first, 10L)
    assert(ran == Seq("a0", "q1"))
  }

  test("prefetch cap 0 keeps arrival order") {
    val admitted = scala.collection.mutable.Set[Long](20L)
    val gate = gate2(limit = 10L, est = 10L, cap = 0L, admitted)
    val ran = ArrayBuffer[String]()
    val first = submitT(gate, ran, "a0", 20L)
    submitT(gate, ran, "p1", 10L)
    submitT(gate, ran, "a1", 20L)
    gate.release(first, 10L)
    assert(ran == Seq("a0", "p1"))
  }
}
