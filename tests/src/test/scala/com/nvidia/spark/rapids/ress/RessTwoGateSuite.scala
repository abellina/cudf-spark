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

import java.util.concurrent.{CountDownLatch, TimeUnit}
import java.util.concurrent.atomic.AtomicBoolean

import org.scalatest.funsuite.AnyFunSuite

/**
 * Two-gate reduce admission: fetch is issued before GPU admission, capped per task until the task
 * is admitted (host bytes), and GPU admission is a device-byte budget in TaskPriority order.
 * Priority is injected (higher wins), so these run without the JNI library.
 */
class RessTwoGateSuite extends AnyFunSuite {

  private def host(limit: Long, prio: Map[Long, Long] = Map.empty) =
    new ExecutorRecvBudget(limit, tid => prio.getOrElse(tid, 0L))

  // ---- pre-admission cap -----------------------------------------------------------------------

  test("before admission a task may hold at most the pre-admission cap") {
    val h = host(1000)
    val admitted = new AtomicBoolean(false)
    val b = new PreAdmissionCappedBudget(h, 300, () => admitted.get)
    assert(b.tryReserveNoWait(1L, 200))
    assert(!b.tryReserveNoWait(1L, 200), "200+200 exceeds the 300 pre-admission cap")
    assert(!b.wouldFit(1L, 200))
    assert(!b.tryAcquire(1L, 200))
    assert(h.waiters == 0, "a cap refusal must not register a waiter (no phantom waiters)")
    assert(h.usedBytes == 200)
  }

  test("after admission the cap no longer applies") {
    val h = host(1000)
    val admitted = new AtomicBoolean(false)
    val b = new PreAdmissionCappedBudget(h, 300, () => admitted.get)
    assert(b.tryReserveNoWait(1L, 200))
    admitted.set(true)
    assert(b.tryReserveNoWait(1L, 600))
    assert(h.heldBytes(1L) == 800)
  }

  test("expand, release and taskDone pass through to the executor budget") {
    val h = host(1000)
    val b = new PreAdmissionCappedBudget(h, 300, () => false)
    assert(b.tryReserveNoWait(1L, 100))
    b.expand(1L, 500)            // arrivals are never refused, even over the cap
    assert(h.heldBytes(1L) == 600)
    b.release(1L, 100)
    assert(h.heldBytes(1L) == 500)
    b.taskDone(1L)
    assert(h.usedBytes == 0)
  }

  // ---- admitted tasks never block on host budget -----------------------------------------------

  test("an admitted task holding nothing gets the floor even when the budget is full") {
    val h = host(1000)
    assert(h.tryReserveNoWait(2L, 1000))   // a pre-admission prefetcher holds everything
    val got = h.acquireNoBlock(1L, 600, 256)
    assert(got == 256, "admitted tasks take the floor over the bound rather than wait")
    assert(h.usedBytes == 1256)
  }

  test("an admitted task takes what is free when that clears the floor") {
    val h = host(1000)
    assert(h.tryReserveNoWait(2L, 400))
    assert(h.acquireNoBlock(1L, 900, 256) == 600)
    assert(h.usedBytes == 1000)
  }

  // ---- device gate -----------------------------------------------------------------------------

  test("device gate admits by bytes and uses the default estimate before any footprint is known") {
    val g = new RessDeviceGate(limitBytes = 30, defaultTaskBytes = 10, tid => 0L)
    assert(g.estimate(7) == 10)
    assert(g.admit(1L, 7) == 10 && g.admit(2L, 7) == 10 && g.admit(3L, 7) == 10)
    assert(g.isAdmitted(1L))
    assert(g.usedBytes == 30)
    assert(g.admit(1L, 7) == 0, "a second read in an admitted task does not re-reserve")
  }

  test("device gate learns the stage footprint from finished tasks") {
    val g = new RessDeviceGate(limitBytes = 100, defaultTaskBytes = 10, tid => 0L)
    g.admit(1L, 7)
    g.taskDone(1L, 7, footprintBytes = 25)
    assert(g.estimate(7) == 25)
    assert(g.estimate(8) == 10, "other stages keep the default")
    g.taskDone(2L, 7, footprintBytes = 0)   // unknown footprint leaves the estimate alone
    assert(g.estimate(7) == 25)
  }

  test("an estimate above the whole gate is clamped so it can always be admitted") {
    val g = new RessDeviceGate(limitBytes = 30, defaultTaskBytes = 50, tid => 0L)
    assert(g.admit(1L, 7) == 30)
  }

  test("device gate blocks when full and admits the highest-priority waiter on release") {
    val prio = Map(1L -> 9L, 2L -> 1L, 3L -> 5L)
    val g = new RessDeviceGate(limitBytes = 10, defaultTaskBytes = 10, prio)
    assert(g.admit(1L, 7) == 10)
    val order = new java.util.concurrent.ConcurrentLinkedQueue[Long]()
    val started = new CountDownLatch(2)
    def waiter(tid: Long) = new Thread(() => {
      started.countDown(); g.admit(tid, 7); order.add(tid)
    })
    val lo = waiter(2L); val hi = waiter(3L)
    lo.start(); hi.start()
    assert(started.await(5, TimeUnit.SECONDS))
    Thread.sleep(200)
    assert(order.isEmpty, "nothing admitted while the gate is full")
    g.taskDone(1L, 7, 0)
    Thread.sleep(200)
    assert(order.peek() == 3L, "priority 5 is admitted before priority 1")
    g.taskDone(3L, 7, 0)
    lo.join(5000); hi.join(5000)
    assert(order.toArray.toSeq == Seq(3L, 2L))
  }

  // ---- prefetch only for the next tasks in admission order -------------------------------------

  test("prefetchRank orders waiting tasks by priority, then task id") {
    val prio = Map(1L -> 9L, 2L -> 1L, 3L -> 5L, 4L -> 5L)
    val g = new RessDeviceGate(limitBytes = 10, defaultTaskBytes = 10, prio)
    Seq(2L, 3L, 4L).foreach(g.registerWaiting)
    assert(g.prefetchRank(3L) == 0)
    assert(g.prefetchRank(4L) == 1, "equal priority: the lower task id goes first")
    assert(g.prefetchRank(2L) == 2)
    g.admit(1L, 7)                       // fits at once, never counted as waiting
    assert(g.prefetchRank(3L) == 0)
  }

  test("a waiting task keeps running onWait until it is admitted") {
    val g = new RessDeviceGate(limitBytes = 10, defaultTaskBytes = 10, tid => 0L)
    g.admit(1L, 7)
    val calls = new java.util.concurrent.atomic.AtomicInteger(0)
    val t = new Thread(() => { g.admit(2L, 7, () => { calls.incrementAndGet(); () }, 5L); () })
    t.start()
    Thread.sleep(100)
    assert(calls.get() > 1, "onWait runs repeatedly while blocked")
    assert(!g.isAdmitted(2L))
    g.taskDone(1L, 7, 0)
    t.join(5000)
    assert(g.isAdmitted(2L))
    assert(g.prefetchRank(3L) == 0, "an admitted task is no longer counted as waiting")
  }

  test("a cap that follows the queue position: 0 outside the top K, then opens") {
    val h = host(1000)
    val rank = new java.util.concurrent.atomic.AtomicInteger(3)
    val k = 2
    val b = new PreAdmissionCappedBudget(h, () => if (rank.get < k) 800L else 0L, () => false)
    assert(!b.tryReserveNoWait(1L, 100), "outside the top K a waiting task prefetches nothing")
    rank.set(1)
    assert(b.tryReserveNoWait(1L, 700))
    assert(!b.tryReserveNoWait(1L, 200), "inside the top K up to the per-task allowance")
  }

  test("releaseEarly frees the reservation, keeps the task admitted, and taskDone stays safe") {
    val g = new RessDeviceGate(limitBytes = 10, defaultTaskBytes = 10, tid => 0L)
    g.admit(1L, 7)
    assert(g.usedBytes == 10)
    g.releaseEarly(1L)
    assert(g.usedBytes == 0)
    assert(g.isAdmitted(1L), "a later read in the same task must not wait again")
    assert(g.admit(1L, 7) == 0)
    assert(g.admit(2L, 7) == 10, "the freed bytes admit the next task")
    g.taskDone(1L, 7, 0)
    assert(g.usedBytes == 10, "completion of the early-released task does not touch task 2")
    g.releaseEarly(3L)                  // never admitted: no-op
    assert(g.usedBytes == 10)
  }

  // ---- prefetch while queued for the GPU semaphore ---------------------------------------------

  test("prefetch queue ranks by priority and kicks tasks that move into the top K") {
    val prio = Map(1L -> 9L, 2L -> 5L, 3L -> 3L, 4L -> 1L)
    val q = new RessPrefetchQueue(prio)
    val kicked = new java.util.concurrent.ConcurrentLinkedQueue[Long]()
    Seq(1L, 2L, 3L, 4L).foreach(t => q.register(t, () => { kicked.add(t); () }))
    assert(q.rank(1L) == 0 && q.rank(2L) == 1 && q.rank(3L) == 2 && q.rank(4L) == 3)
    q.unregister(1L, topK = 2)            // 2 and 3 are now the top 2
    assert(!q.isQueued(1L))
    assert(kicked.toArray.toSet == Set(2L, 3L))
    kicked.clear()
    q.unregister(1L, topK = 2)            // not queued: nothing happens
    assert(kicked.isEmpty)
  }

  test("release-at-read-end is off by default and can be enabled") {
    import com.nvidia.spark.rapids.RapidsConf
    assert(!new RapidsConf(Map.empty[String, String]).ressReaderDeviceGateReleaseAtReadEnd)
    assert(new RapidsConf(Map("spark.rapids.ress.reader.deviceGateReleaseAtReadEnd" -> "true"))
      .ressReaderDeviceGateReleaseAtReadEnd)
  }

  // ---- partition-size-based device reservation --------------------------------------------------

  test("size-based estimate: factor x partition bytes before any footprint, clamped") {
    val g = new RessDeviceGate(limitBytes = 100000, defaultTaskBytes = 50000, tid => 0L,
      bytesPerPartitionByte = 3.0, minTaskBytes = 100)
    assert(g.estimate(7, 1000) == 3000, "3 x 1000")
    assert(g.estimate(7, 10) == 100, "floor")
    assert(g.estimate(7, 1000000) == 100000, "clamped to the gate")
    assert(g.admit(1L, 7, 1000) == 3000)
  }

  test("size-based estimate learns the stage's footprint ratio and applies it per partition") {
    val g = new RessDeviceGate(limitBytes = 100000, defaultTaskBytes = 50000, tid => 0L,
      bytesPerPartitionByte = 3.0, minTaskBytes = 100)
    g.admit(1L, 7, 1000)
    g.taskDone(1L, 7, footprintBytes = 2500, partitionBytes = 1000)   // ratio 2.5
    assert(g.estimate(7, 2000) == 5000, "2.5 x 2000 after learning")
    g.taskDone(2L, 7, footprintBytes = 4000, partitionBytes = 1000)   // ratio 4.0 is the max
    assert(g.estimate(7, 2000) == 8000)
    assert(g.estimate(8, 2000) == 6000, "other stages use the factor")
  }

  test("factor 0 keeps the default / learned-max behaviour") {
    val g = new RessDeviceGate(limitBytes = 100, defaultTaskBytes = 10, tid => 0L)
    assert(g.estimate(7, 999999) == 10)
    g.taskDone(1L, 7, footprintBytes = 25, partitionBytes = 5)
    assert(g.estimate(7, 1) == 25)
  }

  test("fixed ratio: factor x partition bytes, never replaced by a measured footprint") {
    val g = new RessDeviceGate(limitBytes = 15000, defaultTaskBytes = 50000, tid => 0L,
      bytesPerPartitionByte = 1.0, minTaskBytes = 1, fixedRatio = true)
    assert(g.estimate(7, 4600) == 4600)
    g.taskDone(1L, 7, footprintBytes = 10700, partitionBytes = 4600)
    assert(g.estimate(7, 4600) == 4600, "the footprint ratio is not learned")
    assert(g.admit(1L, 7, 4600) == 4600 && g.admit(2L, 7, 4600) == 4600 &&
      g.admit(3L, 7, 4600) == 4600, "three 4.6 GB partitions fit a 15 GB partition budget")
  }
}

