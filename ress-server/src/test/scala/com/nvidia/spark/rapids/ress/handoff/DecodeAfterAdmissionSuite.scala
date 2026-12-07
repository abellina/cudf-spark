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

import java.io.IOException
import java.util.concurrent.{CompletableFuture, CountDownLatch, TimeUnit}
import java.util.concurrent.atomic.{AtomicInteger, AtomicReference}

import com.nvidia.spark.rapids.ress.{RessShuffleService, RessTaskAdmission}
import com.nvidia.spark.rapids.ress.rpc.FetchAndDecodeRequest
import org.apache.spark.network.buffer.ManagedBuffer
import org.scalatest.BeforeAndAfterAll
import org.scalatest.funsuite.AnyFunSuite

/** spark.rapids.ress.handoff.decodeAfterAdmission: a stream's decode waits for its task. */
class DecodeAfterAdmissionSuite extends AnyFunSuite with BeforeAndAfterAll {

  override def beforeAll(): Unit =
    RessShuffleService.initConfForTests(new java.util.HashMap[String, String]())

  test("runWhenAdmitted runs now for an admitted or unknown task") {
    val n = new AtomicInteger()
    RessTaskAdmission.markAdmitted(9101L)
    try {
      assert(RessTaskAdmission.runWhenAdmitted(9101L, () => n.incrementAndGet()))
      assert(RessTaskAdmission.runWhenAdmitted(-1L, () => n.incrementAndGet()))
      assert(n.get == 2)
    } finally RessTaskAdmission.clear(9101L)
  }

  test("runWhenAdmitted defers until admission and runs each callback exactly once") {
    val n = new AtomicInteger()
    try {
      assert(!RessTaskAdmission.runWhenAdmitted(9102L, () => n.incrementAndGet()))
      assert(!RessTaskAdmission.runWhenAdmitted(9102L, () => n.incrementAndGet()))
      assert(n.get == 0)
      RessTaskAdmission.markAdmitted(9102L)
      assert(n.get == 2)
      RessTaskAdmission.markAdmitted(9102L)   // already admitted: no re-run
      assert(n.get == 2)
    } finally RessTaskAdmission.clear(9102L)
  }

  // Lost wakeup: runWhenAdmitted's computeIfAbsent(..).add(r) is not atomic with runWaiters'
  // WAITERS.remove. If markAdmitted removes the list between the two, r lands on a list no
  // longer in the map and the re-check's runWaiters finds nothing: r never runs.
  test("runWhenAdmitted racing markAdmitted runs every callback exactly once") {
    val iters = 200000
    var lost = 0
    var dup = 0
    val base = 5000000L
    val start = new java.util.concurrent.CyclicBarrier(2)
    var i = 0
    while (i < iters) {
      val tid = base + i
      val n = new AtomicInteger()
      val admitter = new Thread(() => {
        start.await()
        RessTaskAdmission.markAdmitted(tid)
      })
      admitter.start()
      start.await()
      RessTaskAdmission.runWhenAdmitted(tid, () => n.incrementAndGet())
      admitter.join()
      val c = n.get
      if (c == 0) lost += 1
      if (c > 1) dup += 1
      RessTaskAdmission.clear(tid)
      i += 1
    }
    assert(lost == 0 && dup == 0, s"lost=$lost dup=$dup of $iters")
  }

  test("clear drops the callbacks of a task that was never admitted") {
    val n = new AtomicInteger()
    RessTaskAdmission.runWhenAdmitted(9103L, () => n.incrementAndGet())
    RessTaskAdmission.clear(9103L)
    RessTaskAdmission.markAdmitted(9103L)
    try assert(n.get == 0) finally RessTaskAdmission.clear(9103L)
  }

  private def req(tid: Long): FetchAndDecodeRequest =
    new FetchAndDecodeRequest("app", "0", 1, Array(0L), Array(Array(0)), false,
      1L << 20, 1, tid, "localhost", 1)

  /** The decoder's pump touches a source only to decode it. A failed source makes that
   *  observable: hasNext() throws once the pump consumes it, and waits while it may not. */
  private def hasNextInBackground(d: ChunkDecoder): (CountDownLatch, AtomicReference[Throwable]) = {
    val done = new CountDownLatch(1)
    val err = new AtomicReference[Throwable]()
    val t = new Thread(() => {
      try d.hasNext() catch { case e: Throwable => err.set(e) } finally done.countDown()
    })
    t.setDaemon(true); t.start()
    (done, err)
  }

  test("a gated stream does not consume a fetched source until its task is admitted") {
    val tid = 9104L
    val src = new CompletableFuture[ManagedBuffer]()
    src.completeExceptionally(new IllegalStateException("probe"))
    val d = new MultiSourceStreamDecoder(java.util.Collections.singletonList(src), null, req(tid), tid)
    try {
      val (done, err) = hasNextInBackground(d)
      assert(!done.await(500, TimeUnit.MILLISECONDS), "pump consumed a source before admission")
      RessTaskAdmission.markAdmitted(tid)
      assert(done.await(10, TimeUnit.SECONDS), "pump did not resume on admission")
      assert(err.get.isInstanceOf[IOException])
    } finally { d.close(); RessTaskAdmission.clear(tid) }
  }

  test("an ungated stream consumes a fetched source immediately") {
    val src = new CompletableFuture[ManagedBuffer]()
    src.completeExceptionally(new IllegalStateException("probe"))
    val d = new MultiSourceStreamDecoder(java.util.Collections.singletonList(src), null, req(9105L), -1L)
    try {
      val (done, err) = hasNextInBackground(d)
      assert(done.await(10, TimeUnit.SECONDS))
      assert(err.get.isInstanceOf[IOException])
    } finally d.close()
  }
}
