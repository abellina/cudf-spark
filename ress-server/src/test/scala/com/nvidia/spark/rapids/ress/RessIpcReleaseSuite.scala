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

import com.nvidia.spark.rapids.ress.rpc.{IpcReleaseAck, IpcReleaseRequest}
import org.scalatest.funsuite.AnyFunSuite

/**
 * Feature 010 — releasing an exported device pointer whose IpcCopyAck never arrived.
 *
 * The producer retains the source DeviceMemoryBuffer until the ack for that batch arrives. When
 * the ack does not arrive inside the durable-commit deadline, closing the buffer races a queued
 * ingest that has not yet read the pointer (use-after-free), and keeping it leaks device memory
 * the spill framework cannot reclaim. IpcReleaseRequest/Ack resolves the race: the server
 * cancels a not-yet-started ingest, waits for a started one, and only then acks.
 *
 * These tests cover the wire codec and the outstanding-ingest bookkeeping, both of which need
 * no GPU and no running service.
 */
class RessIpcReleaseSuite extends AnyFunSuite {

  // ---------------------------------------------------------------- codec

  test("IpcReleaseRequest round-trips every field") {
    val req = new IpcReleaseRequest("app-1", "exec-7", 3, 4096, 11, 2)
    val got = IpcReleaseRequest.decode(req.encode())
    assert(got.appId === "app-1")
    assert(got.execId === "exec-7")
    assert(got.shuffleId === 3)
    assert(got.mapId === 4096)
    assert(got.batchIndex === 11)
    assert(got.attemptId === 2L)
  }

  test("IpcReleaseAck round-trips, including the cancelled flag both ways") {
    Seq(true, false).foreach { cancelled =>
      val got = IpcReleaseAck.decode(new IpcReleaseAck(5, 6, 7, cancelled).encode())
      assert(got.shuffleId === 5)
      assert(got.mapId === 6)
      assert(got.batchIndex === 7)
      assert(got.cancelled === cancelled)
    }
  }

  test("decode rejects a buffer carrying a different message type") {
    val wrong = new IpcReleaseAck(1, 1, 1, false).encode()
    assertThrows[IllegalArgumentException](IpcReleaseRequest.decode(wrong))
  }

  // ------------------------------------------------- outstanding bookkeeping

  test("releasing an unknown batch acks immediately and reports not-cancelled") {
    val tracker = new RessIngestHandler.OutstandingIngests()
    val ack = new java.util.concurrent.atomic.AtomicReference[IpcReleaseAck]()
    tracker.release("app", "e", 1, 2, 3, 0, a => ack.set(a))
    assert(ack.get() != null, "an untracked batch must ack without waiting")
    assert(!ack.get().cancelled)
  }

  test("a batch that has not started is cancelled, and the ack waits for the slot to finish") {
    val tracker = new RessIngestHandler.OutstandingIngests()
    val slot = tracker.begin("app", "e", 1, 2, 3, 0)
    val ack = new java.util.concurrent.atomic.AtomicReference[IpcReleaseAck]()
    tracker.release("app", "e", 1, 2, 3, 0, a => ack.set(a))

    // The ingest has not finished, so the server must not have acked yet: acking here would
    // tell the producer it is safe to close a buffer the ingest thread is about to read.
    assert(ack.get() == null, "release must not ack while the ingest slot is still open")
    assert(slot.isCancelled, "release must mark a not-yet-started ingest cancelled")

    slot.finish()
    assert(ack.get() != null, "completing the slot must release the pending ack")
    assert(ack.get().cancelled, "a slot cancelled before it started reports cancelled=true")
  }

  test("a batch already reading the pointer is not cancelled, and the ack still waits for it") {
    val tracker = new RessIngestHandler.OutstandingIngests()
    val slot = tracker.begin("app", "e", 1, 2, 3, 0)
    assert(slot.claim(), "an uncancelled slot must be claimable by the ingest thread")

    val ack = new java.util.concurrent.atomic.AtomicReference[IpcReleaseAck]()
    tracker.release("app", "e", 1, 2, 3, 0, a => ack.set(a))
    assert(ack.get() == null, "release must wait for an ingest that already started")

    slot.finish()
    assert(ack.get() != null)
    assert(!ack.get().cancelled, "an ingest that already claimed the pointer is not cancelled")
  }

  test("claim fails once the slot is cancelled, so a queued ingest never reads the pointer") {
    val tracker = new RessIngestHandler.OutstandingIngests()
    val slot = tracker.begin("app", "e", 1, 2, 3, 0)
    tracker.release("app", "e", 1, 2, 3, 0, _ => ())
    assert(!slot.claim(), "a cancelled slot must refuse the ingest thread")
  }

  test("finish removes the slot so a later release for the same key acks immediately") {
    val tracker = new RessIngestHandler.OutstandingIngests()
    val slot = tracker.begin("app", "e", 1, 2, 3, 0)
    slot.claim()
    slot.finish()
    val ack = new java.util.concurrent.atomic.AtomicReference[IpcReleaseAck]()
    tracker.release("app", "e", 1, 2, 3, 0, a => ack.set(a))
    assert(ack.get() != null)
    assert(!ack.get().cancelled)
  }

  test("keys are distinct per batch and per attempt") {
    val tracker = new RessIngestHandler.OutstandingIngests()
    val b3 = tracker.begin("app", "e", 1, 2, 3, 0)
    tracker.begin("app", "e", 1, 2, 4, 0)
    tracker.begin("app", "e", 1, 2, 3, 1)

    val acked = new CountDownLatch(1)
    tracker.release("app", "e", 1, 2, 3, 0, _ => acked.countDown())
    assert(acked.getCount === 1L, "releasing batch 3 attempt 0 must not be satisfied by a sibling")
    b3.finish()
    assert(acked.await(1, TimeUnit.SECONDS), "finishing the exact slot must ack")
  }
}
