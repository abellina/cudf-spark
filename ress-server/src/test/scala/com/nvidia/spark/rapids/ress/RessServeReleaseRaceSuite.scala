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

import java.util.concurrent.CompletableFuture

import io.netty.buffer.{ByteBuf, Unpooled}
import org.scalatest.funsuite.AnyFunSuite
import org.scalatest.BeforeAndAfterAll

import org.apache.spark.network.buffer.ManagedBuffer
import com.nvidia.spark.rapids.ress.memory.MultiTierManagedBuffer
import com.nvidia.spark.rapids.ress.serve.RessAsyncStreamRegistry

/**
 * Regression tests for the peer-serve use-after-free that surfaced as a SIGSEGV
 * in jbyte_disjoint_arraycopy under memory pressure.
 *
 * A compressed map-output body served over the ChunkFetch path is handed to
 * Netty via ctx.writeAndFlush(ChunkFetchSuccess) BEFORE Netty's encoder later
 * calls convertToNetty(). Under pressure the compress retry loop (and
 * channelClosed) call RessAsyncStreamRegistry.sweepOlderThan(60s) ->
 * releaseEntryBuffers, which used to key on whether convertToNetty() had run and
 * so would release the pool-backed body inside that window, freeing the memory out
 * from under the in-flight write.
 *
 * The fix is a one-shot claim: the serve path claims the buffer before writeAndFlush
 * and the sweep releases only buffers it claims. These tests pin the behavior
 * deterministically by observing the backing ByteBuf refCnt.
 */
class RessServeReleaseRaceSuite extends AnyFunSuite with BeforeAndAfterAll {

  private def hpmbOverByteBuf(bb: ByteBuf): MultiTierManagedBuffer = {
    val mc = new MultiTierManagedBuffer.MemChunk(bb)
    val chunks = new java.util.ArrayList[MultiTierManagedBuffer.BodyChunk]()
    chunks.add(mc)
    // NoCoalesce keeps the MemChunk's ByteBuf directly (no pooled-direct gather
    // copy), so release() -> mc.body.release() is observable via refCnt().
    MultiTierManagedBuffer.ofBodyChunks(chunks, null, false)
  }

  private def register(streamId: Long, hpmb: MultiTierManagedBuffer): Unit = {
    val cf = CompletableFuture.completedFuture(hpmb.asInstanceOf[ManagedBuffer])
    val arr = Array[CompletableFuture[ManagedBuffer]](cf)
    RessAsyncStreamRegistry.register(streamId, arr, null)
  }

  test("sweep releases an un-enqueued served buffer (abandoned-stream cleanup still works)") {
    val bb = Unpooled.buffer(64); bb.writeZero(64)
    assert(bb.refCnt() === 1)
    val hpmb = hpmbOverByteBuf(bb)
    register(4001L, hpmb)
    // Never handed to Netty -> genuinely abandoned -> the sweep must reclaim it.
    RessAsyncStreamRegistry.sweepOlderThan(0L)
    assert(bb.refCnt() === 0, "a never-served (abandoned) buffer must be released by the sweep")
  }

  test("sweep must NOT release a buffer already enqueued to Netty (the serve UAF guard)") {
    val bb = Unpooled.buffer(64); bb.writeZero(64)
    assert(bb.refCnt() === 1)
    val hpmb = hpmbOverByteBuf(bb)
    register(4002L, hpmb)
    // Serve path claims the buffer first (as writeSuccess does before writeAndFlush).
    assert(hpmb.claimForNettyWrite(), "serve path wins the first claim")
    RessAsyncStreamRegistry.sweepOlderThan(0L)
    assert(bb.refCnt() === 1,
      "an enqueued-to-Netty buffer must NOT be freed by the sweep -- freeing it is the UAF")
    // Netty would free it on write completion; emulate that so the test leaks nothing.
    hpmb.release()
    assert(bb.refCnt() === 0)
  }

  test("completed-but-unwritten buffer: sweep claims first, serve write must abort (audit #8)") {
    // The window between cf.complete(buf) and writeSuccess() running: a
    // channelClosed / sweep may claim+release the buffer first. The serve path
    // must then LOSE claimForNettyWrite() and abort, never writing freed memory.
    val bb = Unpooled.buffer(64); bb.writeZero(64)
    val hpmb = hpmbOverByteBuf(bb)
    register(4003L, hpmb)
    RessAsyncStreamRegistry.sweepOlderThan(0L)     // sweep wins the claim, releases
    assert(bb.refCnt() === 0, "sweep released the abandoned completed buffer")
    assert(!hpmb.claimForNettyWrite(),
      "serve write must lose the claim after the sweep already claimed -> it aborts")
  }

  test("claim is one-shot: exactly one of {serve-write, sweep-release} wins") {
    val bb = Unpooled.buffer(8); bb.writeZero(8)
    val hpmb = hpmbOverByteBuf(bb)
    assert(hpmb.claimForNettyWrite(), "first claim wins")
    assert(!hpmb.claimForReleaseBySweep(), "second claim (other path) loses")
    assert(!hpmb.claimForNettyWrite(), "re-claim by winner also returns false (one-shot)")
    hpmb.release()
    assert(bb.refCnt() === 0)
  }
}
