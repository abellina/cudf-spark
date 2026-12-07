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

import com.nvidia.spark.rapids.ress.serve.{RessAsyncStreamRegistry, RessStreamRequestHandler}
import io.netty.buffer.Unpooled
import io.netty.channel.{ChannelHandlerContext, ChannelInboundHandlerAdapter}
import io.netty.channel.embedded.EmbeddedChannel
import org.scalatest.{BeforeAndAfterAll, BeforeAndAfterEach}
import org.scalatest.funsuite.AnyFunSuite

import org.apache.spark.network.buffer.{ManagedBuffer, NettyManagedBuffer}
import org.apache.spark.network.protocol.{StreamFailure, StreamRequest, StreamResponse}
import org.apache.spark.network.server.OneForOneStreamManager

/**
 * Spec 010 (RESS production readiness), T214 — fetch-to-disk StreamRequests are served.
 *
 * Spark switches from ChunkFetchRequest to StreamRequest once a fetch exceeds
 * `spark.network.maxRemoteBlockSizeFetchToMem`, so the blocks land on disk rather than in
 * memory. ChunkFetchRequest has a dedicated pipeline handler to replace; StreamRequest does
 * not -- it is dispatched inside TransportRequestHandler, whose only extension point is
 * StreamManager.openStream, and that is synchronous. RessStreamRequestHandler therefore sits
 * ahead of Spark's TransportChannelHandler and takes only the StreamRequests naming a RESS
 * chunk that is not yet produced; everything else is passed through so RessStreamManager
 * answers it on the fast path.
 *
 * These tests pin which requests the handler takes and which it passes through, because taking
 * one it should not take strands the request (nothing else answers it) and passing through one
 * it should have taken fails it as "not found" while the chunk is still compressing.
 */
class RessStreamRequestSuite extends AnyFunSuite with BeforeAndAfterAll
    with BeforeAndAfterEach {

  private var ch: EmbeddedChannel = _

  override def beforeEach(): Unit = {
    ch = new EmbeddedChannel(new RessStreamRequestHandler())
  }

  override def afterEach(): Unit = {
    if (ch != null) {
      ch.finishAndReleaseAll()
      ch = null
    }
  }

  private def buf(nBytes: Int): ManagedBuffer = {
    val bb = Unpooled.buffer(nBytes)
    bb.writeZero(nBytes)
    new NettyManagedBuffer(bb)
  }

  private def chunkId(streamId: Long, chunkIndex: Int): String =
    OneForOneStreamManager.genStreamChunkId(streamId, chunkIndex)

  /** Registers one pending chunk and returns the future the producer completes. */
  private def registerPending(streamId: Long): CompletableFuture[ManagedBuffer] = {
    val cf = new CompletableFuture[ManagedBuffer]()
    RessAsyncStreamRegistry.register(streamId, Array(cf), ch)
    cf
  }

  private def passedThrough: Boolean = ch.inboundMessages().size() == 1
  private def took: Boolean = ch.inboundMessages().isEmpty

  test("a non-StreamRequest message is passed through untouched") {
    val msg = "not-a-stream-request"
    ch.writeInbound(msg)
    assert(passedThrough)
    assert(ch.readInbound[AnyRef]() === msg)
  }

  test("a StreamRequest whose id is not a stream-chunk id is passed through") {
    // ESS and other consumers share this pipeline; an id RESS cannot parse is not ours.
    ch.writeInbound(new StreamRequest("some-other-stream"))
    assert(passedThrough)
  }

  test("a StreamRequest for a stream RESS does not know is passed through") {
    // registerLazyStream streams and ESS pass-through land here; the base StreamManager owns them.
    ch.writeInbound(new StreamRequest(chunkId(7101L, 0)))
    assert(passedThrough)
  }

  test("an already-produced chunk is passed through so openStream serves it") {
    val streamId = 7102L
    val cf = CompletableFuture.completedFuture(buf(32))
    RessAsyncStreamRegistry.register(streamId, Array(cf), ch)
    ch.writeInbound(new StreamRequest(chunkId(streamId, 0)))
    // Taking it here would bypass RessStreamManager's streamBeingSent/streamSent accounting.
    assert(passedThrough)
    RessAsyncStreamRegistry.remove(streamId)
  }

  test("a pending chunk is taken and answered once the producer completes") {
    val streamId = 7103L
    val cf = registerPending(streamId)
    ch.writeInbound(new StreamRequest(chunkId(streamId, 0)))
    // Taken: the event loop must not be parked waiting for compression and disk drain.
    assert(took)
    assert(ch.outboundMessages().isEmpty)

    cf.complete(buf(128))
    val out = ch.readOutbound[AnyRef]()
    assert(out.isInstanceOf[StreamResponse], s"expected StreamResponse, got $out")
    val resp = out.asInstanceOf[StreamResponse]
    assert(resp.streamId === chunkId(streamId, 0))
    assert(resp.byteCount === 128L)
    RessAsyncStreamRegistry.remove(streamId)
  }

  test("a chunk that fails to produce is answered with StreamFailure, not left hanging") {
    val streamId = 7104L
    val cf = registerPending(streamId)
    ch.writeInbound(new StreamRequest(chunkId(streamId, 0)))
    assert(took)

    cf.completeExceptionally(new IllegalStateException("compress failed"))
    val out = ch.readOutbound[AnyRef]()
    assert(out.isInstanceOf[StreamFailure], s"expected StreamFailure, got $out")
    val fail = out.asInstanceOf[StreamFailure]
    assert(fail.streamId === chunkId(streamId, 0))
    assert(fail.error.contains("stream produce failed"))
    RessAsyncStreamRegistry.remove(streamId)
  }

  /**
   * Stands in for Spark's TransportRequestHandler behind the handler: it answers every
   * StreamRequest that reaches it synchronously, on the event loop, as openStream does.
   */
  private final class SyncAnswerer extends ChannelInboundHandlerAdapter {
    override def channelRead(ctx: ChannelHandlerContext, msg: AnyRef): Unit = msg match {
      case r: StreamRequest => ctx.writeAndFlush(s"passthrough:${r.streamId}")
      case other => ctx.fireChannelRead(other)
    }
  }

  /** Replaces the per-test channel with one that answers passed-through requests. */
  private def orderingChannel(): EmbeddedChannel = {
    ch.finishAndReleaseAll()
    ch = new EmbeddedChannel(new RessStreamRequestHandler(), new SyncAnswerer)
    ch
  }

  /** Stream ids of the outbound responses, in write order. */
  private def outboundOrder(): Seq[String] = {
    val ids = scala.collection.mutable.ArrayBuffer[String]()
    var m = ch.readOutbound[AnyRef]()
    while (m != null) {
      ids += (m match {
        case r: StreamResponse => r.body().release(); r.streamId
        case f: StreamFailure => f.streamId
        case s: String => s.stripPrefix("passthrough:")
        case o => o.toString
      })
      m = ch.readOutbound[AnyRef]()
    }
    ids.toSeq
  }

  // Spark's TransportResponseHandler matches StreamResponse and StreamFailure to the oldest
  // outstanding stream callback (streamCallbacks.poll()) without checking the stream id. A
  // response written out of request order hands one block's bytes to another block's reader.

  test("a ready chunk requested behind a pending one is answered after it") {
    orderingChannel()
    val a = 7201L
    val b = 7202L
    val cfA = registerPending(a)
    RessAsyncStreamRegistry.register(b, Array(CompletableFuture.completedFuture(buf(16))), ch)
    ch.writeInbound(new StreamRequest(chunkId(a, 0)))
    ch.writeInbound(new StreamRequest(chunkId(b, 0)))
    cfA.complete(buf(64))
    ch.runPendingTasks()
    assert(outboundOrder() === Seq(chunkId(a, 0), chunkId(b, 0)))
    RessAsyncStreamRegistry.remove(a)
    RessAsyncStreamRegistry.remove(b)
  }

  test("a non-RESS stream requested behind a pending chunk is answered after it") {
    orderingChannel()
    val a = 7211L
    val cfA = registerPending(a)
    ch.writeInbound(new StreamRequest(chunkId(a, 0)))
    ch.writeInbound(new StreamRequest("some-other-stream"))
    cfA.complete(buf(64))
    ch.runPendingTasks()
    assert(outboundOrder() === Seq(chunkId(a, 0), "some-other-stream"))
    RessAsyncStreamRegistry.remove(a)
  }

  test("pending, ready and pending chunks completed out of order are answered in request order") {
    orderingChannel()
    val a = 7221L
    val b = 7222L
    val c = 7223L
    val cfA = registerPending(a)
    RessAsyncStreamRegistry.register(b, Array(CompletableFuture.completedFuture(buf(16))), ch)
    val cfC = registerPending(c)
    ch.writeInbound(new StreamRequest(chunkId(a, 0)))
    ch.writeInbound(new StreamRequest(chunkId(b, 0)))
    ch.writeInbound(new StreamRequest(chunkId(c, 0)))
    cfC.complete(buf(32))
    ch.runPendingTasks()
    // C is produced but A is not: nothing may be written ahead of A.
    assert(ch.outboundMessages().isEmpty)
    cfA.complete(buf(64))
    ch.runPendingTasks()
    assert(outboundOrder() === Seq(chunkId(a, 0), chunkId(b, 0), chunkId(c, 0)))
    Seq(a, b, c).foreach(RessAsyncStreamRegistry.remove)
  }

  test("a StreamFailure keeps its place in request order") {
    orderingChannel()
    val a = 7231L
    val b = 7232L
    val cfA = registerPending(a)
    val cfB = registerPending(b)
    ch.writeInbound(new StreamRequest(chunkId(a, 0)))
    ch.writeInbound(new StreamRequest(chunkId(b, 0)))
    cfB.complete(buf(32))
    ch.runPendingTasks()
    assert(ch.outboundMessages().isEmpty)
    cfA.completeExceptionally(new IllegalStateException("compress failed"))
    ch.runPendingTasks()
    val out = ch.outboundMessages()
    assert(out.size() === 2)
    assert(out.peek().isInstanceOf[StreamFailure], s"expected StreamFailure first, got ${out.peek()}")
    assert(outboundOrder() === Seq(chunkId(a, 0), chunkId(b, 0)))
    RessAsyncStreamRegistry.remove(a)
    RessAsyncStreamRegistry.remove(b)
  }
}
