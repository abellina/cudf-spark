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

package com.nvidia.spark.rapids.ress.serve;

import com.nvidia.spark.rapids.ress.memory.MultiTierManagedBuffer;
import com.nvidia.spark.rapids.ress.metrics.RessStall;
import io.netty.channel.ChannelHandlerContext;
import io.netty.channel.ChannelInboundHandlerAdapter;
import java.util.ArrayDeque;
import java.util.concurrent.CompletableFuture;
import java.util.logging.Logger;
import org.apache.commons.lang3.tuple.Pair;
import org.apache.spark.network.buffer.ManagedBuffer;
import org.apache.spark.network.protocol.StreamFailure;
import org.apache.spark.network.protocol.StreamRequest;
import org.apache.spark.network.protocol.StreamResponse;

/**
 * Answers, without blocking, a StreamRequest for a RESS chunk not yet produced. Spark uses
 * StreamRequest above {@code spark.network.maxRemoteBlockSizeFetchToMem}, and its only hook,
 * {@code StreamManager.openStream}, is synchronous; produced chunks and non-RESS streams pass
 * through to {@link RessStreamManager}. The wait uses {@code whenComplete} as in
 * {@link RessChunkFetchHandler}.
 *
 * <p>Responses must leave in request order: Spark's client matches a StreamResponse to the oldest
 * outstanding stream callback without checking the stream id. While any request waits, every later
 * StreamRequest is queued behind it. One instance per channel; the queue is event-loop confined.
 */
public final class RessStreamRequestHandler extends ChannelInboundHandlerAdapter {

    public static final String HANDLER_NAME = "ressStreamRequestHandler";

    private static final Logger LOG = Logger.getLogger(RessStreamRequestHandler.class.getName());
    /** Producer waits at least this long (ms) are reported as stalls. */
    private static final long SERVE_PRODUCE_WAIT_LOG_MS = 50L;

    /** A StreamRequest waiting for its turn. {@code cf == null} means pass it through. */
    private static final class Pending {
        final StreamRequest req;
        final long streamId;
        final int chunkIndex;
        final CompletableFuture<ManagedBuffer> cf;
        final long startNs = System.nanoTime();
        volatile boolean resolved;
        ManagedBuffer buf;
        Throwable err;
        long waitMs;

        Pending(StreamRequest req, long streamId, int chunkIndex,
                CompletableFuture<ManagedBuffer> cf) {
            this.req = req;
            this.streamId = streamId;
            this.chunkIndex = chunkIndex;
            this.cf = cf;
        }
    }

    /** Requests not answered yet, in arrival order. Event-loop confined. */
    private final ArrayDeque<Pending> queue = new ArrayDeque<>();

    @Override
    public void channelRead(ChannelHandlerContext ctx, Object msg) throws Exception {
        if (!(msg instanceof StreamRequest)) {
            ctx.fireChannelRead(msg);
            return;
        }
        final StreamRequest req = (StreamRequest) msg;
        Pair<Long, Integer> parsed = RessStreamManager.parseOrNull(req.streamId);
        // Not a RESS async stream (ESS pass-through, or a registerLazyStream stream) -> null.
        CompletableFuture<ManagedBuffer> cf = parsed == null
            ? null : RessAsyncStreamRegistry.get(parsed.getLeft(), parsed.getRight());
        // Already produced: RessStreamManager.openStream serves it (with Spark's accounting).
        boolean passThrough = cf == null || (cf.isDone() && !cf.isCompletedExceptionally());
        if (passThrough && queue.isEmpty()) {
            ctx.fireChannelRead(msg);
            return;
        }
        if (passThrough) {
            // An earlier request is still waiting; answering this one now would overtake it.
            queue.add(new Pending(req, -1L, -1, null));
            return;
        }
        // Not produced yet: queue it so the event loop is not parked on compress/drain.
        final Pending p = new Pending(req, parsed.getLeft(), parsed.getRight(), cf);
        queue.add(p);
        cf.whenComplete((buf, err) -> {
            p.waitMs = (System.nanoTime() - p.startNs) / 1_000_000L;
            if (p.waitMs >= SERVE_PRODUCE_WAIT_LOG_MS) {
                RessStall.report("serve-stream-produce-wait", p.waitMs, -1L, -1L, -1,
                    "stream=" + p.streamId + " chunk=" + p.chunkIndex);
            }
            p.buf = buf;
            p.err = err;
            p.resolved = true;
            if (ctx.executor().inEventLoop()) {
                drain(ctx);
            } else {
                ctx.executor().execute(() -> drain(ctx));
            }
        });
    }

    /** Answer queued requests head-first, stopping at the first one still waiting. */
    private void drain(ChannelHandlerContext ctx) {
        while (!queue.isEmpty()) {
            Pending p = queue.peek();
            if (p.cf != null && !p.resolved) {
                return;
            }
            queue.poll();
            if (p.cf == null) {
                ctx.fireChannelRead(p.req);
            } else {
                answer(ctx, p);
            }
        }
    }

    private static void answer(ChannelHandlerContext ctx, Pending p) {
        final long streamId = p.streamId;
        final int chunkIndex = p.chunkIndex;
        if (p.err != null || p.buf == null) {
            String msgText = "[RESS] stream produce failed stream=" + streamId
                + " chunk=" + chunkIndex + (p.err == null ? "" : ": " + p.err);
            ctx.writeAndFlush(new StreamFailure(p.req.streamId, msgText))
                .addListener(f -> RessAsyncStreamRegistry.chunkServed(streamId));
            return;
        }
        long bytes = p.buf.size();
        writeStreamResponse(ctx, p.req.streamId, streamId, chunkIndex, p.buf, bytes);
    }

    /** Write the response, honouring the same buffer claim RessChunkFetchHandler uses. */
    private static void writeStreamResponse(ChannelHandlerContext ctx, String streamChunkId,
                                            long streamId, int chunkIndex, ManagedBuffer buf,
                                            long bytes) {
        // Claim the buffer: a sweep or channelClosed may already have released it.
        if (buf instanceof MultiTierManagedBuffer
                && !((MultiTierManagedBuffer) buf).claimForNettyWrite()) {
            ctx.writeAndFlush(new StreamFailure(streamChunkId,
                "[RESS] buffer reclaimed before serve stream=" + streamId
                    + " chunk=" + chunkIndex));
            RessAsyncStreamRegistry.chunkServed(streamId);
            return;
        }
        // From here Netty owns buf: convertToNetty()->deallocate on success, or the write-failure
        // listener below on error.
        ctx.writeAndFlush(new StreamResponse(streamChunkId, bytes, buf)).addListener(
            RessChunkFetchHandler.chunkWritten(
                streamId, chunkIndex, bytes, buf, " via=StreamRequest"));
    }
}
