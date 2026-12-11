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

import com.nvidia.spark.rapids.ress.RessConf;
import com.nvidia.spark.rapids.ress.RessShuffleService;
import com.nvidia.spark.rapids.ress.metrics.RessGauges;
import com.nvidia.spark.rapids.ress.metrics.RessStall;
import com.nvidia.spark.rapids.ress.metrics.RessNvtx;

import io.netty.channel.ChannelFutureListener;
import io.netty.channel.ChannelHandlerContext;
import io.netty.channel.SimpleChannelInboundHandler;

import org.apache.spark.network.buffer.ManagedBuffer;
import org.apache.spark.network.client.TransportClient;
import org.apache.spark.network.protocol.ChunkFetchFailure;
import org.apache.spark.network.protocol.ChunkFetchRequest;
import org.apache.spark.network.protocol.ChunkFetchSuccess;
import org.apache.spark.network.protocol.StreamChunkId;
import org.apache.spark.network.server.ChunkFetchRequestHandler;
import org.apache.spark.network.server.StreamManager;

import java.lang.reflect.Field;
import java.lang.reflect.Method;
import java.util.concurrent.CompletableFuture;
import java.util.logging.Level;
import java.util.logging.Logger;

/**
 * Async ChunkFetchRequest handler: looks up the chunk's CompletableFuture in
 * {@link RessAsyncStreamRegistry} and writes the response when it completes, so the Netty event
 * loop never blocks waiting for a range to be produced.
 *
 * <p>Out-of-order responses are safe: Spark's client matches responses by {@link StreamChunkId}.
 * Streams not in the registry are delegated to Spark's {@link ChunkFetchRequestHandler}.
 */
public class RessChunkFetchHandler extends SimpleChannelInboundHandler<ChunkFetchRequest> {

    private static final Logger LOG = Logger.getLogger(RessChunkFetchHandler.class.getName());

    /** gate-on-receive: reply NOT_READY fast instead of blocking the client on produce, so the
     *  client releases its FetchGate permit and retries ungated (see PeerFetcher). Default ON. */
    static final boolean GATE_ON_RECEIVE = gateOnReceiveConf();
    // Classic block-fetch reader (defaultApi) cannot retry NOT_READY the way the RESS proxy client
    // does -- ChunkFetchFailure is a hard failure for Spark's ShuffleBlockFetcherIterator. So for
    // defaultApi we NEVER fast-fail NOT_READY; we hold the fetch open and wait for the producing
    // future (which parks on registerRangeWaiter until the block is compressed).
    static final boolean READER_DEFAULT_API = readerDefaultApiConf();

    // Without a started service (a handler unit test) the handoff gate is off: wait for the
    // producer, as the stock reader requires.
    private static boolean gateOnReceiveConf() {
        RessConf c = RessShuffleService.confOrNull();
        return c != null && c.gateOnReceive();
    }

    private static boolean readerDefaultApiConf() {
        RessConf c = RessShuffleService.confOrNull();
        return c == null || c.readerDefaultApi();
    }
    public static final String NOT_READY_MARKER = "[RESS_NOT_READY]";

    private static final Method STREAM_ID_METHOD = lookupMethod("streamId");
    private static final Method CHUNK_INDEX_METHOD = lookupMethod("chunkIndex");
    private static final Field STREAM_ID_FIELD = lookupField("streamId");
    private static final Field CHUNK_INDEX_FIELD = lookupField("chunkIndex");

    /** Spark's standard handler, used as the fallback for streams we don't own. */
    private final ChunkFetchRequestHandler fallback;
    private final RessNvtx nvtx;
    /** Serve blocked on the producer for at least this long -> report a stall. */
    private static final long SERVE_PRODUCE_WAIT_LOG_MS = 50L;

    /** The channel's client: its id is the app the connection authenticated as, if any. */
    private final TransportClient client;
    /** Holds each stream's app, for the authorization check Spark's handler makes. */
    private final StreamManager streamManager;

    public RessChunkFetchHandler(ChunkFetchRequestHandler fallback, RessNvtx nvtx,
                                 TransportClient client, StreamManager streamManager) {
        this.fallback = fallback;
        this.nvtx = nvtx;
        this.client = client;
        this.streamManager = streamManager;
    }

    @Override
    protected void channelRead0(ChannelHandlerContext ctx, ChunkFetchRequest req) throws Exception {
        StreamChunkId id = req.streamChunkId;
        final long streamId = streamId(id);
        final int chunkIndex = chunkIndex(id);
        CompletableFuture<ManagedBuffer> cf = RessAsyncStreamRegistry.get(streamId, chunkIndex);
        if (cf == null) {
            // Not one of ours (also ESS pass-through mode): delegate to Spark's handler.
            if (fallback != null) {
                fallback.channelRead(ctx, req);
            } else {
                ctx.writeAndFlush(new ChunkFetchFailure(id,
                    "[RESS] no async stream registered for streamId=" + streamId
                        + " chunkIndex=" + chunkIndex));
            }
            return;
        }

        // Spark's ChunkFetchRequestHandler makes this check for the streams it serves: with
        // authentication on, only a connection authenticated as the stream's app may read it.
        try {
            streamManager.checkAuthorization(client, streamId);
        } catch (SecurityException | IllegalArgumentException e) {
            ctx.writeAndFlush(new ChunkFetchFailure(id, e.getMessage()));
            return;
        }

        if (cf.isDone() && !cf.isCompletedExceptionally()) {
            // Fast path: data already produced; any latency is round-trip/Netty.
            nvtx.push("RESS:chunkServe:fast");
            try {
                ManagedBuffer buf = cf.getNow(null);
                writeSuccess(ctx, id, buf);
            } finally {
                nvtx.pop();
            }
            return;
        }

        // Slow path: write on whichever thread completes the future (writeAndFlush is async).
        // whenComplete also handles failure. The producer wait is tracked as a cross-thread
        // NVTX range.
        if (GATE_ON_RECEIVE && !READER_DEFAULT_API) {
            // gate-on-receive: reply NOT_READY now so the handoff reader's peer client frees its
            // FetchGate permit and retries. chunkServed() is not called, so the stream stays
            // registered and the retry finds the same future.
            RessGauges.incServeNotReady();
            ctx.writeAndFlush(new ChunkFetchFailure(id,
                NOT_READY_MARKER + " stream=" + streamId + " chunk=" + chunkIndex));
            return;
        }
        long startNs = System.nanoTime();
        AutoCloseable awaitRange = nvtx.startRange("RESS:chunkServe:awaitProduce");
        cf.whenComplete((buf, err) -> {
            nvtx.endRange(awaitRange);
            long waitMs = (System.nanoTime() - startNs) / 1_000_000L;
            if (waitMs >= SERVE_PRODUCE_WAIT_LOG_MS) {
                // Serve waited on compress/drain to make this chunk ready.
                RessStall.report("serve-produce-wait", waitMs, -1L, -1L, -1,
                    "stream=" + streamId + " chunk=" + chunkIndex);
            }
            nvtx.push("RESS:chunkServe:write");
            try {
                if (err != null || buf == null) {
                    String msg = err == null ? "buf was null" : err.toString();
                    LOG.log(Level.WARNING,
                        "[RESS] async chunk fetch failed streamId=" + streamId
                            + " chunkIndex=" + chunkIndex, err);
                    ctx.writeAndFlush(new ChunkFetchFailure(id, msg)).addListener(future ->
                        RessAsyncStreamRegistry.chunkServed(streamId));
                } else {
                    writeSuccess(ctx, id, buf);
                }
            } finally {
                nvtx.pop();
            }
        });
    }

    /** Writes ChunkFetchSuccess. On success Netty consumes the buffer's refcount; on a write
     *  failure the listener releases it. */
    private static void writeSuccess(ChannelHandlerContext ctx, StreamChunkId id, ManagedBuffer buf) {
        final long streamId = streamId(id);
        final int chunkIndex = chunkIndex(id);
        final long bytes = buf == null ? 0L : buf.size();
        // Claim the buffer: if a stream sweep / channelClosed already released it, writing
        // would serialize freed pool memory.
        if (buf instanceof MultiTierManagedBuffer
                && !((MultiTierManagedBuffer) buf).claimForNettyWrite()) {
            ctx.writeAndFlush(new ChunkFetchFailure(id,
                "[RESS] buffer reclaimed before serve streamId=" + streamId
                    + " chunkIndex=" + chunkIndex));
            RessAsyncStreamRegistry.chunkServed(streamId);
            return;
        }
        if (buf instanceof MultiTierManagedBuffer) {
            io.netty.channel.ChannelOutboundBuffer ob = ctx.channel().unsafe().outboundBuffer();
            ((MultiTierManagedBuffer) buf).noteWriteCalled(
                ob == null ? -1L : ob.totalPendingWriteBytes(), ob == null ? -1 : ob.size(),
                ctx.channel().id().asShortText());
        }
        // From here Netty owns `buf`: convertToNetty()->deallocate on success, or
        // the write-failure listener below on error.
        ChunkFetchSuccess resp = new ChunkFetchSuccess(id, buf);
        ctx.writeAndFlush(resp).addListener(chunkWritten(streamId, chunkIndex, bytes, buf, ""));
    }

    /**
     * Completion listener for a served chunk's writeAndFlush: logs {@code [RESS_WRITE]} with the
     * time from now to completion (Netty encode plus socket drain) at FINE, or at WARNING with the
     * cause on failure; releases {@code buf} if the write failed; counts the chunk served.
     */
    static ChannelFutureListener chunkWritten(
            long streamId, int chunkIndex, long bytes, ManagedBuffer buf, String suffix) {
        final long writeStartNs = System.nanoTime();
        return future -> {
            long writeNs = System.nanoTime() - writeStartNs;
            long writeMs = writeNs / 1_000_000L;
            if (future.isSuccess()) {
                RessGauges.addServeWrite(bytes, writeNs);
            }
            Level level = future.isSuccess() ? Level.FINE : Level.WARNING;
            if (LOG.isLoggable(level)) {
                LOG.log(level, String.format(
                    "[RESS_WRITE] stream=%d chunk=%d bytes=%d writeMs=%d ok=%b%s",
                    streamId, chunkIndex, bytes, writeMs, future.isSuccess(), suffix),
                    future.cause());
            }
            if (!future.isSuccess()) {
                try { buf.release(); } catch (Throwable ignored) { /* best-effort */ }
            }
            RessAsyncStreamRegistry.chunkServed(streamId);
        };
    }

    private static Method lookupMethod(String name) {
        try {
            return StreamChunkId.class.getMethod(name);
        } catch (NoSuchMethodException e) {
            return null;
        }
    }

    private static Field lookupField(String name) {
        try {
            return StreamChunkId.class.getField(name);
        } catch (NoSuchFieldException e) {
            return null;
        }
    }

    private static long streamId(StreamChunkId id) {
        try {
            if (STREAM_ID_METHOD != null) {
                return ((Number) STREAM_ID_METHOD.invoke(id)).longValue();
            }
            if (STREAM_ID_FIELD != null) {
                return STREAM_ID_FIELD.getLong(id);
            }
        } catch (ReflectiveOperationException e) {
            throw new IllegalStateException("Unable to read Spark StreamChunkId.streamId", e);
        }
        throw new IllegalStateException("No compatible Spark StreamChunkId streamId accessor");
    }

    private static int chunkIndex(StreamChunkId id) {
        try {
            if (CHUNK_INDEX_METHOD != null) {
                return ((Number) CHUNK_INDEX_METHOD.invoke(id)).intValue();
            }
            if (CHUNK_INDEX_FIELD != null) {
                return CHUNK_INDEX_FIELD.getInt(id);
            }
        } catch (ReflectiveOperationException e) {
            throw new IllegalStateException("Unable to read Spark StreamChunkId.chunkIndex", e);
        }
        throw new IllegalStateException("No compatible Spark StreamChunkId chunkIndex accessor");
    }
}
