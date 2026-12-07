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

import io.netty.channel.Channel;
import org.apache.spark.network.buffer.ManagedBuffer;

import java.util.Set;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.Collections;
import java.util.Iterator;
import java.util.Map;

/**
 * Per-NM registry of {@code (streamId, chunkIndex) -> CompletableFuture<ManagedBuffer>}. Filled by
 * {@link RessBlockHandler#handleFetchShuffleBlocks} per fetch RPC; read by
 * {@link RessChunkFetchHandler}, which writes the chunk from a {@code whenComplete} callback so the
 * event loop never blocks. Entries are dropped when every chunk is answered or the client channel
 * closes. Thread-safe: maps are concurrent and a stream's chunk array is never mutated after
 * {@link #register}.
 */
public final class RessAsyncStreamRegistry {

    private RessAsyncStreamRegistry() {}

    /** One per stream; {@code chunks} is immutable after register. */
    static final class ServedStream {
        final CompletableFuture<ManagedBuffer>[] chunks;
        final Channel channel;
        final long createdNanos;
        // Refreshed on every access; the sweep ages on this so an active slow reader is kept.
        volatile long lastAccessNanos;
        final AtomicInteger servedChunks = new AtomicInteger();
        ServedStream(CompletableFuture<ManagedBuffer>[] chunks, Channel channel) {
            this.chunks = chunks;
            this.channel = channel;
            this.createdNanos = System.nanoTime();
            this.lastAccessNanos = this.createdNanos;
        }
    }

    private static final ConcurrentHashMap<Long, ServedStream> STREAMS = new ConcurrentHashMap<>();

    /** Streams per fetch channel, so channelInactive can drop (and release) abandoned ones. */
    private static final ConcurrentHashMap<Channel, Set<Long>> CHANNEL_STREAMS =
        new ConcurrentHashMap<>();

    /** Register per-chunk futures (index = chunkIndex) for {@code streamId} on {@code channel}.
     *  The caller must not mutate the array afterwards. */
    public static void register(long streamId, CompletableFuture<ManagedBuffer>[] cfs,
                                Channel channel) {
        STREAMS.put(streamId, new ServedStream(cfs, channel));
        if (channel != null) {
            CHANNEL_STREAMS
                .computeIfAbsent(channel,
                    k -> Collections.newSetFromMap(new ConcurrentHashMap<>()))
                .add(streamId);
        }
    }

    /** Remove all streams of a closed channel and release their completed buffers. */
    public static int channelClosed(Channel channel) {
        Set<Long> streamIds = CHANNEL_STREAMS.remove(channel);
        if (streamIds == null) return 0;
        int removed = 0;
        for (Long sid : streamIds) {
            ServedStream e = STREAMS.remove(sid);
            if (e != null) {
                releaseEntryBuffers(e);
                removed++;
            }
        }
        return removed;
    }

    /** Release buffers held by completed futures. A {@link MultiTierManagedBuffer} is released only
     *  if this sweep wins {@link MultiTierManagedBuffer#claimForReleaseBySweep()}; one already
     *  claimed for a Netty write is freed by Netty. */
    private static void releaseEntryBuffers(ServedStream e) {
        for (CompletableFuture<ManagedBuffer> cf : e.chunks) {
            if (cf != null && cf.isDone() && !cf.isCompletedExceptionally()) {
                ManagedBuffer buf = cf.getNow(null);
                if (buf != null) {
                    if (buf instanceof MultiTierManagedBuffer
                            && !((MultiTierManagedBuffer) buf).claimForReleaseBySweep()) {
                        continue;
                    }
                    try { buf.release(); } catch (Throwable ignored) {}
                }
            }
        }
    }

    /** Future for {@code (streamId, chunkIndex)}; null if unknown (caller uses the sync handler) */
    public static CompletableFuture<ManagedBuffer> get(long streamId, int chunkIndex) {
        ServedStream e = STREAMS.get(streamId);
        if (e == null || chunkIndex < 0 || chunkIndex >= e.chunks.length) return null;
        e.lastAccessNanos = System.nanoTime();
        return e.chunks[chunkIndex];
    }

    /** Drop the entry. Does not release buffers: Netty releases them after writing, so a
     *  release here would double-free. */
    public static void remove(long streamId) {
        ServedStream e = STREAMS.remove(streamId);
        if (e != null && e.channel != null) {
            Set<Long> streamIds = CHANNEL_STREAMS.get(e.channel);
            if (streamIds != null) {
                streamIds.remove(streamId);
                if (streamIds.isEmpty()) {
                    CHANNEL_STREAMS.remove(e.channel, streamIds);
                }
            }
        }
    }

    /** Count one chunk answered (written or failed); drop the entry after the last. Buffers are
     *  not released here (Netty owns successful ones). */
    public static void chunkServed(long streamId) {
        ServedStream e = STREAMS.get(streamId);
        if (e == null) {
            return;
        }
        e.lastAccessNanos = System.nanoTime();
        if (e.servedChunks.incrementAndGet() >= e.chunks.length) {
            remove(streamId);
        }
    }

    /** Sweep inactive-channel streams idle longer than {@code maxAgeNanos} and release their
     *  buffers. Called when the pageable pool is exhausted. Returns the number swept. */
    public static int sweepOlderThan(long maxAgeNanos) {
        long now = System.nanoTime();
        int swept = 0;
        Iterator<Map.Entry<Long, ServedStream>> it = STREAMS.entrySet().iterator();
        while (it.hasNext()) {
            Map.Entry<Long, ServedStream> me = it.next();
            ServedStream e = me.getValue();
            // A stream with an active channel is owned and is never reaped here; owners clean up
            // via chunkServed, task abort or channelClosed (which also fires on RST/timeout).
            if (e.channel != null && e.channel.isActive()) continue;
            if (now - e.lastAccessNanos > maxAgeNanos) {
                it.remove();
                releaseEntryBuffers(e);
                // Drop from per-channel tracking so channelClosed does not double-release.
                Long sid = me.getKey();
                for (Set<Long> set : CHANNEL_STREAMS.values()) {
                    set.remove(sid);
                }
                swept++;
            }
        }
        return swept;
    }

    /** Diagnostic: live streams/chunks and completed buffer count/bytes, for OOM logs. */
    public static String liveSummary() {
        int streams = 0;
        long totalChunks = 0;
        long completedChunks = 0;
        long completedBytes = 0;
        int channels = CHANNEL_STREAMS.size();
        for (ServedStream e : STREAMS.values()) {
            streams++;
            long localChunks = 0;
            long localCompleted = 0;
            long localBytes = 0;
            for (CompletableFuture<ManagedBuffer> cf : e.chunks) {
                if (cf == null) continue;
                localChunks++;
                if (cf.isDone() && !cf.isCompletedExceptionally()) {
                    ManagedBuffer buf = cf.getNow(null);
                    if (buf != null) {
                        localCompleted++;
                        try { localBytes += buf.size(); } catch (Throwable ignored) {}
                    }
                }
            }
            totalChunks += localChunks;
            completedChunks += localCompleted;
            completedBytes += localBytes;
        }
        StringBuilder sb = new StringBuilder();
        sb.append("streams=").append(streams)
          .append(" channels=").append(channels)
          .append(" totalChunks=").append(totalChunks)
          .append(" completedChunks=").append(completedChunks)
          .append(" completedBytesMiB=").append(completedBytes >> 20);
        return sb.toString();
    }
}
