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

package com.nvidia.spark.rapids.ress.handoff;
import com.nvidia.spark.rapids.ress.RessShuffleService;

import com.nvidia.spark.rapids.ress.metrics.RessMetrics;

import com.nvidia.spark.rapids.ress.rpc.*;

import ai.rapids.cudf.HostMemoryBuffer;

import java.util.ArrayList;
import java.util.Iterator;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.ConcurrentLinkedQueue;
import java.util.concurrent.Semaphore;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicLong;
import java.util.concurrent.atomic.AtomicReference;
import java.util.logging.Level;
import java.util.logging.Logger;
import io.netty.channel.Channel;
import java.util.concurrent.locks.ReentrantLock;

/**
 * In-flight state for fetch-handoff batches.
 *
 * <p>The reducer-side chunk window preserves decode/assemble overlap for a
 * task. The optional service-wide stream gate can limit how many streams an NM
 * decodes at once, but q50 showed the default gate was too restrictive, so the
 * gate is disabled by default and backpressure comes from reducer windows plus
 * pinned-memory pressure.
 *
 * <p>The leak-detector sweep is kept for completeness — if a reducer dies
 * mid-flight without sending {@code BatchAbort} AND channel teardown's
 * {@link #abortChannel(Channel)} somehow misses the batch, the pinned
 * buffer would otherwise sit forever. With the generous timeout the sweep
 * doesn't fire on the hot path.
 */
public final class RessFetchHandoffRegistry implements AutoCloseable {
    private static final Logger LOG = Logger.getLogger(RessFetchHandoffRegistry.class.getName());

    /**
     * DECODING — phase 1 is running, pinned buffer not yet populated. Cannot
     *            be abandoned by stale-sweep (decode may be taking longer than
     *            the READY timeout) and cannot be accepted.
     * READY    — pinned buffer populated, awaiting AcceptInto. May be abandoned
     *            by stale-sweep if reducer never sends AcceptInto and the
     *            channel-close path missed it.
     * ACCEPTED — AcceptInto received and CAS'd state from READY. Owns the H2D.
     * COMPLETED/ABORTED/ABANDONED — terminal.
     */
    enum HandoffBatchState {
        DECODING,
        READY,
        ACCEPTED,
        COMPLETED,
        ABORTED,
        ABANDONED
    }

    static final class HandoffBatch {
        final long batchId;
        final long streamId;
        final int chunkIndex;
        final String appId;
        final int shuffleId;
        final Channel channel;
        final long createdNs;
        volatile long actualBytes;
        volatile long readyNs;
        volatile long acceptedNs;
        final AtomicReference<HandoffBatchState> state;
        /** Host buffer holding the decompressed batch ready for H2D. Usually
         *  allocated from cuDF's PinnedMemoryPool, with pageable fallback when
         *  pinned memory is full. Released by phase 2 (or by abort/abandon
         *  cleanup); exactly one path must release it. */
        private final AtomicReference<HostMemoryBuffer> pinned = new AtomicReference<>();
        /** Ready-ahead budget bytes charged for this batch; released exactly once
         *  when the host buffer is freed (see {@link #releasePinnedQuiet}). */
        private final AtomicLong readyAheadCharged =
            new AtomicLong();
        /** Total rows in the concatenated payload, sum across kudo headers. */
        volatile int numRows;
        /** True when the host buffer is the decoder's pageable fallback, not pinned. */
        volatile boolean pageable;
        HandoffBatch(long batchId, long streamId, int chunkIndex,
              String appId, int shuffleId, Channel channel, long actualBytes) {
            this.batchId = batchId;
            this.streamId = streamId;
            this.chunkIndex = chunkIndex;
            this.appId = appId;
            this.shuffleId = shuffleId;
            this.channel = channel;
            this.actualBytes = actualBytes;
            this.createdNs = System.nanoTime();
            this.readyNs = this.createdNs;
            this.state = new AtomicReference<>(HandoffBatchState.DECODING);
        }

        boolean setPinned(HostMemoryBuffer p) {
            return pinned.compareAndSet(null, p);
        }

        HostMemoryBuffer pinned() {
            return pinned.get();
        }

        /** Close the pinned buffer if this batch still owns it. Idempotent. */
        void releasePinnedQuiet() {
            HostMemoryBuffer p = pinned.getAndSet(null);
            if (p != null) {
                p.close();
            }
            releaseReadyAheadBytes(readyAheadCharged.getAndSet(0L));
        }
    }

    static final class HandoffStream {
        final long streamId;
        final FetchAndDecodeRequest req;
        final Channel channel;
        final long createdNs;
        final ConcurrentLinkedQueue<HandoffBatch> readyQueue = new ConcurrentLinkedQueue<>();
        final Set<Long> batchIds = ConcurrentHashMap.newKeySet();
        final AtomicInteger nextChunkIndex = new AtomicInteger();
        final AtomicInteger inFlight = new AtomicInteger();
        final int maxConcurrent;
        final AtomicLong chunksEmitted = new AtomicLong();
        final AtomicLong totalBytes = new AtomicLong();
        final boolean holdsStreamGate;
        final AtomicBoolean closed = new AtomicBoolean(false);
        final AtomicBoolean exhausted = new AtomicBoolean(false);
        // Serializes chunk production per stream: the ChunkDecoder is a single-
        // consumer object (hasNext/nextChunk) and concurrent fetch-next prefetches
        // for the same stream would otherwise race it (manifests as "stream is
        // closed" / null chunks). Different streams still produce fully in parallel.
        final ReentrantLock produceLock =
            new ReentrantLock();
        volatile ChunkDecoder decoder;

        HandoffStream(long streamId, FetchAndDecodeRequest req, Channel channel,
               boolean holdsStreamGate) {
            this.streamId = streamId;
            this.req = req;
            this.channel = channel;
            this.createdNs = System.nanoTime();
            this.holdsStreamGate = holdsStreamGate;
            this.maxConcurrent = Math.max(1, req.maxConcurrent);
        }
    }

    private final AtomicLong streamIds = new AtomicLong(1L);
    private final AtomicLong batchIds = new AtomicLong(1L);
    private final ConcurrentHashMap<Long, HandoffStream> streams = new ConcurrentHashMap<>();
    private final ConcurrentHashMap<Long, HandoffBatch> inflight = new ConcurrentHashMap<>();
    private final ConcurrentHashMap<Channel, Set<Long>> channelStreams = new ConcurrentHashMap<>();
    private final ConcurrentHashMap<Channel, Set<Long>> channelBatches = new ConcurrentHashMap<>();
    private final long batchTimeoutMs;
    // NM-wide cap on decoded-but-unaccepted (READY + in-flight) handoff host bytes.
    // The server decode-pump produces READY batches ahead of the reducer's AcceptInto;
    // with only a per-stream count window (maxConcurrentPerReducer) and no global byte
    // bound, hundreds of streams pile decoded batches into host memory faster than
    // reducers accept them, saturating nonPinned AND the pinned pool (which drives cuDF
    // onto a degraded path -> sticky cudaErrorIllegalAddress). This caps the decode-ahead
    // by bytes; producers wait (soft) until reducers accept and free. The look-ahead
    // blocks are re-fetchable, so a future step can evict/spill instead of only waiting.
    private static final long READY_AHEAD_BUDGET_BYTES =
        RessShuffleService.getConf().readyAheadBudgetBytes(); // 4 GiB NM-wide
    private static final long READY_AHEAD_WAIT_MS =
        RessShuffleService.getConf().readyAheadWaitMs();
    private static final AtomicLong READY_AHEAD_BYTES =
        new AtomicLong();
    private static final AtomicLong READY_AHEAD_WAITS =
        new AtomicLong();
    private static final Object READY_AHEAD_LOCK = new Object();
    /** T103: per-thread attribution of the most recent createReadyBatch wait, read by the
     *  emit path so one chunk's produce time can be split into its causes. */
    public static final ThreadLocal<Long> LAST_WINDOW_WAIT_NS = ThreadLocal.withInitial(() -> 0L);
    public static final ThreadLocal<Long> LAST_READYAHEAD_WAIT_NS = ThreadLocal.withInitial(() -> 0L);
    public static final ThreadLocal<Long> LAST_SWEEP_NS = ThreadLocal.withInitial(() -> 0L);

    /** Release {@code bytes} of ready-ahead budget and wake any producer waiting
     *  in {@link #awaitReadyAheadBudget}. Called when a batch's host buffer is
     *  freed (accept H2D done / abort / abandon). */
    static void releaseReadyAheadBytes(long bytes) {
        if (bytes <= 0L) return;
        READY_AHEAD_BYTES.addAndGet(-bytes);
        synchronized (READY_AHEAD_LOCK) {
            READY_AHEAD_LOCK.notifyAll();
        }
    }

    /** Block (soft) until the NM-wide decoded-ahead footprint is under budget, so
     *  the server does not decode further ahead than reducers are consuming. Soft:
     *  proceeds after READY_AHEAD_WAIT_MS to avoid stalling a producer indefinitely. */
    private void awaitReadyAheadBudget(HandoffStream stream) throws InterruptedException {
        if (READY_AHEAD_BUDGET_BYTES <= 0L) return;
        long deadline = System.nanoTime() + READY_AHEAD_WAIT_MS * 1_000_000L;
        boolean waited = false;
        synchronized (READY_AHEAD_LOCK) {
            while (READY_AHEAD_BYTES.get() >= READY_AHEAD_BUDGET_BYTES) {
                if (stream != null && stream.closed.get()) return;
                long remMs = (deadline - System.nanoTime()) / 1_000_000L;
                if (remMs <= 0L) {
                    READY_AHEAD_WAITS.incrementAndGet();
                    return;   // soft cap: proceed rather than stall the producer
                }
                waited = true;
                READY_AHEAD_LOCK.wait(remMs);
            }
        }
        if (waited && LOG.isLoggable(Level.FINE)) {
            LOG.fine(String.format(
                "[RESS_HANDOFF] readyAhead admit streamId=%d readyBytes=%d budget=%d",
                stream == null ? -1L : stream.streamId,
                READY_AHEAD_BYTES.get(), READY_AHEAD_BUDGET_BYTES));
        }
    }

    private final Semaphore streamGate;
    private final int streamGateMaxPermits;
    private final AtomicInteger streamGateWaiters = new AtomicInteger();

    public RessFetchHandoffRegistry(long batchTimeoutMs, int maxConcurrentStreams) {
        this.batchTimeoutMs = Math.max(1L, batchTimeoutMs);
        this.streamGateMaxPermits = Math.max(0, maxConcurrentStreams);
        this.streamGate = streamGateMaxPermits > 0
            ? new Semaphore(streamGateMaxPermits, true) : null;
    }

    HandoffStream createStream(FetchAndDecodeRequest req, Channel channel) throws InterruptedException {
        boolean holdsGate = reserveStreamGate(req);
        long id = streamIds.getAndIncrement();
        HandoffStream stream = new HandoffStream(id, req, channel, holdsGate);
        streams.put(id, stream);
        if (channel != null) {
            channelStreams
                .computeIfAbsent(channel, k -> ConcurrentHashMap.newKeySet())
                .add(id);
        }
        if (LOG.isLoggable(Level.FINE)) {
            LOG.fine(String.format(
                "[RESS_STREAM] open streamId=%d task=%d maps=%d sources=%d "
                    + "targetBatchBytes=%d maxConcurrent=%d streamGate=%s",
                id, req.taskAttemptId, req.mapIds == null ? 0 : req.mapIds.length,
                req.sourceCount(), req.targetBatchBytes, stream.maxConcurrent,
                streamGate == null ? "disabled" :
                    String.format("%d/%d", streamGate.availablePermits(), streamGateMaxPermits)));
        }
        return stream;
    }

    private boolean reserveStreamGate(FetchAndDecodeRequest req) throws InterruptedException {
        if (streamGate == null) {
            return false;
        }
        if (streamGate.tryAcquire()) {
            return true;
        }
        long waitStartNs = System.nanoTime();
        int waiters = streamGateWaiters.incrementAndGet();
        LOG.info(String.format(
            "[RESS_STREAM] gate-await task=%d maps=%d sources=%d permits=%d/%d waiters=%d",
            req.taskAttemptId, req.mapIds == null ? 0 : req.mapIds.length,
            req.sourceCount(), streamGate.availablePermits(), streamGateMaxPermits, waiters));
        try {
            streamGate.acquire();
        } finally {
            streamGateWaiters.decrementAndGet();
        }
        long waitMs = TimeUnit.NANOSECONDS.toMillis(System.nanoTime() - waitStartNs);
        LOG.info(String.format(
            "[RESS_STREAM] gate-acquired task=%d waitMs=%d permits=%d/%d",
            req.taskAttemptId, waitMs, streamGate.availablePermits(), streamGateMaxPermits));
        return true;
    }

    HandoffStream lookupStream(long streamId) {
        return streams.get(streamId);
    }

    /** The app of stream {@code streamId}, or null if there is no such stream. */
    String streamAppId(long streamId) {
        HandoffStream stream = streams.get(streamId);
        return stream == null ? null : stream.req.appId;
    }

    /** The app of in-flight batch {@code batchId}, or null if there is no such batch. */
    String batchAppId(long batchId) {
        HandoffBatch b = inflight.get(batchId);
        return b == null ? null : b.appId;
    }

    void setDecoder(HandoffStream stream, ChunkDecoder decoder) {
        if (stream == null) {
            if (decoder != null) {
                try { decoder.close(); } catch (Throwable ignored) {}
            }
            return;
        }
        if (stream.closed.get()) {
            if (decoder != null) {
                try { decoder.close(); } catch (Throwable ignored) {}
            }
            throw new IllegalStateException("[RESS_HANDOFF] stream is closed");
        }
        ChunkDecoder old = stream.decoder;
        stream.decoder = decoder;
        if (old != null && old != decoder) {
            try { old.close(); } catch (Throwable ignored) {}
        }
    }

    void markStreamExhausted(long streamId) {
        HandoffStream stream = streams.get(streamId);
        if (stream != null) {
            stream.exhausted.set(true);
            if (stream.inFlight.get() == 0) {
                closeStream(streamId, true);
            }
        }
    }

    HandoffBatch createReadyBatch(HandoffStream stream, long actualBytes) throws InterruptedException {
        long t0 = System.nanoTime();
        sweepStaleReadyBatches();
        if (stream == null || stream.closed.get()) {
            throw new IllegalStateException("[RESS_HANDOFF] stream is closed");
        }
        long tSweep = System.nanoTime();
        reserveStreamWindow(stream);
        long tWindow = System.nanoTime();
        awaitReadyAheadBudget(stream);
        long tReadyAhead = System.nanoTime();
        // T103: attribute preDecode time. Without this split, "admission + gather" is one
        // opaque number and the two throttles cannot be told apart from the network.
        LAST_WINDOW_WAIT_NS.set(tWindow - tSweep);
        LAST_READYAHEAD_WAIT_NS.set(tReadyAhead - tWindow);
        LAST_SWEEP_NS.set(tSweep - t0);
        long id = batchIds.getAndIncrement();
        boolean registered = false;
        try {
            HandoffBatch b = new HandoffBatch(id, stream.streamId, stream.nextChunkIndex.getAndIncrement(),
                stream.req.appId, stream.req.shuffleId, stream.channel, actualBytes);
            stream.batchIds.add(id);
            inflight.put(id, b);
            if (stream.channel != null) {
                channelBatches
                    .computeIfAbsent(stream.channel, k -> ConcurrentHashMap.newKeySet())
                    .add(id);
            }
            registered = true;
            life(b, "REGISTER", "decode-start");
            // Charge the ready-ahead budget for this batch's host footprint; released
            // in releasePinnedQuiet when the batch's buffer is freed.
            long charge = Math.max(0L, actualBytes);
            if (charge > 0L) {
                b.readyAheadCharged.set(charge);
                READY_AHEAD_BYTES.addAndGet(charge);
            }
            return b;
        } finally {
            if (!registered) {
                releaseStreamWindow(stream);
            }
        }
    }

    /**
     * Register one more in-flight batch on this stream.
     *
     * <p>There is deliberately NO count-based window here any more. This used to block on
     * {@code windowSem.acquire()}, a hard cap on the NUMBER of in-flight batches
     * ({@code maxConcurrent}, default 2). A permit is only returned by {@link #complete}, which
     * runs after the reducer's H2D barrier -- so the producer waited on the consumer, while the
     * consumer waited for the very chunk this call was trying to produce. Measured in
     * application_1787842084579_0098 (q202): 17 threads parked here, 29 reducers parked in
     * {@code completedReady.take()}, 51 tasks queued on the GPU semaphore, and every serve pool
     * idle at 0/16.
     *
     * <p>It was also pointless. A count of chunks bounds no memory -- spec 001 FR-046 rejected the
     * identical reasoning on the client ("N chunks of unspecified size bound no memory at all").
     * The real bound is {@link #awaitReadyAheadBudget}, applied immediately after this call, which
     * counts BYTES and is deliberately soft so a producer is never stalled indefinitely.
     *
     * <p>{@code inFlight} is still tracked: {@link #closeStream} finishes a stream on
     * {@code remaining == 0 && exhausted}, which is independent of any window.
     */
    private void reserveStreamWindow(HandoffStream stream) {
        if (stream.closed.get()) {
            throw new IllegalStateException("[RESS_HANDOFF] stream is closed");
        }
        stream.inFlight.incrementAndGet();
    }

    HandoffBatch lookup(long batchId) {
        return inflight.get(batchId);
    }

    /**
     * Phase-1 caller has populated the pinned buffer and is publishing the
     * batch. Transitions DECODING → READY. Returns true on success. If the
     * batch was abandoned mid-decode (shouldn't happen — DECODING is sweep-
     * exempt — but defensive), returns false and caller should release the
     * pinned buffer it produced.
     */
    boolean markReady(HandoffBatch b) {
        if (b == null) return false;
        b.readyNs = System.nanoTime();
        if (!b.state.compareAndSet(HandoffBatchState.DECODING, HandoffBatchState.READY)) {
            LOG.warning(String.format(
                "[RESS_HANDOFF_LIFE] markReady-refused batch=%d stream=%d shuffle=%d "
                    + "actualState=%s reason=not-DECODING (abandoned mid-decode?)",
                b.batchId, b.streamId, b.shuffleId, b.state.get()));
            return false;
        }
        HandoffStream stream = streams.get(b.streamId);
        if (stream != null) {
            stream.readyQueue.add(b);
            stream.chunksEmitted.incrementAndGet();
            stream.totalBytes.addAndGet(Math.max(0L, b.actualBytes));
        }
        life(b, "READY", "decode-done");
        return true;
    }

    /**
     * Phase-2 caller: atomic READY → ACCEPTED. Returns the batch on success,
     * null if the batch is unknown or not in READY. {@link #lookup(long)} for
     * a non-mutating peek.
     */
    private static final boolean LIFE_LOG =
        "1".equals(System.getenv("RESS_HANDOFF_LIFE_LOG"));

    /** Per-batch lifecycle trace so a batch's disappearance can be explained. Removal /
     *  abandon / accept-refused lines are ALWAYS logged (WARN) -- they are rare (failure
     *  paths) and are the reason a reducer sees "unknown or expired batch". The high-volume
     *  REGISTER / READY / ACCEPT / COMPLETE lines are gated behind RESS_HANDOFF_LIFE_LOG=1. */
    private static void life(HandoffBatch b, String event, String reason) {
        if (!LIFE_LOG || b == null) return;
        LOG.info(String.format(
            "[RESS_HANDOFF_LIFE] batch=%d stream=%d shuffle=%d state=%s event=%s reason=%s",
            b.batchId, b.streamId, b.shuffleId, b.state.get(), event, reason));
    }

    HandoffBatch accept(long batchId) {
        sweepStaleReadyBatches();
        HandoffBatch b = inflight.get(batchId);
        if (b == null) return null;
        if (!b.state.compareAndSet(HandoffBatchState.READY, HandoffBatchState.ACCEPTED)) {
            // Not READY: already accepted (concurrent duplicate), or moved to a terminal
            // state (aborted/abandoned/completed by a stream-close or sweep) before the
            // reducer got here. Surface the ACTUAL state so the reducer's "unknown or
            // expired batch" can be traced to a cause.
            LOG.warning(String.format(
                "[RESS_HANDOFF_LIFE] accept-refused batch=%d stream=%d shuffle=%d "
                    + "actualState=%s reason=not-READY-at-accept",
                b.batchId, b.streamId, b.shuffleId, b.state.get()));
            return null;
        }
        life(b, "ACCEPT", "reducer-accept");
        b.acceptedNs = System.nanoTime();
        return b;
    }

    /** Caller has finished the H2D and now hands the device buffer to the
     *  reducer. The returned batch's {@code pinned} is already cleared. */
    HandoffBatch complete(long batchId) {
        HandoffBatch b = inflight.remove(batchId);
        if (b == null) return null;
        removeBatchFromChannelIndex(b);
        b.state.set(HandoffBatchState.COMPLETED);
        b.releasePinnedQuiet();
        finishBatchInStream(b, true);
        life(b, "COMPLETE", "delivered");
        return b;
    }

    /** Caller failed mid-stream or the reducer aborted. */
    HandoffBatch abort(long batchId) {
        HandoffBatch b = cleanupBatch(batchId, HandoffBatchState.ABORTED, "abort-rpc");
        if (b == null) return null;
        finishBatchInStream(b, false);
        return b;
    }

    /** AcceptInto owns ACCEPTED batches. Use this from the H2D thread when it
     *  fails after {@link #accept(long)} has transferred ownership. */
    HandoffBatch abortAccepted(long batchId) {
        HandoffBatch b = inflight.remove(batchId);
        if (b == null) return null;
        removeBatchFromChannelIndex(b);
        b.state.set(HandoffBatchState.ABORTED);
        b.releasePinnedQuiet();
        finishBatchInStream(b, false);
        return b;
    }


    String snapshot() {
        int decoding = 0;
        int ready = 0;
        int accepted = 0;
        int terminal = 0;
        long decodingBytes = 0L;
        long readyBytes = 0L;
        long acceptedBytes = 0L;
        long terminalBytes = 0L;
        for (HandoffBatch b : inflight.values()) {
            HostMemoryBuffer pinned = b.pinned();
            long bytes = pinned == null ? 0L : pinned.getLength();
            HandoffBatchState state = b.state.get();
            switch (state) {
                case DECODING:
                    decoding++;
                    decodingBytes += bytes;
                    break;
                case READY:
                    ready++;
                    readyBytes += bytes;
                    break;
                case ACCEPTED:
                    accepted++;
                    acceptedBytes += bytes;
                    break;
                default:
                    terminal++;
                    terminalBytes += bytes;
                    break;
            }
        }
        return String.format(
            "handoffLive=[streams:%d inflight:%d decoding:%d/%dMiB "
                + "ready:%d/%dMiB accepted:%d/%dMiB terminal:%d/%dMiB]",
            streams.size(), inflight.size(),
            decoding, decodingBytes >> 20,
            ready, readyBytes >> 20,
            accepted, acceptedBytes >> 20,
            terminal, terminalBytes >> 20);
    }

    void removeApp(String appId) {
        for (Iterator<Map.Entry<Long, HandoffBatch>> it = inflight.entrySet().iterator(); it.hasNext(); ) {
            Map.Entry<Long, HandoffBatch> e = it.next();
            HandoffBatch b = e.getValue();
            if (appId.equals(b.appId)) {
                HandoffBatch cleaned = cleanupBatch(b.batchId, HandoffBatchState.ABANDONED, "app-removed");
                if (cleaned != null) {
                    finishBatchInStream(cleaned, false);
                }
            }
        }
        for (HandoffStream stream : new ArrayList<>(streams.values())) {
            if (appId.equals(stream.req.appId)) {
                closeStream(stream.streamId, false);
            }
        }
    }

    int abortChannel(Channel channel) {
        Set<Long> ids = channelBatches.remove(channel);
        Set<Long> streamIds = channelStreams.remove(channel);
        if (ids == null || ids.isEmpty()) {
            if (streamIds != null) {
                for (Long streamId : streamIds) {
                    closeStream(streamId, false);
                }
            }
            return 0;
        }
        int aborted = 0;
        List<Long> streamsToClose = new ArrayList<>();
        for (Long id : ids) {
            HandoffBatch b = cleanupBatch(id, HandoffBatchState.ABORTED, "channel-abort");
            if (b != null) {
                finishBatchInStream(b, false);
                streamsToClose.add(b.streamId);
                aborted++;
            }
        }
        if (streamIds != null) {
            streamsToClose.addAll(streamIds);
        }
        for (Long streamId : streamsToClose) {
            closeStream(streamId, false);
        }
        return aborted;
    }

    void closeStream(long streamId, boolean normal) {
        HandoffStream stream = streams.remove(streamId);
        if (stream == null || !stream.closed.compareAndSet(false, true)) {
            return;
        }
        removeStreamFromChannelIndex(stream);
        ChunkDecoder decoder = stream.decoder;
        stream.decoder = null;
        if (decoder != null) {
            try { decoder.close(); } catch (Throwable ignored) {}
        }
        if (stream.holdsStreamGate && streamGate != null) {
            streamGate.release();
        }
        for (Long batchId : new ArrayList<>(stream.batchIds)) {
            HandoffBatch b = cleanupBatch(batchId, normal ? HandoffBatchState.COMPLETED : HandoffBatchState.ABORTED,
                "stream-close-" + (normal ? "normal" : "abort"));
            if (b != null) {
                stream.batchIds.remove(batchId);
            }
        }
        stream.inFlight.set(0);
        long totalMs = TimeUnit.NANOSECONDS.toMillis(System.nanoTime() - stream.createdNs);
        int maps = stream.req.mapIds == null ? 0 : stream.req.mapIds.length;
        if (totalMs >= 100L || maps >= 10_000) {
            LOG.info(String.format(
                "[RESS_STREAM] close streamId=%d app=%s shuffle=%d task=%d maps=%d "
                    + "chunksEmitted=%d totalBytes=%d totalMs=%d",
                stream.streamId, stream.req.appId, stream.req.shuffleId, stream.req.taskAttemptId,
                maps, stream.chunksEmitted.get(), stream.totalBytes.get(), totalMs));
        } else if (LOG.isLoggable(Level.FINE)) {
            LOG.fine(String.format(
                "[RESS_STREAM] close streamId=%d app=%s shuffle=%d task=%d maps=%d "
                    + "chunksEmitted=%d totalBytes=%d totalMs=%d",
                stream.streamId, stream.req.appId, stream.req.shuffleId, stream.req.taskAttemptId,
                maps, stream.chunksEmitted.get(), stream.totalBytes.get(), totalMs));
        }
    }

    /**
     * Drop READY batches that no reducer has accepted within batchTimeoutMs.
     * Atomically CASes READY → ABANDONED so this can't race with a concurrent
     * AcceptInto on the same batch (whichever wins the CAS wins). DECODING
     * batches are intentionally skipped — phase-1 work may legitimately exceed
     * the READY timeout, and the in-progress decode owns the pinned buffer.
     *
     * <p>Leak-detector only — the only flow control we use is the reducer-side
     * GPU semaphore. With that the timeout should never trip on the hot path.
     */
    private void sweepStaleReadyBatches() {
        long nowNs = System.nanoTime();
        long timeoutNs = batchTimeoutMs * 1_000_000L;
        for (Iterator<Map.Entry<Long, HandoffBatch>> it = inflight.entrySet().iterator(); it.hasNext(); ) {
            Map.Entry<Long, HandoffBatch> e = it.next();
            HandoffBatch b = e.getValue();
            if (b.state.get() == HandoffBatchState.READY
                    && nowNs - b.readyNs >= timeoutNs
                    && b.state.compareAndSet(HandoffBatchState.READY, HandoffBatchState.ABANDONED)) {
                removeBatchFromChannelIndex(b);
                it.remove();
                b.releasePinnedQuiet();
                finishBatchInStream(b, false);
                LOG.warning(String.format(
                    "[RESS_HANDOFF] abandoned batch app=%s shuffle=%d batch=%d waitMs=%d",
                    b.appId, b.shuffleId, b.batchId,
                    TimeUnit.NANOSECONDS.toMillis(nowNs - b.readyNs)));
            }
        }
    }

    private HandoffBatch cleanupBatch(long batchId, HandoffBatchState terminalState, String reason) {
        HandoffBatch b = inflight.get(batchId);
        if (b == null) return null;
        HandoffBatchState prior = b.state.get();
        if (!claimBatchForCleanup(b, terminalState)) {
            return null;
        }
        inflight.remove(batchId, b);
        removeBatchFromChannelIndex(b);
        b.releasePinnedQuiet();
        // A READY batch removed here was NEVER accepted by its reducer -> that reducer's
        // AcceptInto will fail with "unknown or expired batch". Always surface removals of
        // READY batches and all abnormal terminals so the abandon can be traced to a cause.
        if (prior == HandoffBatchState.READY || terminalState == HandoffBatchState.ABORTED
                || terminalState == HandoffBatchState.ABANDONED) {
            LOG.warning(String.format(
                "[RESS_HANDOFF_LIFE] cleanup batch=%d stream=%d shuffle=%d %s->%s reason=%s",
                b.batchId, b.streamId, b.shuffleId, prior, terminalState, reason));
        } else {
            life(b, "CLEANUP", prior + "->" + terminalState + " " + reason);
        }
        return b;
    }

    private boolean claimBatchForCleanup(HandoffBatch b, HandoffBatchState terminalState) {
        while (true) {
            HandoffBatchState current = b.state.get();
            switch (current) {
                case ACCEPTED:
                    // AcceptInto owns the H2D copy and is the only path that may
                    // release the pinned source while that copy can be active.
                    return false;
                case COMPLETED:
                case ABORTED:
                case ABANDONED:
                    return false;
                default:
                    if (b.state.compareAndSet(current, terminalState)) {
                        return true;
                    }
            }
        }
    }

    private void removeBatchFromChannelIndex(HandoffBatch b) {
        if (b.channel == null) return;
        Set<Long> ids = channelBatches.get(b.channel);
        if (ids == null) return;
        ids.remove(b.batchId);
        if (ids.isEmpty()) {
            channelBatches.remove(b.channel, ids);
        }
    }

    private void removeStreamFromChannelIndex(HandoffStream stream) {
        if (stream.channel == null) return;
        Set<Long> ids = channelStreams.get(stream.channel);
        if (ids == null) return;
        ids.remove(stream.streamId);
        if (ids.isEmpty()) {
            channelStreams.remove(stream.channel, ids);
        }
    }

    private void finishBatchInStream(HandoffBatch b, boolean normal) {
        HandoffStream stream = streams.get(b.streamId);
        if (stream == null) {
            return;
        }
        stream.readyQueue.remove(b);
        stream.batchIds.remove(b.batchId);
        int remaining = releaseStreamWindow(stream);
        if (!normal) {
            closeStream(stream.streamId, normal);
        } else if (remaining == 0 && stream.exhausted.get()) {
            closeStream(stream.streamId, true);
        }
    }

    /** One fewer batch in flight. No semaphore: emission is bounded by BYTES
     *  (awaitReadyAheadBudget), never by a count. `closeStream` still keys off this counter. */
    private int releaseStreamWindow(HandoffStream stream) {
        return stream.inFlight.updateAndGet(v -> v <= 0 ? 0 : v - 1);
    }

    @Override
    public void close() {
        for (Long streamId : new ArrayList<>(streams.keySet())) {
            closeStream(streamId, false);
        }
        for (Iterator<Map.Entry<Long, HandoffBatch>> it = inflight.entrySet().iterator(); it.hasNext(); ) {
            Map.Entry<Long, HandoffBatch> e = it.next();
            it.remove();
            HandoffBatch b = e.getValue();
            b.releasePinnedQuiet();
        }
        channelStreams.clear();
        channelBatches.clear();
    }
}
