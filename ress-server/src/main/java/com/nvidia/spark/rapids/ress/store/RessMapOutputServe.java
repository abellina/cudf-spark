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

package com.nvidia.spark.rapids.ress.store;

import com.nvidia.spark.rapids.ress.RessConf;
import com.nvidia.spark.rapids.ress.RessPools;
import com.nvidia.spark.rapids.ress.metrics.RessStall;
import com.nvidia.spark.rapids.ress.metrics.RessNvtx;
import com.nvidia.spark.rapids.ress.RessFutures;
import com.nvidia.spark.rapids.ress.memory.MultiTierManagedBuffer;
import com.nvidia.spark.rapids.ress.memory.ServeFileChannels;
import ai.rapids.cudf.PageableMemoryPool;

import org.apache.spark.network.buffer.ManagedBuffer;

import java.util.function.Supplier;
import java.io.IOException;
import java.util.*;
import java.util.concurrent.*;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.logging.Logger;

/**
 * Serve-read side of {@link RessMapOutputStore}: resolves {@link MapOutput} and builds the
 * {@link ManagedBuffer}s returned to reducers. The store owns the state; this only reads it.
 */
public final class RessMapOutputServe {
    private static final Logger LOG =
        Logger.getLogger(RessMapOutputServe.class.getName());

    // ---- Serve pool-lock budget --------------------------------------------------------------
    // Serving a block does not copy it out of the compressed-mem tier: for as long as the reply
    // is in flight, it LOCKS (retains) the reply's slots in the pageable compressed pool, which
    // also blocks those slots from being evicted or freed after disk drain. This budget caps how
    // many MiB of that pageable compressed pool may be locked for serving at once -- i.e. only a
    // bounded fraction of the pool (default ~half) can be held for in-flight replies -- so
    // concurrent serves cannot lock the whole pool and starve the compressor, which needs pool
    // space to allocate new compressed outputs. It is a SEPARATE semaphore from the compressor's
    // PageableMemoryPool wait, so serve and compress cannot deadlock on each other: the compressor
    // waits on the pool; a serve reply waits on THIS budget; neither waits on the other. The
    // budget floors at the largest a single reply part can ever be (the ~1.94GiB wire-frame
    // limit, the ceiling on serveMaxChunkBytes), so one part always admits.
    private Semaphore servePoolLockGate;
    private int servePoolLockBudgetMib;
    private long servePoolLockTimeoutMs;
    private ExecutorService blockServeExecutor;
    private final long SERVE_POOL_LOCK_LOG_MS;

    /** How long a reducer's fetch waits for a block to finish ingest and compression. */
    private final long FETCH_WAIT_BLOCK_READY_TIMEOUT_MS;

    /** Slow-path fetches waiting at least this long (ms) log at INFO; 0 logs all. */
    private final long SLOW_PATH_LOG_MS;
    /** Passed to every served MultiTierManagedBuffer. See RessConf.sendLog. */
    private final boolean sendLog;
    /** Shared, fd-budgeted .cdata channels for every DiskChunk this serve builds. */
    private final ServeFileChannels fileChannels;

    private final RessMapOutputStore store;
    private final RessNvtx nvtx;

    public RessMapOutputServe(RessMapOutputStore store, RessConf conf, RessNvtx nvtx) {
        this.store = store;
        this.nvtx = nvtx;
        this.SERVE_POOL_LOCK_LOG_MS = conf.serveSplitGateLogMs();
        this.FETCH_WAIT_BLOCK_READY_TIMEOUT_MS = conf.fetchWaitBlockReadyTimeoutMs();
        this.SLOW_PATH_LOG_MS = conf.slowPathLogMs();
        this.sendLog = conf.sendLog();
        this.fileChannels = new ServeFileChannels(conf.serveMaxOpenFiles());
        long poolMib = PageableMemoryPool.getTotalPoolSizeBytes() >> 20;
        this.servePoolLockBudgetMib = computeServePoolLockBudgetMib(poolMib, conf);
        this.servePoolLockGate = new Semaphore(this.servePoolLockBudgetMib);
        this.servePoolLockTimeoutMs =
            conf.serveSplitGateTimeoutMs();
        this.blockServeExecutor = RessPools.newFixed(
            "blockServe", Math.max(2, conf.serveSplitThreads()), "ress-block-serve");
        
        LOG.info(String.format(
            "[RESS_POOL_LOCK] serve pool-lock budget: budgetMiB=%d timeoutMs=%d threads=%d poolMiB=%d",
            this.servePoolLockBudgetMib, this.servePoolLockTimeoutMs,
            Math.max(2, conf.serveSplitThreads()), poolMib));
    }

    /** Shut down the block-serve pool. */
    public void close() {
        blockServeExecutor.shutdownNow();
    }

    /**
     * Serve pool-lock budget in MiB: the total pageable-compressed-pool bytes that in-flight serve
     * replies may lock at once (see the {@link #servePoolLockGate} field). The default is half the
     * pool, clamped to [{@code FLOOR_MIB}, {@code CEILING_MIB}]; a {@code -Dress.serveSplitMaxPinnedMiB}
     * override is honored but still floored.
     *
     * <p>Floor: keeps the budget >= the largest a single serve part can ever be (a lone block up to
     * the ~2 GiB wire-frame limit), so a part's permits ({@code min(budget, partWire)}) always equal
     * the pool bytes it actually locks -- the gate can never under-count. On a pool smaller than the
     * floor the budget exceeds the whole pool, so the gate does not bound serving there; the pool's
     * own allocation limit does, which is fine for those test/edge sizes.
     *
     * <p>Ceiling: a tuning cap (not an invariant) so that on a large pool serving cannot lock a big
     * fraction of it, leaving room for the compressor to allocate new outputs and for the LRU cache.
     */
    private static int computeServePoolLockBudgetMib(long poolMib, RessConf conf) {
        final long FLOOR_MIB = 2560L;    // >= max single serve part (~2 GiB frame): keeps permits == locked
        final long CEILING_MIB = 4096L;  // policy cap: leave most of a large pool for compress + cache
        long defaultBudgetMib = Math.min(CEILING_MIB, Math.max(FLOOR_MIB, poolMib / 2));
        return (int) Math.max(FLOOR_MIB, conf.serveSplitMaxPinnedMiB((int) defaultBudgetMib));
    }
    /**
     * Synchronous, pure-metadata on-wire size for {@code [start, end)} of one map, used to plan
     * chunk boundaries: exact for compressed blocks, an upper bound for blocks still
     * uncompressed (see MapOutput.plannedBlockWireBytes). No I/O, no retains.
     *
     * <p>Throws if the map state does not exist. The state is created before the executor is
     * acked and reducers are scheduled only after that ack (see addAggregateRange), so a
     * missing state is a stale or torn-down map. Its size is unknown, and serving it anyway
     * cannot be planned under the 2 GiB frame limit, so the fetch fails here instead.
     */
    public long plannedRangeWireBytes(
            String appId, int shuffleId, long mapId, int start, int end) {
        MapOutput state = store.lookup(appId, shuffleId, mapId);
        if (state == null) {
            throw new IllegalStateException(
                "[RESS] no map output state for shuffle=" + shuffleId + " map=" + mapId
                    + " reduce=[" + start + "," + end + ")");
        }
        return state.rangeCompressedBytes(start, end);
    }

    /**
     * Plan a single map's {@code [start,end)} split into block-aligned parts (each
     * {@code <= maxChunkBytes}) and return one FUTURE per part. Each part is built LAZILY on a
     * serve-gate thread: it acquires admission permits (== its wire MiB), only THEN retains its
     * blocks' compressed slots, and completes its future with the ready buffer. This keeps at
     * most {@code servePoolLockBudgetMib} of the pageable pool locked at once, leaving the rest for
     * the compressor + disk drain. Returns {@code null} if the state is absent / range not yet
     * available (caller falls back to the single lazy async fetch).
     */
    public List<CompletableFuture<ManagedBuffer>> buildSplitRangeBuffersSyncOrNull(
            String appId, int shuffleId, long mapId, int start, int end, long maxChunkBytes) {
        return buildSplitFromRanges(appId, shuffleId,
            Arrays.asList(new Range(mapId, start, end)), maxChunkBytes);
    }

    /** Append one (map,[start,end)) range's METADATA block plan (no retains) and record its state.
     *  Returns false if the map state is absent or its range not yet available. */
    private boolean appendAggregatePlan(
            String appId, int shuffleId, long mapId, int start, int end,
            ArrayList<SplitBlockRef> blocks, LinkedHashSet<MapOutput> states) {
        MapOutput state = store.lookup(appId, shuffleId, mapId);
        if (state == null || !state.areRequestedRangeAvailable(start, end)) return false;
        states.add(state);
        state.appendBlockPlan(start, end, blocks);
        return true;
    }

    /** One reduce range of one map: {@code [start, end)} of {@code mapId}. */
    private static final class Range {
        final long mapId;
        final int start;
        final int end;
        Range(long mapId, int start, int end) {
            this.mapId = mapId;
            this.start = start;
            this.end = end;
        }
    }

    /** Resolve the ordered block plan for {@code ranges} (metadata only, no retains) and split it
     *  into parts. Returns null if any range's map state is absent or not yet available -- the
     *  caller then falls back to a single lazy fetch. Retains are taken only inside
     *  {@link #planAndBuildSplitParts}. */
    private List<CompletableFuture<ManagedBuffer>> buildSplitFromRanges(
            String appId, int shuffleId, List<Range> ranges, long maxChunkBytes) {
        ArrayList<SplitBlockRef> blocks = new ArrayList<>();
        LinkedHashSet<MapOutput> states = new LinkedHashSet<>();
        for (Range r : ranges) {
            if (!appendAggregatePlan(appId, shuffleId, r.mapId, r.start, r.end, blocks, states)) {
                return null;
            }
        }
        if (blocks.isEmpty()) return null;
        return planAndBuildSplitParts(blocks, new ArrayList<>(states), maxChunkBytes);
    }

    /**
     * Group the ordered block plan into consecutive block-aligned parts ({@code <= maxChunkBytes})
     * and return one FUTURE per part, each built LAZILY on a serve-gate thread. Refcount model:
     * the distinct map states are retained ONCE here (synchronously) and released ONCE after ALL
     * parts reach a terminal state (sent, abandoned, or failed) -- a single {@link AtomicInteger}
     * over the parts drives every state release. Each block lands in exactly one part. Memory model:
     * a part retains its blocks' compressed slots ONLY after acquiring serve-gate permits equal to
     * its wire MiB, so at most {@code servePoolLockBudgetMib} of the pageable pool is locked by the
     * split serve at once. Returns null (releasing any retains) if a state cannot be retained.
     */
    private List<CompletableFuture<ManagedBuffer>> planAndBuildSplitParts(
            List<SplitBlockRef> blocks, List<MapOutput> states,
            long maxChunkBytes) {
        ArrayList<MapOutput> retained = new ArrayList<>(states.size());
        for (MapOutput st : states) {
            if (!st.retain()) {
                for (MapOutput r : retained) {
                    try { r.release(); } catch (Throwable ignored) {}
                }
                return null;
            }
            retained.add(st);
        }
        List<List<SplitBlockRef>> parts = new ArrayList<>();
        List<SplitBlockRef> cur = new ArrayList<>();
        long curBytes = 0L;
        for (SplitBlockRef b : blocks) {
            if (b.wireBytes > (long) Integer.MAX_VALUE) {
                LOG.warning(String.format(
                    "[RESS_SPLIT] single block wire %d exceeds Integer.MAX_VALUE (p=%d batch=%d)",
                    b.wireBytes, b.p, b.batchIndex));
            }
            if (!cur.isEmpty() && curBytes + b.wireBytes > maxChunkBytes) {
                parts.add(cur); cur = new ArrayList<>(); curBytes = 0L;
            }
            cur.add(b); curBytes += b.wireBytes;
        }
        if (!cur.isEmpty()) parts.add(cur);

        final List<MapOutput> statesFinal = retained;
        final AtomicInteger remaining = new AtomicInteger(parts.size());
        final Runnable stateShareRelease = () -> {
            if (remaining.decrementAndGet() == 0) {
                for (MapOutput st : statesFinal) {
                    try { st.release(); } catch (Throwable ignored) {}
                }
            }
        };
        List<CompletableFuture<ManagedBuffer>> out = new ArrayList<>(parts.size());
        for (List<SplitBlockRef> part : parts) {
            out.add(submitSplitPart(part, stateShareRelease));
        }
        return out;
    }

    /** Submit ONE split part: returns a future completed on a serve-gate thread once the part's
     *  wire is built. The gate thread ACQUIRES admission permits (== part wire MiB), only THEN
     *  retains the part's blocks, and completes the future with a no-coalesce
     *  {@link MultiTierManagedBuffer}. The permits + this part's state-release share are freed
     *  exactly once when that buffer is released (after Netty sends it, OR on cleanup if never
     *  served). On gate timeout / build failure the future fails and the share is freed. */
    private CompletableFuture<ManagedBuffer> submitSplitPart(
            List<SplitBlockRef> part, Runnable stateShareRelease) {
        long wire = 0L;
        for (SplitBlockRef b : part) wire += b.wireBytes;
        final long partWire = wire;
        final int mib = (int) Math.min((long) servePoolLockBudgetMib,
            Math.max(1L, (partWire + (1L << 20) - 1) >> 20));
        final CompletableFuture<ManagedBuffer> cf = new CompletableFuture<>();
        final AtomicBoolean partDone = new AtomicBoolean(false);
        final Runnable partTerminal = () -> {
            if (partDone.compareAndSet(false, true)) stateShareRelease.run();
        };
        blockServeExecutor.submit(() -> {
            long t0 = System.nanoTime();
            boolean acquired;
            try {
                acquired = servePoolLockGate.tryAcquire(
                    mib, servePoolLockTimeoutMs, TimeUnit.MILLISECONDS);
            } catch (InterruptedException ie) {
                Thread.currentThread().interrupt();
                cf.completeExceptionally(
                    new IOException("[RESS_SPLIT] serve gate interrupted", ie));
                partTerminal.run();
                return;
            }
            long waitedMs = (System.nanoTime() - t0) / 1_000_000L;
            if (!acquired) {
                RessStall.report("serve-split", waitedMs,
                    servePoolLockBudgetMib - servePoolLockGate.availablePermits(),
                    servePoolLockBudgetMib, -1, "TIMEOUT mib=" + mib);
                cf.completeExceptionally(new IOException(String.format(
                    "[RESS_SPLIT] serve gate timeout mib=%d capMiB=%d waitedMs=%d",
                    mib, servePoolLockBudgetMib, waitedMs)));
                partTerminal.run();
                return;
            }
            if (waitedMs >= SERVE_POOL_LOCK_LOG_MS) {
                RessStall.report("serve-split", waitedMs,
                    servePoolLockBudgetMib - servePoolLockGate.availablePermits(),
                    servePoolLockBudgetMib, -1, "mib=" + mib);
            }
            final AtomicBoolean permitReleased = new AtomicBoolean(false);
            final Runnable releasePermit = () -> {
                if (permitReleased.compareAndSet(false, true)) servePoolLockGate.release(mib);
            };
            ArrayList<MultiTierManagedBuffer.BodyChunk> chunks =
                new ArrayList<>(part.size());
            boolean headers = MapOutput.HandoffAlgo.HEADERS;
            try {
                for (SplitBlockRef b : part) {
                    if (headers) {
                        b.state.appendHandoffBlock(b.p, b.batchIndex, chunks, fileChannels);
                    } else {
                        b.state.appendOneBlock(b.p, b.batchIndex, chunks, fileChannels);
                    }
                }
            } catch (Throwable t) {
                // Release retains already taken by wrapping and releasing the chunks.
                try {
                    MultiTierManagedBuffer.ofBodyChunks(chunks, null, sendLog).release();
                } catch (Throwable ignored) {}
                releasePermit.run();
                cf.completeExceptionally(t);
                partTerminal.run();
                return;
            }
            // onRelease fires after Netty sends (region deallocate) OR on cleanup release():
            // free the gate permits + this part's state-release share, each exactly once.
            final Runnable onRelease = () -> { releasePermit.run(); partTerminal.run(); };
            ManagedBuffer buf = MultiTierManagedBuffer.ofBodyChunks(chunks, onRelease, sendLog);
            if (!cf.complete(buf)) {
                // cf already settled (e.g. chunk-future timeout) -> release the buffer we built.
                try { buf.release(); } catch (Throwable ignored) {}
            }
        });
        return cf;
    }

    /** One planned wire block: which map state, which (partition, batch), and its metadata wire
     *  size (17-byte header + compressed/raw payload). Carries NO retain -- retains happen only
     *  when the owning part is actually built under the serve gate. */
    static final class SplitBlockRef {
        final MapOutput state;
        final int p;
        final int batchIndex;
        final long wireBytes;
        SplitBlockRef(MapOutput state, int p, int batchIndex, long wireBytes) {
            this.state = state;
            this.p = p;
            this.batchIndex = batchIndex;
            this.wireBytes = wireBytes;
        }
    }


    /** Future that completes immediately if the range is ready, else when its range waiter
     *  fires (bounded by the block-ready timeout). */
    public CompletableFuture<ManagedBuffer> getBatchBlockDataAsync(
            String appId, int shuffleId, long mapId,
            int startReduceId, int endReduceId,
            Executor completionExec) {
        // Only the outer range and the slow wait carry the coordinate tag; inner ranges use
        // constant names to avoid per-block allocation.
        Supplier<String> tag =
            () -> "s=" + shuffleId + ",m=" + mapId + ",r=" + startReduceId + "-" + endReduceId;
        nvtx.push("RESS:lookup", tag);
        try {
            MapOutput state = store.lookup(appId, shuffleId, mapId);
            if (state == null) {
                CompletableFuture<ManagedBuffer> failed = new CompletableFuture<>();
                failed.completeExceptionally(new IllegalStateException(
                    "[RESS] no map output state for shuffle=" + shuffleId + " map=" + mapId));
                return failed;
            }
            if (state.areRequestedRangeAvailable(startReduceId, endReduceId)) {
                nvtx.push("RESS:lookup:fastpath");
                try {
                    ManagedBuffer fast = state.serveRange(startReduceId, endReduceId, sendLog, fileChannels);
                    if (fast != null) return CompletableFuture.completedFuture(fast);
                } finally {
                    nvtx.pop();
                }
            }
            // Slow path: not ready yet (or the fast path missed a publication).
            final long slowStartNs = System.nanoTime();
            final AutoCloseable waitRangeId = nvtx.startRange("RESS:lookup:slowwait", tag);
            return RessFutures.orTimeout(
                    state.registerRangeWaiter(startReduceId, endReduceId),
                    FETCH_WAIT_BLOCK_READY_TIMEOUT_MS, TimeUnit.MILLISECONDS)
                .whenComplete((v, t) -> nvtx.endRange(waitRangeId))
                .thenApplyAsync(v -> {
                    long waitMs = (System.nanoTime() - slowStartNs) / 1_000_000L;
                    if (waitMs >= SLOW_PATH_LOG_MS) {
                        LOG.info(String.format(
                            "[RESS] slow-path waitMs=%d shuffle=%d map=%d reduce=[%d,%d) %s",
                            waitMs, shuffleId, mapId, startReduceId, endReduceId,
                            state.readinessDiag(startReduceId, endReduceId)));
                    }
                    nvtx.push("RESS:lookup:slowserve");
                    try {
                        ManagedBuffer buf = state.serveRange(startReduceId, endReduceId, sendLog, fileChannels);
                        if (buf == null) {
                            throw new CompletionException(new IllegalStateException(
                                "[RESS] serveRange returned null after waiter completed: "
                                    + RessMapOutputStore.key(appId, shuffleId, mapId)));
                        }
                        return buf;
                    } finally {
                        nvtx.pop();
                    }
                }, completionExec);
        } finally {
            nvtx.pop();
        }
    }

    /** {@link #getBatchBlockDataAsync} for the single partition [reduceId, reduceId+1). */
    public CompletableFuture<ManagedBuffer> getBlockDataAsync(
            String appId, int shuffleId, long mapId, int reduceId,
            Executor completionExec) {
        return getBatchBlockDataAsync(
            appId, shuffleId, mapId, reduceId, reduceId + 1, completionExec);
    }

    private static final class AggregateRange {
        final CompletableFuture<Object> stateFuture;
        final int startReduceId;
        final int endReduceId;

        AggregateRange(Object state, int startReduceId, int endReduceId) {
            this(CompletableFuture.completedFuture(state), startReduceId, endReduceId);
        }

        AggregateRange(
                CompletableFuture<Object> stateFuture, int startReduceId, int endReduceId) {
            this.stateFuture = stateFuture;
            this.startReduceId = startReduceId;
            this.endReduceId = endReduceId;
        }
    }

    /** Diagnostic string for why a serve range is (not) ready; "no-map-state" if unknown.
     *  Safe to call from log paths. */
    public String readinessDiag(String appId, int shuffleId, long mapId,
                                int startReduceId, int endReduceId) {
        MapOutput state = store.lookup(appId, shuffleId, mapId);
        if (state == null) return "diag[no-map-state]";
        try {
            return state.readinessDiag(startReduceId, endReduceId);
        } catch (RuntimeException ex) {
            return "diag[error:" + ex + "]";
        }
    }

    /** Raw byte count of a range with no I/O, or -1 if the map is unknown or not ready. The
     *  handoff reader sizes its device buffer from this. */
    public long peekRangeRawBytes(
            String appId, int shuffleId, long mapId, int startReduceId, int endReduceId) {
        MapOutput state = store.lookup(appId, shuffleId, mapId);
        return state == null ? -1L : state.peekRangeRawBytes(startReduceId, endReduceId);
    }

    public CompletableFuture<ManagedBuffer> getAggregateBlockDataAsync(
            String appId, int shuffleId, long[] mapIds, int[][] reduceIds,
            boolean batchFetchEnabled, Executor completionExec) {
        ArrayList<AggregateRange> ranges = new ArrayList<>();
        ArrayList<CompletableFuture<Void>> waiters = new ArrayList<>();

        for (int m = 0; m < mapIds.length; m++) {
            if (batchFetchEnabled) {
                CompletableFuture<Void> waiter = addAggregateRange(
                    appId, shuffleId, mapIds[m], reduceIds[m][0], reduceIds[m][1], ranges);
                if (waiter == null) {
                    return failedFuture(new IllegalStateException(
                        "[RESS] no map output state for shuffle=" + shuffleId
                            + " map=" + mapIds[m]));
                }
                waiters.add(RessFutures.orTimeout(waiter,
                    FETCH_WAIT_BLOCK_READY_TIMEOUT_MS, TimeUnit.MILLISECONDS));
            } else {
                for (int reduceId : reduceIds[m]) {
                    CompletableFuture<Void> waiter = addAggregateRange(
                        appId, shuffleId, mapIds[m], reduceId, reduceId + 1, ranges);
                    if (waiter == null) {
                        return failedFuture(new IllegalStateException(
                            "[RESS] no map output state for shuffle=" + shuffleId
                                + " map=" + mapIds[m]));
                    }
                    waiters.add(RessFutures.orTimeout(waiter,
                        FETCH_WAIT_BLOCK_READY_TIMEOUT_MS, TimeUnit.MILLISECONDS));
                }
            }
        }

        CompletableFuture<Void> ready = RessFutures.orTimeout(
            CompletableFuture.allOf(waiters.toArray(new CompletableFuture[0])),
            FETCH_WAIT_BLOCK_READY_TIMEOUT_MS, TimeUnit.MILLISECONDS);
        return ready.thenApplyAsync(v -> buildAggregateBuffer(ranges), completionExec);
    }



    private CompletableFuture<Void> addAggregateRange(
            String appId, int shuffleId, long mapId, int startReduceId, int endReduceId,
            List<AggregateRange> ranges) {
        MapOutput state = store.lookup(appId, shuffleId, mapId);
        if (state == null) {
            // The map state exists before the executor is acked (markFinalBatchBypass ->
            // getOrCreateMapOutput precedes the IpcCopyAck), and the driver schedules
            // reducers only after that ack, so a committed map is always present here. A null
            // means a stale/torn-down map: a hard error, not something to wait on.
            return failedFuture(new IllegalStateException(
                "[RESS] no map output state for shuffle=" + shuffleId + " map=" + mapId));
        }
        ranges.add(new AggregateRange(state, startReduceId, endReduceId));
        if (state.areRequestedRangeAvailable(startReduceId, endReduceId)) {
            return CompletableFuture.completedFuture(null);
        }
        return state.registerRangeWaiter(startReduceId, endReduceId);
    }

    private ManagedBuffer buildAggregateBuffer(List<AggregateRange> ranges) {
        ArrayList<MultiTierManagedBuffer.BodyChunk> chunks =
            new ArrayList<>(ranges.size());
        ArrayList<Runnable> releases = new ArrayList<>(ranges.size());
        boolean success = false;
        try {
            for (AggregateRange r : ranges) {
                Runnable release;
                Object state = r.stateFuture.join();
                release = ((MapOutput) state).appendRangeChunks(
                    r.startReduceId, r.endReduceId, chunks, fileChannels);
                if (release == null) {
                    throw new IllegalStateException(
                        "[RESS] aggregate serveRange returned null for range=["
                            + r.startReduceId + "," + r.endReduceId + ")");
                }
                releases.add(release);
            }
            Runnable onRelease = () -> {
                for (Runnable release : releases) {
                    try { release.run(); } catch (Throwable ignored) {}
                }
            };
            ManagedBuffer buf = MultiTierManagedBuffer.ofBodyChunks(
                chunks, onRelease, sendLog);
            success = true;
            return buf;
        } catch (Throwable t) {
            throw new CompletionException(t);
        } finally {
            if (!success) {
                for (Runnable release : releases) {
                    try { release.run(); } catch (Throwable ignored) {}
                }
            }
        }
    }

    private static <T> CompletableFuture<T> failedFuture(Throwable t) {
        CompletableFuture<T> cf = new CompletableFuture<>();
        cf.completeExceptionally(t);
        return cf;
    }
}
