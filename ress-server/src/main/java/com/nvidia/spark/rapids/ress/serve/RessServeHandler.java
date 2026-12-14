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
import com.nvidia.spark.rapids.ress.RessBlockHandler;
import com.nvidia.spark.rapids.ress.RessConf;
import com.nvidia.spark.rapids.ress.RessFutures;
import com.nvidia.spark.rapids.ress.store.RessMapOutputServe;
import com.nvidia.spark.rapids.ress.store.RessMapOutputStore;

import com.nvidia.spark.rapids.ress.metrics.RessGauges;
import com.nvidia.spark.rapids.ress.metrics.RessLife;
import com.nvidia.spark.rapids.ress.metrics.RessNvtx;

import io.netty.channel.Channel;
import org.apache.spark.network.buffer.ManagedBuffer;
import org.apache.spark.network.client.RpcResponseCallback;
import org.apache.spark.network.client.TransportClient;
import org.apache.spark.network.shuffle.protocol.BlocksRemoved;
import org.apache.spark.network.shuffle.protocol.FetchShuffleBlocks;
import org.apache.spark.network.shuffle.protocol.FinalizeShuffleMerge;
import org.apache.spark.network.shuffle.protocol.GetLocalDirsForExecutors;
import org.apache.spark.network.shuffle.protocol.LocalDirsForExecutors;
import org.apache.spark.network.shuffle.protocol.MergeStatuses;
import org.apache.spark.network.shuffle.protocol.RemoveBlocks;
import org.apache.spark.network.shuffle.protocol.StreamHandle;
import org.roaringbitmap.RoaringBitmap;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.Iterator;
import java.util.List;
import java.util.Set;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.ScheduledFuture;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.TimeoutException;
import java.util.logging.Level;
import java.util.logging.Logger;
import java.util.HashSet;
import java.util.NoSuchElementException;

/**
 * RESS serve plane: ESS RPC handlers for reducers (FetchShuffleBlocks, RemoveBlocks,
 * GetLocalDirsForExecutors, FinalizeShuffleMerge). Shared transport state lives in {@link #owner}.
 */
public class RessServeHandler {
    private final RessBlockHandler owner;
    private final RessMapOutputServe serve;
    private final RessMapOutputStore store;
    private final RessNvtx nvtx;
    private static final Logger LOG =
        Logger.getLogger(RessServeHandler.class.getName());

    private final ExecutorService serveExecutor;

    // K-maps-per-served-chunk. The reduce fetch is round-trip-latency bound (serve+GPU idle,
    // netty parked in epollWait): the streaming peer fetch issues one fetchChunk per map
    // (~2.9KB each). Grouping K consecutive maps into one zero-copy aggregate chunk
    // (MultiTierManagedBuffer composite of the group's body chunks -- gathered by the kernel, no
    // H2H copy) cuts fetchChunk round-trips ~K-fold. Default 1 = one chunk per map.
    private final int serveMapsPerChunk;
    /** Byte target for byte-driven serve-chunk coalescing (0 = off). See
     *  RessConf.serveTargetChunkBytes. */
    private final long serveTargetChunkBytes;
    // FRAME-SPLIT threshold. Spark TransportFrameDecoder.MAX_FRAME_SIZE = Integer.MAX_VALUE
    // (2GiB) is a HARD, non-configurable cap: one ChunkFetchSuccess frame cannot exceed it.
    // Extreme map-level skew can make a single map's compressed output for one reduce
    // partition ~1.85-2.4GiB, which as a single served chunk overflows the frame and fails
    // the job. When a per-map BATCH chunk's estimated on-wire size exceeds this threshold,
    // the serve splits it into multiple block-aligned chunks (each <= this), and numChunks
    // reflects the split. See RessConf.serveMaxChunkBytes.
    private final long serveMaxChunkBytes;
    /** Grouping maps into one chunk and splitting a block across chunks are only valid for the
     *  handoff reader, which reads StreamHandle.numChunks; Spark's fetcher maps chunk i to
     *  blockIds[i]. */
    private final boolean handoffReader;
    /** FetchShuffleBlocks entries at or above this many ms log at INFO; 0 logs all. */
    private final long fetchLogThresholdMs;
    /** Timeout (ms) on a served chunk future; &lt;= 0 disables it. */
    private final long chunkFutureTimeoutMs;

    public RessServeHandler(RessBlockHandler owner, RessMapOutputServe serve,
                            RessMapOutputStore store, ExecutorService serveExecutor,
                            RessConf conf, RessNvtx nvtx) {
        this.owner = owner;
        this.nvtx = nvtx;
        this.serve = serve;
        this.store = store;
        this.serveExecutor = serveExecutor;
        this.serveMapsPerChunk = Math.max(1, conf.serveMapsPerChunk());
        this.serveTargetChunkBytes = conf.serveTargetChunkBytes();
        this.serveMaxChunkBytes = conf.serveMaxChunkBytes();
        this.handoffReader = !conf.readerDefaultApi();
        this.fetchLogThresholdMs = conf.fetchLogMs();
        this.chunkFutureTimeoutMs = conf.chunkFetchFutureTimeoutMs();
    }

    // ---- Serve-plane lifecycle (driven by RessBlockHandler) ----
    public void close() {
        serveExecutor.shutdownNow();
    }

    /**
     * RemoveBlocks: Spark sends this when a shuffle is unregistered or executor blocks are freed.
     * Only shuffle-wide removal is acted on: a block id with mapId == -1 (sent by
     * {@code RessClient.removeShuffle}) removes that shuffle's state. Per-map removals are
     * acknowledged and ignored.
     */
    public void handleRemoveBlocks(RemoveBlocks req, RpcResponseCallback callback) {
        callback.onSuccess(new BlocksRemoved(req.blockIds.length).toByteBuffer());
        // Detect shuffle-wide removal sentinels (mapId == -1) and delete the corresponding
        // shuffle state from disk+memory. Individual block removals (mapId >= 0) are ignored.
        Set<Integer> shuffleIdsToRemove = new HashSet<>();
        for (String blockId : req.blockIds) {
            // format: shuffle_<shuffleId>_<mapId>_<reduceId>
            String[] parts = blockId.split("_", 4);
            if (parts.length >= 3 && "-1".equals(parts[2])) {
                try {
                    shuffleIdsToRemove.add(Integer.parseInt(parts[1]));
                } catch (NumberFormatException ignored) {
                    LOG.warning("[RESS] handleRemoveBlocks: could not parse shuffleId from blockId=" + blockId);
                }
            }
        }
        for (int shuffleId : shuffleIdsToRemove) {
            int removed = store.removeShuffle(req.appId, shuffleId);
            LOG.info(String.format(
                "[RESS] RemoveBlocks app=%s exec=%s shuffle=%d: removed %d map outputs",
                req.appId, req.execId, shuffleId, removed));
        }
        if (shuffleIdsToRemove.isEmpty() && LOG.isLoggable(Level.FINE)) {
            LOG.fine(String.format(
                "[RESS] RemoveBlocks app=%s exec=%s blocks=%d — no shuffle-wide sentinels, ignored",
                req.appId, req.execId, req.blockIds.length));
        }
    }

    /**
     * Returns no dirs, so Spark never reads co-located shuffle files directly: RESS files use a
     * different layout and drain asynchronously. All fetches go through FetchShuffleBlocks.
     */
    public void handleGetLocalDirs(GetLocalDirsForExecutors req, RpcResponseCallback callback) {
        LOG.fine(String.format("[RESS] GetLocalDirsForExecutors app=%s execs=%d — returning empty (network-only fetch)",
            req.appId, req.execIds.length));
        callback.onSuccess(new LocalDirsForExecutors(Collections.emptyMap()).toByteBuffer());
    }

    /** Push-based shuffle is not supported; returns empty MergeStatuses. */
    public void handleFinalizeShuffleMerge(FinalizeShuffleMerge req, RpcResponseCallback callback) {
        LOG.info(String.format(
            "[RESS] FinalizeShuffleMerge app=%s shuffle=%d mergeId=%d (no-op, push-based shuffle "
                + "not supported)",
            req.appId, req.shuffleId, req.shuffleMergeId));
        callback.onSuccess(new MergeStatuses(
            req.shuffleId, req.shuffleMergeId,
            new RoaringBitmap[0], new int[0], new long[0]).toByteBuffer());
    }

    /**
     * Planned wire bytes of map {@code m}'s requested ranges, for packing maps into one chunk.
     * Throws if the map's state does not exist (see plannedRangeWireBytes). An upper bound while
     * any block is still
     * uncompressed (MapOutput.plannedBlockWireBytes), so a group sized from it stays under the
     * frame limit whichever tier each block is served from. Without batch fetch a map lists
     * several reduce ids and the group serves all of them, so all of them are counted.
     */
    private long groupMapEstimate(FetchShuffleBlocks req, int m) {
        int[] rr = req.reduceIds[m];
        if (rr == null || rr.length == 0) return 0L;
        long mapId = req.mapIds[m];
        if (req.batchFetchEnabled) {
            int rs = rr[0];
            int re = rr.length > 1 ? rr[1] : rs + 1;
            return serve.plannedRangeWireBytes(req.appId, req.shuffleId, mapId, rs, re);
        }
        long total = 0L;
        for (int r : rr) {
            total += serve.plannedRangeWireBytes(req.appId, req.shuffleId, mapId, r, r + 1);
        }
        return total;
    }

    public void handleFetchShuffleBlocks(
            FetchShuffleBlocks req, TransportClient client, RpcResponseCallback callback) {
        long arrivedNs = System.nanoTime();
        if (RessLife.enabled()) {
            RessLife.event("sh" + req.shuffleId + "/serve", "SERVE",
                "maps=" + req.mapIds.length);
        }
        // Off the IO thread: start one lookup future per chunk, register a lazy stream over
        // them and reply with the StreamHandle at once; chunk fetches wait per chunk.
        serveExecutor.submit(() -> {
            long submitDelayMs = (System.nanoTime() - arrivedNs) / 1_000_000L;
            nvtx.push("RESS:FetchShuffleBlocks");
            // Until the stream is registered, a failure must release these futures' buffers.
            List<CompletableFuture<ManagedBuffer>> cfsL = new ArrayList<>();
            boolean handedOff = false;
            try {
                long buildStartNs = System.nanoTime();
                int totalLookups = 0;
                if (req.batchFetchEnabled) {
                    totalLookups = req.mapIds.length;
                } else {
                    for (int m = 0; m < req.mapIds.length; m++) {
                        totalLookups += req.reduceIds[m].length;
                    }
                }
                if (LOG.isLoggable(Level.FINE)) {
                    LOG.fine(String.format(
                        "[RESS_PROTO] serve request app=%s exec=%s client=%s shuffle=%d "
                            + "maps=%s reduces=%s batch=%b "
                            + "logicalBlocks=%d",
                        req.appId, req.execId, client.getChannel().remoteAddress(),
                        req.shuffleId, Arrays.toString(req.mapIds),
                        RessBlockHandler.formatReduceIds(req.reduceIds), req.batchFetchEnabled,
                        totalLookups));
                }
                // Group consecutive maps into ceil(N/K) zero-copy aggregate chunks when
                // serveMapsPerChunk>1 (batch-fetch, non-aggregate). Plan arrays are sized to the
                // grouped chunk count from the start so byte-accounting stays per-chunk-consistent.
                final int mapsPerChunk = serveMapsPerChunk;
                final long targetChunkBytes = serveTargetChunkBytes;
                // Coalesce consecutive maps into ONE zero-copy aggregate chunk, driven by BYTES
                // (targetChunkBytes) rather than a fixed map count: pack maps until the group's
                // estimated compressed size reaches the target, so the wire carries chunky
                // messages instead of millions of ~KB chunks. serveMapsPerChunk (if >1) is a hard
                // map-count cap on a group. The served numChunks is returned in the StreamHandle
                // and every client adapts to it (PeerFetcher reads streamHandle.numChunks).
                final boolean groupServe = handoffReader
                    && (mapsPerChunk > 1 || targetChunkBytes > 0)
                    && req.mapIds.length > 0;
                // Hard cap on maps per group -- bounds per-chunk arrays / writev iovecs even when
                // byte-driven packing would otherwise pull in very many tiny maps.
                final int maxMapsPerGroup = mapsPerChunk > 1 ? mapsPerChunk : 1024;
                final int planChunks = groupServe
                        ? Math.max(1, Math.min(req.mapIds.length,
                            mapsPerChunk > 1 ? (req.mapIds.length + mapsPerChunk - 1) / mapsPerChunk : 64))
                        : totalLookups;
                // GROWABLE chunk plan. Splitting an oversized per-map BATCH chunk (a single
                // map's compressed output for one reduce range can exceed Spark's
                // non-configurable 2GiB frame limit) ADDS entries, so cfs and every per-chunk
                // parallel metadata array are built as ArrayLists here and converted to arrays
                // once the final (post-split) chunk count is known. Non-split entries keep the
                // exact same byte-accounting semantics as before.
                List<Long> chunkMapIdsL = new ArrayList<>(planChunks);
                List<Integer> chunkStartsL = new ArrayList<>(planChunks);
                List<Integer> chunkEndsL = new ArrayList<>(planChunks);
                if (groupServe && LOG.isLoggable(Level.FINE)) {
                    LOG.fine(String.format(
                        "[RESS_KCHUNK] groupServe=%b K=%d targetChunkBytes=%d maxMapsPerGroup=%d batch=%b maps=%d planChunks=%d totalLookups=%d",
                        groupServe, mapsPerChunk, targetChunkBytes, maxMapsPerGroup,
                        req.batchFetchEnabled, req.mapIds.length, planChunks, totalLookups));
                }
                if (groupServe) {
                    // One zero-copy aggregate chunk per group. lookupAggregateBlockDataAsync
                    // returns a MultiTierManagedBuffer over the group's body chunks (no copy);
                    // convertToNetty gathers them via writev/sendfile on serve. Groups are cut by
                    // BYTES: pack consecutive maps until the group's estimated compressed size
                    // reaches targetChunkBytes (or maxMapsPerGroup maps). A single map whose own
                    // size already meets the target becomes its own chunk (>=1 map/group always).
                    int base = 0;
                    while (base < req.mapIds.length) {
                        int end = base;
                        long groupBytes = 0L;
                        long firstEst = 0L;
                        while (end < req.mapIds.length && (end - base) < maxMapsPerGroup) {
                            long est = groupMapEstimate(req, end);
                            // A group is served as ONE chunk, i.e. one frame, and Spark's frame
                            // decoder on the reader rejects a frame >= 2 GiB and fails every
                            // fetch on that connection. So never add a map that would take the
                            // group past serveMaxChunkBytes.
                            if (end > base && groupBytes + est > serveMaxChunkBytes) {
                                break;
                            }
                            if (end == base) firstEst = est;
                            groupBytes += est;
                            end++;
                            if (targetChunkBytes > 0 && groupBytes >= targetChunkBytes) break;
                        }
                        int gm = end - base;
                        // A single map can itself exceed serveMaxChunkBytes. Serve it through the
                        // block-aligned split path, as the per-map (non-group) branch below does,
                        // instead of as one oversized aggregate chunk.
                        if (gm == 1 && req.batchFetchEnabled && firstEst > serveMaxChunkBytes) {
                            long mapId = req.mapIds[base];
                            int rs = req.reduceIds[base][0];
                            int re = req.reduceIds[base][1];
                            List<CompletableFuture<ManagedBuffer>> parts =
                                serve.buildSplitRangeBuffersSyncOrNull(
                                    req.appId, req.shuffleId, mapId, rs, re, serveMaxChunkBytes);
                            if (parts != null) {
                                // parts holds ONE collective refcount on the map state; every
                                // part must be served + released -> add a cf per part.
                                LOG.info(String.format(
                                    "[RESS_SPLIT] group serve split app=%s shuffle=%d map=%d reduce=[%d,%d) estBytes=%d parts=%d maxChunk=%d",
                                    req.appId, req.shuffleId, mapId, rs, re, firstEst,
                                    parts.size(), serveMaxChunkBytes));
                                for (CompletableFuture<ManagedBuffer> part : parts) {
                                    chunkMapIdsL.add(mapId);
                                    chunkStartsL.add(rs);
                                    chunkEndsL.add(re);
                                    cfsL.add(part);
                                }
                                base = end;
                                continue;
                            }
                        }
                        // Without batch fetch the map lists reduce ids, each served as its own
                        // range. A Spark read of one partition is never a batch fetch, so a skewed
                        // partition reaches here as one map with one reduce id. Serve each reduce
                        // id as its own chunk, splitting one that exceeds serveMaxChunkBytes.
                        if (gm == 1 && !req.batchFetchEnabled && firstEst > serveMaxChunkBytes) {
                            long mapId = req.mapIds[base];
                            for (int r : req.reduceIds[base]) {
                                long est = serve.plannedRangeWireBytes(
                                    req.appId, req.shuffleId, mapId, r, r + 1);
                                List<CompletableFuture<ManagedBuffer>> parts = est > serveMaxChunkBytes
                                    ? serve.buildSplitRangeBuffersSyncOrNull(
                                        req.appId, req.shuffleId, mapId, r, r + 1, serveMaxChunkBytes)
                                    : null;
                                if (parts != null) {
                                    LOG.info(String.format(
                                        "[RESS_SPLIT] group serve split app=%s shuffle=%d map=%d reduce=[%d,%d) estBytes=%d parts=%d maxChunk=%d",
                                        req.appId, req.shuffleId, mapId, r, r + 1, est,
                                        parts.size(), serveMaxChunkBytes));
                                    for (CompletableFuture<ManagedBuffer> part : parts) {
                                        chunkMapIdsL.add(mapId);
                                        chunkStartsL.add(r);
                                        chunkEndsL.add(r + 1);
                                        cfsL.add(part);
                                    }
                                } else {
                                    cfsL.add(serve.getAggregateBlockDataAsync(
                                        req.appId, req.shuffleId, new long[] {mapId},
                                        new int[][] {{r}}, false, serveExecutor));
                                    chunkMapIdsL.add(mapId);
                                    chunkStartsL.add(r);
                                    chunkEndsL.add(r + 1);
                                }
                            }
                            base = end;
                            continue;
                        }
                        long[] gMapIds = new long[gm];
                        int[][] gReduceIds = new int[gm][];
                        for (int j = 0; j < gm; j++) {
                            gMapIds[j] = req.mapIds[base + j];
                            gReduceIds[j] = req.reduceIds[base + j];
                        }
                        int[] baseR = req.reduceIds[base];
                        int gStart = baseR.length > 0 ? baseR[0] : -1;
                        int gEnd = gStart < 0 ? -1
                            : (req.batchFetchEnabled
                                ? (baseR.length > 1 ? baseR[1] : gStart + 1)
                                : gStart + 1);
                        CompletableFuture<ManagedBuffer> cf;
                        cf = serve.getAggregateBlockDataAsync(
                            req.appId, req.shuffleId, gMapIds, gReduceIds,
                            req.batchFetchEnabled, serveExecutor);
                        chunkMapIdsL.add(gMapIds[0]);
                        chunkStartsL.add(gStart);
                        chunkEndsL.add(gEnd);
                        cfsL.add(cf);
                        base = end;
                    }
                } else {
                    for (int m = 0; m < req.mapIds.length; m++) {
                        if (req.batchFetchEnabled) {
                            int startReduceId = req.reduceIds[m][0];
                            int endReduceId   = req.reduceIds[m][1];
                            long mapId = req.mapIds[m];
                            boolean split = false;
                            long est = serve.plannedRangeWireBytes(
                                req.appId, req.shuffleId, mapId,
                                startReduceId, endReduceId);
                            if (handoffReader && est > serveMaxChunkBytes) {
                                List<CompletableFuture<ManagedBuffer>> parts =
                                    serve.buildSplitRangeBuffersSyncOrNull(
                                        req.appId, req.shuffleId, mapId,
                                        startReduceId, endReduceId, serveMaxChunkBytes);
                                if (parts != null) {
                                    // parts holds ONE collective refcount on the map state;
                                    // EVERY part must be served + released -> add a cf per part.
                                    if (parts.size() > 1) {
                                        LOG.info(String.format(
                                            "[RESS_SPLIT] serve split app=%s shuffle=%d map=%d reduce=[%d,%d) estBytes=%d parts=%d maxChunk=%d",
                                            req.appId, req.shuffleId, mapId,
                                            startReduceId, endReduceId, est,
                                            parts.size(), serveMaxChunkBytes));
                                    }
                                    for (CompletableFuture<ManagedBuffer> part : parts) {
                                        chunkMapIdsL.add(mapId);
                                        chunkStartsL.add(startReduceId);
                                        chunkEndsL.add(endReduceId);
                                        cfsL.add(part);
                                    }
                                    split = true;
                                }
                            }
                            if (!split) {
                                CompletableFuture<ManagedBuffer> cf;
                                cf = serve.getBatchBlockDataAsync(
                                    req.appId, req.shuffleId, mapId,
                                    startReduceId, endReduceId, serveExecutor);
                                chunkMapIdsL.add(mapId);
                                chunkStartsL.add(startReduceId);
                                chunkEndsL.add(endReduceId);
                                cfsL.add(cf);
                            }
                        } else {
                            for (int reduceId : req.reduceIds[m]) {
                                long mapId = req.mapIds[m];
                                // FRAME-SPLIT (non-batch per-map): even a SINGLE reduce partition
                                // from one map can exceed Spark's 2GiB frame limit (its data spans
                                // many batch blocks). Split into block-aligned <= serveMaxChunkBytes
                                // chunks for the LOCAL serve; numChunks grows and the client adapts.
                                boolean nbSplit = false;
                                long est = serve.plannedRangeWireBytes(
                                    req.appId, req.shuffleId, mapId, reduceId, reduceId + 1);
                                if (handoffReader && est > serveMaxChunkBytes) {
                                    List<CompletableFuture<ManagedBuffer>> parts =
                                        serve.buildSplitRangeBuffersSyncOrNull(
                                            req.appId, req.shuffleId, mapId,
                                            reduceId, reduceId + 1, serveMaxChunkBytes);
                                    if (parts != null) {
                                        if (parts.size() > 1) {
                                            LOG.info(String.format(
                                                "[RESS_SPLIT] serve split app=%s shuffle=%d map=%d reduce=[%d,%d) estBytes=%d parts=%d maxChunk=%d",
                                                req.appId, req.shuffleId, mapId,
                                                reduceId, reduceId + 1, est,
                                                parts.size(), serveMaxChunkBytes));
                                        }
                                        for (CompletableFuture<ManagedBuffer> part : parts) {
                                            chunkMapIdsL.add(mapId);
                                            chunkStartsL.add(reduceId);
                                            chunkEndsL.add(reduceId + 1);
                                            cfsL.add(part);
                                        }
                                        nbSplit = true;
                                    }
                                }
                                if (!nbSplit) {
                                CompletableFuture<ManagedBuffer> cf;
                                cf = serve.getBlockDataAsync(
                                    req.appId, req.shuffleId, mapId, reduceId, serveExecutor);
                                chunkMapIdsL.add(mapId);
                                chunkStartsL.add(reduceId);
                                chunkEndsL.add(reduceId + 1);
                                cfsL.add(cf);
                                }
                            }
                        }
                    }
                }
                // Convert the growable plan to arrays (numChunks = post-split chunk count).
                final int numChunks = cfsL.size();
                @SuppressWarnings("unchecked")
                CompletableFuture<ManagedBuffer>[] cfs =
                    cfsL.toArray(new CompletableFuture[0]);
                long[] chunkMapIds = new long[numChunks];
                int[]  chunkStarts = new int[numChunks];
                int[]  chunkEnds   = new int[numChunks];
                for (int i = 0; i < numChunks; i++) {
                    chunkMapIds[i] = chunkMapIdsL.get(i);
                    chunkStarts[i] = chunkStartsL.get(i);
                    chunkEnds[i]   = chunkEndsL.get(i);
                }
                final int blocks = cfs.length;
                final int logicalBlocks = totalLookups;
                final long capturedSubmitDelayMs = submitDelayMs;
                final long capturedBuildStartNs = buildStartNs;
                final long[] mapIds = chunkMapIds;
                final int[] starts = chunkStarts;
                final int[] ends = chunkEnds;
                final int shuffleId = req.shuffleId;
                final String appId = req.appId;
                for (int c = 0; c < cfs.length; c++) {
                    cfs[c] = withChunkFutureTimeout(
                        cfs[c], appId, shuffleId, mapIds[c], starts[c], ends[c], c, cfs.length);
                    cfs[c] = countFetchBytes(cfs[c]);
                }
                final CompletableFuture<ManagedBuffer>[] capturedCfs = cfs;
                Channel fetchChan = client.getChannel();
                Iterator<ManagedBuffer> iter = cleanupSafeAsyncStreamIterator(
                    capturedCfs, appId, shuffleId, mapIds, starts, ends);
                long streamId = owner.registerLazyStream(appId, iter, fetchChan);
                if (LOG.isLoggable(Level.FINE)) {
                    LOG.fine(String.format(
                        "[RESS_PROTO] serve stream registered app=%s shuffle=%d stream=%d "
                            + "chunks=%d logicalBlocks=%d batch=%b client=%s",
                        appId, shuffleId, streamId, blocks, logicalBlocks,
                        req.batchFetchEnabled, fetchChan.remoteAddress()));
                }
                // Register the futures so RessChunkFetchHandler resolves ChunkFetchRequests
                // without calling iter.next()/cf.get() on a Netty event-loop thread. When Spark
                // exposes the lazy cleanup overload, registerLazyStream marks the stream
                // buffer-materialized-on-next so connection cleanup does not force unresolved
                // futures.
                RessAsyncStreamRegistry.register(streamId, capturedCfs, fetchChan);
                handedOff = true;
                // Track this channel under the app so stopApplication can
                // release any streams left registered when the app dies.
                owner.trackAppFetchChannel(appId, fetchChan);
                long buildMs = (System.nanoTime() - capturedBuildStartNs) / 1_000_000L;
                long ackedMs = (System.nanoTime() - arrivedNs) / 1_000_000L;
                if (ackedMs >= fetchLogThresholdMs) {
                    LOG.info(String.format(
                        "[RESS] FetchShuffleBlocks app=%s shuffle=%d maps=%d "
                            + "batch=%b blocks=%d logicalBlocks=%d "
                            + "stream=%d submitDelayMs=%d "
                            + "buildMs=%d ackedMs=%d lazy=true",
                        appId, shuffleId, req.mapIds.length,
                        req.batchFetchEnabled, blocks, logicalBlocks, streamId,
                        capturedSubmitDelayMs, buildMs, ackedMs));
                } else if (LOG.isLoggable(Level.FINE)) {
                    LOG.fine(String.format(
                        "[RESS] FetchShuffleBlocks app=%s shuffle=%d maps=%d "
                            + "batch=%b blocks=%d logicalBlocks=%d "
                            + "stream=%d submitDelayMs=%d "
                            + "buildMs=%d ackedMs=%d lazy=true",
                        appId, shuffleId, req.mapIds.length,
                        req.batchFetchEnabled, blocks, logicalBlocks, streamId,
                        capturedSubmitDelayMs, buildMs, ackedMs));
                }
                callback.onSuccess(
                    new StreamHandle(streamId, blocks).toByteBuffer());
            } catch (Throwable t) {
                long totalMs = (System.nanoTime() - arrivedNs) / 1_000_000L;
                RessLife.event("sh" + req.shuffleId + "/serve", "SERVE-FAIL",
                    "totalMs=" + totalMs + " cause=" + t.getMessage());
                LOG.severe(String.format(
                    "[RESS] FetchShuffleBlocks ERROR app=%s shuffle=%d totalMs=%d: %s",
                    req.appId, req.shuffleId, totalMs, t.getMessage()));
                if (!handedOff) {
                    releaseWhenDone(cfsL);
                }
                callback.onFailure(t);
            } finally {
                nvtx.pop();
            }
        });
    }

    /** Release each buffer once produced, for a request that failed before its stream was
     *  registered (no client will fetch it). */
    private static void releaseWhenDone(List<CompletableFuture<ManagedBuffer>> cfs) {
        for (CompletableFuture<ManagedBuffer> cf : cfs) {
            cf.whenComplete((buf, err) -> {
                if (buf != null) {
                    try { buf.release(); } catch (Throwable ignored) {}
                }
            });
        }
    }

    /** Add each produced chunk's size to the serve counter, and its time from stream
     *  registration (now) to ready to serveProduceNanos. */
    private CompletableFuture<ManagedBuffer> countFetchBytes(CompletableFuture<ManagedBuffer> in) {
        final long registeredNs = System.nanoTime();
        return in.whenComplete((buffer, error) -> {
            if (error == null && buffer != null) {
                RessGauges.addServe(buffer.size());
                RessGauges.addServeProduce(System.nanoTime() - registeredNs);
            }
        });
    }

    /** Fail {@code in} after chunkFutureTimeoutMs with readiness diagnostics; a buffer
     *  produced after the timeout is released. */
    private CompletableFuture<ManagedBuffer> withChunkFutureTimeout(
            CompletableFuture<ManagedBuffer> in,
            String appId,
            int shuffleId,
            long mapId,
            int startReduceId,
            int endReduceId,
            int chunkIndex,
            int chunks) {
        if (in.isDone() || chunkFutureTimeoutMs <= 0) {
            return in;
        }
        CompletableFuture<ManagedBuffer> out = new CompletableFuture<>();
        ScheduledFuture<?> timeout = RessFutures.TIMEOUT_SCHEDULER.schedule(() -> {
            String msg = String.format(
                "[RESS] chunk-fetch future timed out waitMs=%d app=%s shuffle=%d "
                    + "map=%d reduce=[%d,%d) chunkIdx=%d/%d %s",
                chunkFutureTimeoutMs, appId, shuffleId, mapId, startReduceId,
                endReduceId, chunkIndex, chunks,
                serve.readinessDiag(appId, shuffleId, mapId, startReduceId, endReduceId));
            if (out.completeExceptionally(new TimeoutException(msg))) {
                LOG.warning(msg);
            }
        }, chunkFutureTimeoutMs, TimeUnit.MILLISECONDS);
        in.whenComplete((buf, err) -> {
            timeout.cancel(false);
            if (err == null) {
                if (!out.complete(buf) && buf != null) {
                    try { buf.release(); } catch (Throwable ignored) {}
                }
            } else {
                out.completeExceptionally(err);
            }
        });
        return out;
    }

    /** Placeholder iterator: chunks of an async stream are served by RessChunkFetchHandler. */
    private Iterator<ManagedBuffer> cleanupSafeAsyncStreamIterator(
            CompletableFuture<ManagedBuffer>[] cfs,
            String appId,
            int shuffleId,
            long[] mapIds,
            int[] starts,
            int[] ends) {
        return new Iterator<ManagedBuffer>() {
            @Override
            public boolean hasNext() {
                return false;
            }

            @Override
            public ManagedBuffer next() {
                throw new NoSuchElementException(String.format(
                    "[RESS] async stream must be served through RessChunkFetchHandler "
                        + "app=%s shuffle=%d chunks=%d firstMap=%d firstReduce=[%d,%d)",
                    appId, shuffleId, cfs.length,
                    mapIds.length == 0 ? -1L : mapIds[0],
                    starts.length == 0 ? -1 : starts[0],
                    ends.length == 0 ? -1 : ends[0]));
            }
        };
    }
}
