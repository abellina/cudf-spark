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
import com.nvidia.spark.rapids.ress.RessConf;
import com.nvidia.spark.rapids.ress.RessShuffleService;
import com.nvidia.spark.rapids.ress.RessTaskAdmission;
import com.nvidia.spark.rapids.ress.ImportedIpcPool;
import com.nvidia.spark.rapids.ress.RessBlockHandler;
import com.nvidia.spark.rapids.ress.ProxyFetchTarget;

import com.nvidia.spark.rapids.ress.metrics.RessGauges;
import com.nvidia.spark.rapids.ress.metrics.RessMetrics;
import com.nvidia.spark.rapids.ress.metrics.RessLife;

import com.nvidia.spark.rapids.ress.rpc.*;

import io.netty.channel.Channel;
import org.apache.spark.network.buffer.ManagedBuffer;
import org.apache.spark.network.client.RpcResponseCallback;
import org.apache.spark.network.client.TransportClient;
import org.apache.spark.network.shuffle.protocol.FetchShuffleBlocks;

import java.nio.ByteBuffer;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.atomic.AtomicLong;
import java.util.logging.Logger;
import ai.rapids.cudf.Cuda;
import ai.rapids.cudf.DeviceMemoryBuffer;
import ai.rapids.cudf.HostMemoryBuffer;
import java.util.logging.Level;
import java.util.Arrays;
import java.util.LinkedHashMap;


/**
 * RESS fetch plane extracted from {@link RessBlockHandler}.
 *
 * Holds the reducer-facing fetch/decode/handoff RPC-entry handlers (the "fetch" plane)
 * plus the private helpers used exclusively by them. OWNS the fetch-plane resources it was
 * injected with (emit/h2d/handoff-stream executors, the fetch gate, proxy client factory,
 * and the handoff registry); shared read-layer helpers and IPC-pool state stay in the owning
 * {@link RessBlockHandler} and are reached through {@link #owner}.
 */
public class RessFetchHandler {
    private final RessBlockHandler owner;
    private final ExecutorService emitExecutor;
    private final ExecutorService h2dExecutor;
    private final ExecutorService handoffStreamExecutor;
    private final PeerFetcher peerFetcher;
    private final RessFetchHandoffRegistry handoffRegistry;
    private final boolean handoffEnabled;
    private static final Logger LOG =
        Logger.getLogger(RessFetchHandler.class.getName());

    public RessFetchHandler(RessBlockHandler owner,
                     ExecutorService emitExecutor,
                     ExecutorService h2dExecutor,
                     ExecutorService handoffStreamExecutor,
                     FetchGate fetchGate,
                     RessPeerClients peerClients,
                     RessFetchHandoffRegistry handoffRegistry,
                     boolean handoffEnabled) {
        this.owner = owner;
        this.emitExecutor = emitExecutor;
        this.h2dExecutor = h2dExecutor;
        this.handoffStreamExecutor = handoffStreamExecutor;
        this.peerFetcher = new PeerFetcher(fetchGate, peerClients);
        this.handoffRegistry = handoffRegistry;
        this.handoffEnabled = handoffEnabled;
    }

    // ---- Fetch-plane lifecycle (driven by RessBlockHandler) ----
    public void handoffRemoveApp(String appId) {
        if (handoffEnabled) {
            handoffRegistry.removeApp(appId);
        }
    }

    public int handoffAbortChannel(Channel ch) {
        return handoffEnabled ? handoffRegistry.abortChannel(ch) : 0;
    }

    public String handoffSnapshot() {
        return handoffRegistry == null ? "handoffLive=[disabled]" : handoffRegistry.snapshot();
    }

    public void close() {
        try { peerFetcher.close(); } catch (Throwable ignored) {}
        try { handoffRegistry.close(); } catch (Throwable ignored) {}
        emitExecutor.shutdownNow();
        h2dExecutor.shutdownNow();
        handoffStreamExecutor.shutdownNow();
    }

    private FetchPlan planRoutes(FetchAndDecodeRequest req, long streamId) {
        if (req.mapIds == null || req.reduceIds == null
                || req.mapIds.length != req.reduceIds.length) {
            throw new IllegalArgumentException(
                "[RESS_HANDOFF] malformed request: map/reduce shape mismatch");
        }
        FetchPlan plan = new FetchPlan();
        for (int i = 0; i < req.mapIds.length; i++) {
            long mapId = req.mapIds[i];
            int[] reduces = req.reduceIds[i];
            if (reduces == null || reduces.length == 0) {
                throw new IllegalArgumentException(String.format(
                    "[RESS_HANDOFF] null/empty reduce ids for mapId=%d shuffle=%d "
                        + "-- refusing to silently drop map output", mapId, req.shuffleId));
            }
            ProxyFetchTarget sourceTarget = sourceTargetFor(req, i);
            if (req.batchFetchEnabled) {
                if (reduces.length != 2) {
                    throw new IllegalArgumentException(
                        "[RESS_HANDOFF] batchFetch requires [start,end) reduce pair");
                }
                int start = reduces[0];
                int end = reduces[1];
                if (end <= start) {
                    throw new IllegalArgumentException(String.format(
                        "[RESS_HANDOFF] batchFetch invalid reduce range [%d,%d) mapId=%d shuffle=%d "
                            + "-- refusing to silently drop map output", start, end, mapId,
                        req.shuffleId));
                }
                addPlannedReducerBatch(plan, req, streamId, mapId, start, end, sourceTarget);
            } else {
                for (int reduceId : reduces) {
                    addPlannedReducerSingle(
                        plan, req, streamId, mapId, reduceId, sourceTarget);
                }
            }
        }
        return plan;
    }
    private ProxyFetchTarget sourceTargetFor(FetchAndDecodeRequest req, int mapIndex) {
        if (req.isLocalSource(mapIndex)) {
            return null;
        }
        return new ProxyFetchTarget(req.execId, req.sourceHost(mapIndex), req.sourcePort(mapIndex));
    }
    private void addPlannedReducerBatch(
            FetchPlan plan,
            FetchAndDecodeRequest req,
            long streamId,
            long mapId,
            int startReduceId,
            int endReduceId,
            ProxyFetchTarget sourceTarget) {
        if (endReduceId <= startReduceId) {
            return;
        }
        FetchHandoffSourceKey key = keyForSource(sourceTarget);
        plan.add(
            key, mapId, new int[]{startReduceId, endReduceId},
            sourceTarget, endReduceId - startReduceId);
        logRouteDetail(streamId, req, mapId, startReduceId, endReduceId, key);
    }
    private void addPlannedReducerSingle(
            FetchPlan plan,
            FetchAndDecodeRequest req,
            long streamId,
            long mapId,
            int reduceId,
            ProxyFetchTarget sourceTarget) {
        FetchHandoffSourceKey key = keyForSource(sourceTarget);
        plan.add(
            key, mapId, new int[]{reduceId},
            sourceTarget, 1L);
        logRouteDetail(streamId, req, mapId, reduceId, reduceId + 1, key);
    }
    private FetchHandoffSourceKey keyForSource(ProxyFetchTarget sourceTarget) {
        if (sourceTarget == null || sourceTarget.host == null || sourceTarget.host.isEmpty()) {
            return new FetchHandoffSourceKey("", 0);
        }
        return new FetchHandoffSourceKey(sourceTarget.host, sourceTarget.port);
    }
    private void logRouteDetail(
            long streamId,
            FetchAndDecodeRequest req,
            long mapId,
            int startReduceId,
            int endReduceId,
            FetchHandoffSourceKey key) {
        if (LOG.isLoggable(Level.FINE)) {
            LOG.fine(String.format(
                "[RESS_HANDOFF] route-detail stream=%d task=%d app=%s shuffle=%d "
                    + "map=%d reduce=[%d,%d) target=%s",
                streamId, req.taskAttemptId, req.appId, req.shuffleId, mapId,
                startReduceId, endReduceId, key.label()));
        }
    }
    public void handleFetchAndDecode(
            TransportClient client,
            FetchAndDecodeRequest req, RpcResponseCallback callback) {
        if (!handoffEnabled) {
            callback.onFailure(new IllegalStateException(
                "[RESS_HANDOFF] disabled: set " + RessConf.HANDOFF_ENABLED_KEY + "=true"));
            return;
        }
        final Channel ch =
            client == null ? null : client.getChannel();
        if (RessLife.enabled()) {
            // Summary line for the whole fetch RPC ...
            RessLife.event("sh" + req.shuffleId + "/read", "READ",
                "task=" + req.taskAttemptId + " maps=" + req.mapIds.length
                    + " sources=" + req.sourceCount());
            // ... then one line per source map, tagged with the SAME sh<sh>/m<map>
            // key the write side uses, so `grep sh<sh>/m<map>` shows both the
            // producer lifecycle and every fetch pulling from it.
            for (int i = 0; i < req.mapIds.length; i++) {
                int[] r = req.reduceIds[i];
                String reduces = req.batchFetchEnabled
                    ? ("r[" + r[0] + "," + r[1] + ")")
                    : ("r" + Arrays.toString(r));
                RessLife.event(RessLife.map(req.shuffleId, req.mapIds[i]), "READ-BY",
                    "task=" + req.taskAttemptId + " " + reduces);
            }
        }
        long rid = RessBlockHandler.HANDOFF_RID.incrementAndGet();
        long arrivalNs = System.nanoTime();
        handoffStreamExecutor.submit(() -> {
            try {
                RessFetchHandoffRegistry.HandoffStream stream = handoffRegistry.createStream(req, ch);
                FetchPlan plan = planRoutes(req, stream.streamId);
                if (plan.totalLogicalBlocks() <= 0L) {
                    throw new IllegalStateException(
                        "[RESS_HANDOFF] empty route plan stream=" + stream.streamId);
                }
                if (plan.allLocal()) {
                    handleFetchAndDecodeLocal(stream, rid, arrivalNs, callback);
                } else {
                    handleFetchAndDecodeMultiSource(stream, rid, arrivalNs, callback, plan);
                }
            } catch (Throwable t) {
                callback.onFailure(new RuntimeException(String.format(
                    "[RESS_HANDOFF] failed opening stream app=%s shuffle=%d",
                    req.appId, req.shuffleId), t));
            }
        });
    }
    private void handleFetchAndDecodeLocal(
            RessFetchHandoffRegistry.HandoffStream stream,
            long rid, long arrivalNs,
            RpcResponseCallback callback) {
        FetchAndDecodeRequest req = stream.req;
        long fetchStartNs = System.nanoTime();
        CompletableFuture<ManagedBuffer> localFuture =
            owner.getLocalAggregateBlockDataAsync(
                req.appId, req.shuffleId, req.mapIds, req.reduceIds,
                req.batchFetchEnabled);
        localFuture.whenComplete((wire, fetchErr) -> emitExecutor.submit(() -> {
            long fetchEndNs = System.nanoTime();
            // Exact raw-bytes size for the pinned output. peekRawBytesForRequest
            // is O(1) per range from partitionRawLengths — no I/O.
            long totalRawHint = peekRawBytesForRequest(req);
            if (totalRawHint < 0L) totalRawHint = 0L;
            runStreamChunk(stream, "local", wire, fetchErr, totalRawHint,
                rid, arrivalNs, callback);
        }));
    }
    private void handleFetchAndDecodeMultiSource(
            RessFetchHandoffRegistry.HandoffStream stream,
            long rid, long arrivalNs,
            RpcResponseCallback callback,
            FetchPlan plan) {
        FetchAndDecodeRequest req = stream.req;
        LinkedHashMap<FetchHandoffSourceKey, FetchHandoffSourceGroup> groups = plan.groups;
        // [RESS_PATH] open (US4 T028): the gather NO LONGER holds an emit thread while registering.
        //
        // This used to be emitExecutor.submit(() -> { ... issued.get(gi2).get() ... }), i.e. a
        // thread taken up front and then parked for the whole registration. Registration blocks a
        // median of 81 ms per source (mean 154, p95 388), so at an 8-peer fan-in a stream sat on an
        // emit thread for a large fraction of a second before a byte moved -- which is why emit was
        // the only pool ever measured saturated (64/64, q=28).
        //
        // Now: registrations are issued concurrently on handoffStreamExecutor as before, but the
        // wait is a completion callback (RessGather.whenAllIssued). An emit thread is taken only
        // once every source has registered and there is real work to do.
        final List<FetchHandoffSourceGroup> glist = new ArrayList<>(groups.values());
        final long issueStartNs = System.nanoTime();
        final List<CompletableFuture<ArrayList<CompletableFuture<ManagedBuffer>>>> issued =
            new ArrayList<>(glist.size());
        for (FetchHandoffSourceGroup group : glist) {
            // Order is preserved by index below; the decoder pairs pieces with pieceSourceLabels
            // positionally, so glist order is what matters, not completion order.
            issued.add(CompletableFuture.supplyAsync(
                () -> fetchHandoffSourceGroupPieces(stream, group, rid, arrivalNs),
                handoffStreamExecutor));
        }
        RessGather.whenAllIssued(issued, handoffStreamExecutor, regErr -> {
            final long readyNs = System.nanoTime();
            LOG.info(String.format(
                "[RESS_PATH] issue streamId=%d sources=%d issueMs=%d",
                stream.streamId, glist.size(),
                (readyNs - issueStartNs) / 1_000_000L));
            // Hop to emitExecutor: the continuation calls emitNextStreamChunk, which still BLOCKS
            // on the per-stream flow-control gates -- RessFetchHandoffRegistry.awaitReadyAheadBudget
            // (READY_AHEAD_LOCK.wait). The count-based windowSem that also gated this path was
            // removed under US13 -- it bounded no memory and deadlocked a query.
            // Running it inline here would park a handoffStreamExecutor thread instead, moving the
            // cost rather than removing it.
            //
            // NOTE what US4 did and did not do. It removed the REGISTRATION wait, which was the
            // 81 ms/source (p95 388) part. It did NOT make emit non-blocking: emit still parks per
            // stream on the gates above, so emitExecutor is still sized to concurrent STREAMS, not
            // to cores. That is why T029 (shrink emit to ~cores) and T031 (merge emit into
            // handoffStreamExecutor) were both rejected -- see specs/003-pool-consolidation.
            emitExecutor.submit(() -> gatherRegisteredSources(
                stream, rid, arrivalNs, callback, groups, glist, issued, readyNs, regErr));
        });
    }

    /**
     * Continuation of the multi-source gather, run on {@code emitExecutor} once every source has
     * registered. Split out of {@link #handleFetchAndDecodeMultiSource} by US4 T028 so that the
     * emit thread is acquired here -- when there is work -- instead of being held across the
     * registration wait.
     */
    private void gatherRegisteredSources(
            RessFetchHandoffRegistry.HandoffStream stream,
            long rid, long arrivalNs,
            RpcResponseCallback callback,
            LinkedHashMap<FetchHandoffSourceKey, FetchHandoffSourceGroup> groups,
            List<FetchHandoffSourceGroup> glist,
            List<CompletableFuture<ArrayList<CompletableFuture<ManagedBuffer>>>> issued,
            long readyNs,
            Throwable regErr) {
        FetchAndDecodeRequest req = stream.req;
        final long startNs = System.nanoTime();
        ArrayList<CompletableFuture<ManagedBuffer>> pieces = new ArrayList<>();
        ArrayList<String> pieceSourceLabels = new ArrayList<>();
        boolean decoderSet = false;
        try {
            // Collect from the groups that DID register, even when another failed: those pieces
            // hold buffers and must reach releaseCompletedBuffers below rather than leak.
            for (int gi2 = 0; gi2 < glist.size(); gi2++) {
                CompletableFuture<ArrayList<CompletableFuture<ManagedBuffer>>> f = issued.get(gi2);
                if (f.isCompletedExceptionally()) {
                    continue;   // its failure is what regErr reports
                }
                // Cannot block: whenAllIssued only dispatches after every future has completed.
                ArrayList<CompletableFuture<ManagedBuffer>> gp = f.join();
                String groupLabel = glist.get(gi2).key.label();
                for (int gi = 0; gi < gp.size(); gi++) {
                    pieceSourceLabels.add(groupLabel);
                }
                pieces.addAll(gp);
            }
            if (regErr != null) {
                throw new IllegalStateException(
                    "[RESS_HANDOFF] source registration failed stream=" + stream.streamId, regErr);
            }
            if (pieces.isEmpty()) {
                callback.onFailure(new IllegalStateException(
                    "[RESS_HANDOFF] multi-source request had no source pieces"));
                handoffRegistry.closeStream(stream.streamId, false);
                return;
            }
            // Fast path: a single non-split source yields exactly one piece -> emit via the
            // leaner single-future runStreamChunk instead of the general multi-source
            // coalescing decoder (preserves the old single-source proxy latency path).
            if (pieces.size() == 1) {
                FetchHandoffSourceGroup only = groups.values().iterator().next();
                pieces.get(0).whenComplete((wire, peerErr) -> emitExecutor.submit(() -> {
                    long totalRawHint = wire != null ? wire.size() * 8L : 0L;
                    runStreamChunk(stream, "source=" + only.key.label(),
                        wire, peerErr, totalRawHint, rid, arrivalNs, callback);
                }));
                return;
            }
            handoffRegistry.setDecoder(stream,
                MultiSourceStreamDecoder.open(pieces, pieceSourceLabels, req));
            decoderSet = true;
            // queueMs now means what it always should have: how long this stream waited for an
            // EMIT slot, measured from the moment its sources were ready. Under the old code the
            // emit slot was taken before registration, so this number hid the registration wait.
            LOG.info(String.format(
                "[RESS_PATH] open streamId=%d task=%d sources=%d queueMs=%d setupMs=%d",
                stream.streamId, req.taskAttemptId, groups.size(),
                (startNs - readyNs) / 1_000_000L,
                (System.nanoTime() - startNs) / 1_000_000L));
            emitNextStreamChunk(stream, "multi-source-arrival",
                rid, arrivalNs, callback, false);
        } catch (Throwable t) {
            if (!decoderSet) {
                releaseCompletedBuffers(pieces);
            }
            handoffRegistry.closeStream(stream.streamId, false);
            callback.onFailure(new RuntimeException(String.format(
                "[RESS_HANDOFF] multi-source decode setup failed app=%s shuffle=%d stream=%d",
                req.appId, req.shuffleId, stream.streamId), t));
        }
    }
    private ArrayList<CompletableFuture<ManagedBuffer>> fetchHandoffSourceGroupPieces(
            RessFetchHandoffRegistry.HandoffStream stream,
            FetchHandoffSourceGroup group,
            long rid,
            long arrivalNs) {
        FetchAndDecodeRequest req = stream.req;
        FetchAndDecodeRequest sourceReq = new FetchAndDecodeRequest(
            req.appId, req.execId, req.shuffleId,
            group.mapIdsArray(), group.reduceIdsArray(),
            req.batchFetchEnabled, req.targetBatchBytes, req.maxConcurrent,
            req.taskAttemptId, group.key.host, group.key.port);
        CompletableFuture<ManagedBuffer> fetch;
        if (group.key.isLocal()) {
            fetch = owner.getLocalAggregateBlockDataAsync(
                req.appId, req.shuffleId, sourceReq.mapIds, sourceReq.reduceIds,
                req.batchFetchEnabled);
        } else {
            return fetchHandoffSingleRoutePieces(req, group);
        }
        ArrayList<CompletableFuture<ManagedBuffer>> out = new ArrayList<>(1);
        out.add(fetch);
        return out;
    }
    private ArrayList<CompletableFuture<ManagedBuffer>> fetchHandoffSingleRoutePieces(
            FetchAndDecodeRequest req,
            FetchHandoffSourceGroup group) {
        ArrayList<CompletableFuture<ManagedBuffer>> pieces = new ArrayList<>();
        ProxyFetchTarget sourceTarget = group.sourceTargets.get(0);
        // ONE registration for the whole source, N concurrent chunks (bench model).
        String host = sourceTarget != null ? sourceTarget.host : group.key.host;
        int port = sourceTarget != null ? sourceTarget.port : group.key.port;
        FetchShuffleBlocks wholeReq = new FetchShuffleBlocks(
            req.appId,
            req.execId,
            req.shuffleId,
            mapIdsArray(group, 0, group.mapIds.size()),
            reduceIdsArray(group, 0, group.mapIds.size()),
            req.batchFetchEnabled);
        int srcMaps = group.mapIds.size();
        // Match the peer's K-maps-per-chunk grouping so expectedChunks == numChunks served.
        int srcExpectedChunks =
            (RessBlockHandler.HANDOFF_SERVE_MAPS_PER_CHUNK > 1 && srcMaps > 0)
                ? (srcMaps + RessBlockHandler.HANDOFF_SERVE_MAPS_PER_CHUNK - 1) / RessBlockHandler.HANDOFF_SERVE_MAPS_PER_CHUNK
                : srcMaps;
        pieces.addAll(peerFetcher.lookupSourceStreamingChunksFromPeerAsync(
            wholeReq, host, port, "handoff-source-streaming",
            srcExpectedChunks, req.taskAttemptId));
        return pieces;
    }
    private static long[] mapIdsArray(FetchHandoffSourceGroup group, int start, int end) {
        long[] out = new long[end - start];
        for (int i = start; i < end; i++) {
            out[i - start] = group.mapIds.get(i);
        }
        return out;
    }
    private static int[][] reduceIdsArray(FetchHandoffSourceGroup group, int start, int end) {
        int[][] out = new int[end - start][];
        for (int i = start; i < end; i++) {
            out[i - start] = group.reduceIds.get(i);
        }
        return out;
    }
    private void releaseCompletedBuffers(
            ArrayList<CompletableFuture<ManagedBuffer>> pieces) {
        for (CompletableFuture<ManagedBuffer> piece : pieces) {
            if (piece.isDone() && !piece.isCompletedExceptionally() && !piece.isCancelled()) {
                ManagedBuffer buffer = piece.getNow(null);
                if (buffer != null) {
                    try { buffer.release(); } catch (Throwable ignored) {}
                }
            }
        }
    }
    private void runStreamChunk(
            RessFetchHandoffRegistry.HandoffStream stream,
            String sourceLabel,
            ManagedBuffer wire, Throwable fetchErr,
            long totalRawHint,
            long rid, long arrivalNs,
            RpcResponseCallback callback) {
        FetchAndDecodeRequest req = stream.req;
        try {
            if (fetchErr != null) {
                callback.onFailure(new RuntimeException(String.format(
                    "[RESS_HANDOFF] FetchAndDecode (%s) fetch failed app=%s shuffle=%d",
                    sourceLabel, req.appId, req.shuffleId), fetchErr));
                handoffRegistry.closeStream(stream.streamId, false);
                return;
            }
            if (wire == null || wire.size() <= 0L) {
                callback.onFailure(new IllegalStateException(String.format(
                    "[RESS_HANDOFF] FetchAndDecode (%s) returned empty buffer "
                        + "app=%s shuffle=%d",
                    sourceLabel, req.appId, req.shuffleId)));
                if (wire != null) {
                    try { wire.release(); } catch (Throwable ignored) {}
                }
                handoffRegistry.closeStream(stream.streamId, false);
                return;
            }
            // fetchCompBytes is counted once, by MultiSourceStreamDecoder, for this path too.
            // Single source -> SAME zero-copy path as multi-source: wrap the one resolved
            // wire as a completed future and decode via MultiSourceStreamDecoder ->
            // coalesceDrain (native HostMemoryBuffer gather) -> DirectWireDecoder. NO
            // DataInputStream, NO heap byte[] scratch, and it runs on the PUMP/DECOMPRESS
            // pools instead of inline on the aggBuild completion thread.
            ChunkDecoder decoder =
                MultiSourceStreamDecoder.open(
                    Collections.singletonList(
                        CompletableFuture.completedFuture(wire)), req);
            wire = null; // decoder owns release from here
            handoffRegistry.setDecoder(stream, decoder);
            emitNextStreamChunk(stream, sourceLabel, rid, arrivalNs, callback, false);
        } catch (Throwable t) {
            if (wire != null) {
                try { wire.release(); } catch (Throwable ignored) {}
            }
            try { handoffRegistry.closeStream(stream.streamId, false); } catch (Throwable ignored) {}
            callback.onFailure(new RuntimeException(String.format(
                "[RESS_HANDOFF] FetchAndDecode (%s) failed app=%s shuffle=%d",
                sourceLabel, req.appId, req.shuffleId), t));
        }
    }
    /** spark.rapids.ress.handoff.decodeAfterAdmission (see MultiSourceStreamDecoder). */
    private static final boolean DECODE_AFTER_ADMISSION =
        RessShuffleService.getConf().handoffDecodeAfterAdmission();

    private void emitNextStreamChunk(
            RessFetchHandoffRegistry.HandoffStream stream,
            String sourceLabel,
            long rid,
            long requestStartNs,
            RpcResponseCallback callback,
            boolean allowEndResponse) {
        FetchAndDecodeRequest req = stream.req;
        // decodeAfterAdmission: the decoder holds this task's chunks compressed until admission,
        // so waiting here in hasNext() would park an emit thread for the whole admission wait
        // (emitThreads is small; enough parked waiters would starve admitted tasks). Re-submit
        // the emit when the task is admitted instead.
        if (DECODE_AFTER_ADMISSION && req.taskAttemptId >= 0L
                && !RessTaskAdmission.isAdmitted(req.taskAttemptId)) {
            RessTaskAdmission.runWhenAdmitted(req.taskAttemptId, () -> emitExecutor.submit(() ->
                emitNextStreamChunk(stream, sourceLabel, rid, requestStartNs, callback,
                    allowEndResponse)));
            return;
        }
        RessFetchHandoffRegistry.HandoffBatch batch = null;
        boolean ownsBatch = true;
        stream.produceLock.lock();
        try {
        try {
            ChunkDecoder decoder = stream.decoder;
            if (decoder == null) {
                // decoder is only nulled by closeStream (a terminal transition). A fetch-next
                // that lands here raced a concurrent close: handleFetchNextChunk looked up a
                // live stream, then closeStream ran before this task read the decoder. Because
                // chunks carry isLast=false, the client ALWAYS over-issues one trailing
                // fetchNextChunk past the final chunk -- that trailing prefetch is expected.
                // If the stream was exhausted (every real chunk was delivered) reply StreamEnded
                // (benign, no data lost); only a non-exhausted close is a genuine abort to fail.
                if (allowEndResponse && stream.exhausted.get()) {
                    callback.onSuccess(new StreamEnded(stream.streamId).encode());
                } else {
                    callback.onFailure(new IllegalStateException(
                        "[RESS_STREAM] no decoder for streamId=" + stream.streamId));
                    handoffRegistry.closeStream(stream.streamId, false);
                }
                return;
            }
            if (!decoder.hasNext()) {
                handoffRegistry.markStreamExhausted(stream.streamId);
                if (allowEndResponse) {
                    callback.onSuccess(new StreamEnded(stream.streamId).encode());
                } else {
                    // EMPTY reduce partition: the sources for this reduce hold only 0-row kudo
                    // blocks (e.g. a single rawLen=0 block header, ~17 wire bytes), so the decoder
                    // legitimately produces NO chunks. This is NOT an error. Reply with an empty
                    // TERMINAL BatchReady (actualBytes=0, isLast=true): the fetchAndDecode client
                    // decodes it as a BatchReady and the reader maps actualBytes==0 -> empty batch
                    // and isLast -> stream end (an empty reduce iterator). Previously this threw
                    // "stream produced no chunks" on the FIRST fetch, failing the reduce task and
                    // forcing a stage retry (22 near-empty partitions hit it at ~434/500).
                    callback.onSuccess(new BatchReady(
                        stream.streamId, -1L, 0L, 0L, 0, true).encode());
                }
                return;
            }
            batch = handoffRegistry.createReadyBatch(stream, 0L);

            long decodeStartNs = System.nanoTime();
            ChunkDecoder.DecodedChunk decoded = decoder.nextChunk();
            if (decoded == null) {
                handoffRegistry.abort(batch.batchId);
                ownsBatch = false;
                handoffRegistry.markStreamExhausted(stream.streamId);
                if (allowEndResponse) {
                    callback.onSuccess(new StreamEnded(stream.streamId).encode());
                } else {
                    // Empty reduce partition (first fetch decoded no chunk) -- not an error.
                    // Reply empty terminal BatchReady so the reader yields an empty iterator,
                    // same as the decoder.hasNext()==false case above.
                    callback.onSuccess(new BatchReady(
                        stream.streamId, -1L, 0L, 0L, 0, true).encode());
                }
                return;
            }
            long decodeEndNs = System.nanoTime();
            // Do not look ahead here: multi-source decoders may need to wait for another
            // source future, and this RPC already has a decoded chunk ready to send.
            boolean isLast = false;

            if (!batch.setPinned(decoded.pinned)) {
                decoded.pinned.close();
                callback.onFailure(new IllegalStateException(
                    "[RESS_HANDOFF] batch " + batch.batchId
                        + " already had a pinned buffer during " + sourceLabel + " decode"));
                return;
            }
            batch.actualBytes = decoded.totalBytes;
            batch.pageable = decoded.pageable;
            if (!handoffRegistry.markReady(batch)) {
                batch.releasePinnedQuiet();
                callback.onFailure(new IllegalStateException(
                    "[RESS_HANDOFF] batch " + batch.batchId
                        + " was aborted during " + sourceLabel + " decode"));
                return;
            }
            long batchReadyNs = System.nanoTime();
            // [RESS_PATH] Server-side attribution for one chunk. Every stage was already timed
            // here and none of it was ever logged, so the produce half of the path could not be
            // measured at all. preDecodeMs covers admission (stream window + decode-ahead budget)
            // and the gather from peers; decodeMs is the decode itself.
            LOG.info(String.format(
                "[RESS_PATH] produce streamId=%d task=%d bytes=%d preDecodeMs=%d "
                    + "windowMs=%d readyAheadMs=%d sweepMs=%d decodeMs=%d produceMs=%d",
                batch.streamId, req.taskAttemptId, decoded.totalBytes,
                (decodeStartNs - requestStartNs) / 1_000_000L,
                RessFetchHandoffRegistry.LAST_WINDOW_WAIT_NS.get() / 1_000_000L,
                RessFetchHandoffRegistry.LAST_READYAHEAD_WAIT_NS.get() / 1_000_000L,
                RessFetchHandoffRegistry.LAST_SWEEP_NS.get() / 1_000_000L,
                (decodeEndNs - decodeStartNs) / 1_000_000L,
                (batchReadyNs - requestStartNs) / 1_000_000L));
            RessLife.event("sh" + req.shuffleId + "/read", "DECODED",
                "task=" + req.taskAttemptId + " bytes=" + decoded.totalBytes
                    + " blocks=" + decoded.blockCount + " last=" + isLast);
            callback.onSuccess(new BatchReady(
                batch.streamId, batch.batchId, decoded.totalBytes,
                decoded.dataLen, decoded.blockCount, isLast).encode());
            ownsBatch = false;
        } catch (Throwable t) {
            if (batch != null && ownsBatch) {
                try { handoffRegistry.abort(batch.batchId); } catch (Throwable ignored) {}
            }
            try { handoffRegistry.closeStream(stream.streamId, false); } catch (Throwable ignored) {}
            callback.onFailure(new RuntimeException(String.format(
                "[RESS_HANDOFF] stream chunk failed source=%s app=%s shuffle=%d stream=%d",
                sourceLabel, req.appId, req.shuffleId, stream.streamId), t));
        }
        } finally {
            stream.produceLock.unlock();
        }
    }
    private long peekRawBytesForRequest(FetchAndDecodeRequest req) {
        if (req.mapIds == null || req.reduceIds == null
                || req.mapIds.length != req.reduceIds.length) {
            throw new IllegalArgumentException(
                "[RESS_HANDOFF] malformed request: map/reduce shape mismatch");
        }
        long total = 0L;
        for (int i = 0; i < req.mapIds.length; i++) {
            long mapId = req.mapIds[i];
            int[] reduces = req.reduceIds[i];
            if (reduces == null || reduces.length == 0) {
                continue;
            }
            long perMap;
            if (req.batchFetchEnabled) {
                if (reduces.length != 2) {
                    throw new IllegalArgumentException(
                        "[RESS_HANDOFF] batchFetch requires [start,end) reduce pair");
                }
                perMap = owner.peekRangeRawBytes(
                    req.appId, req.shuffleId, mapId, reduces[0], reduces[1]);
            } else {
                perMap = 0L;
                for (int reduceId : reduces) {
                    long r = owner.peekRangeRawBytes(
                        req.appId, req.shuffleId, mapId, reduceId, reduceId + 1);
                    if (r < 0L) return -1L;
                    perMap += r;
                }
            }
            if (perMap < 0L) return -1L;
            total += perMap;
        }
        return total;
    }
    public void handleAcceptInto(
            TransportClient client,
            AcceptIntoRequest req, RpcResponseCallback callback) {
        handleAcceptInto(req, callback, 0L, 0, false);
    }
    public void handleAcceptInto(
            AcceptIntoRequest req, RpcResponseCallback callback,
            long directDevicePtr, int directCudaDeviceId, boolean directPointer) {
        if (!handoffEnabled) {
            callback.onFailure(new IllegalStateException(
                "[RESS_HANDOFF] disabled: set " + RessConf.HANDOFF_ENABLED_KEY + "=true"));
            return;
        }
        // Run on fetchExecutor — H2D + CUDA import touches the GPU and we don't
        // want to block the netty event loop.
        h2dExecutor.submit(() -> doAcceptInto(
            req, callback, directDevicePtr, directCudaDeviceId, directPointer));
    }
    private void doAcceptInto(AcceptIntoRequest req, RpcResponseCallback callback,
                              long directDevicePtr, int directCudaDeviceId,
                              boolean directPointer) {
        long acceptStartNs = System.nanoTime();
        RessFetchHandoffRegistry.HandoffBatch existing = handoffRegistry.lookup(req.batchId);
        if (existing == null) {
            LOG.warning(String.format(
                "[RESS_HANDOFF_LIFE] accept-abandon batch=%d stream=%d reason=not-in-registry"
                    + " (removed before accept, or never registered)",
                req.batchId, req.streamId));
            callback.onSuccess(new BatchDelivered(
                req.batchId, BatchDelivered.Status.ABANDONED,
                "unknown or expired batch").encode());
            return;
        }
        if (existing.streamId != req.streamId) {
            LOG.warning(String.format(
                "[RESS_HANDOFF_TRACE] accept-stream-mismatch reqStream=%d batchStream=%d batch=%d",
                req.streamId, existing.streamId, req.batchId));
            callback.onSuccess(new BatchDelivered(
                req.batchId, BatchDelivered.Status.H2D_ERROR,
                "stream mismatch for batch " + req.batchId).encode());
            return;
        }
        RessFetchHandoffRegistry.HandoffBatch b = handoffRegistry.accept(req.batchId);
        if (b == null) {
            LOG.warning(String.format(
                "[RESS_HANDOFF_LIFE] accept-abandon batch=%d stream=%d reason=accept-null"
                    + " (present at lookup but not READY at accept; see accept-refused/cleanup"
                    + " for this batch)",
                req.batchId, req.streamId));
            callback.onSuccess(new BatchDelivered(
                req.batchId, BatchDelivered.Status.ABANDONED,
                "unknown or expired batch").encode());
            return;
        }
        HostMemoryBuffer pinned = b.pinned();
        if (pinned == null) {
            handoffRegistry.abortAccepted(req.batchId);
            callback.onSuccess(new BatchDelivered(
                req.batchId, BatchDelivered.Status.DECODE_ERROR,
                "phase 1 did not produce a pinned buffer").encode());
            return;
        }
        long actual = b.actualBytes;
        if (actual <= 0L || actual > pinned.getLength()) {
            actual = pinned.getLength();
        }
        if (req.deviceCapacity < actual) {
            handoffRegistry.abortAccepted(req.batchId);
            callback.onSuccess(new BatchDelivered(
                req.batchId, BatchDelivered.Status.H2D_ERROR,
                "device capacity " + req.deviceCapacity + " < batch " + actual).encode());
            return;
        }

        // Look up the executor's IPC mempool (set up at app start via the
        // existing OpenIpcPool path used by mapper push). We use the same
        // import — RESS NM is symmetric: it can H2D into the same imported
        // pool now that mapper push imports it for D2H.
        CompletableFuture<ImportedIpcPool> poolF = null;
        int devId = directCudaDeviceId;
        if (!directPointer) {
            String key = req.appId + "/" + req.execId;
            poolF = owner.getIpcPoolFuture(key);
            if (poolF == null) {
                handoffRegistry.abortAccepted(req.batchId);
                callback.onSuccess(new BatchDelivered(
                    req.batchId, BatchDelivered.Status.H2D_ERROR,
                    "no IPC pool for exec " + key + "; reducer must OpenIpcPool first").encode());
                return;
            }
            Integer lookedUpDevId = owner.getIpcDevice(key);
            if (lookedUpDevId == null) {
                handoffRegistry.abortAccepted(req.batchId);
                callback.onSuccess(new BatchDelivered(
                    req.batchId, BatchDelivered.Status.H2D_ERROR,
                    "no CUDA device id for exec " + key).encode());
                return;
            }
            devId = lookedUpDevId;
        }

        long h2dStartNs = System.nanoTime();
        try {
            Cuda.setDevice(devId);
            if (directPointer) {
                copyToDevice(directDevicePtr + req.destOffset, pinned, actual);
            } else {
                ImportedIpcPool peerPool = poolF.get();
                copyH2DWithImportRetry(req, peerPool, pinned, actual, devId,
                    b.pageable);
            }
            // DELIVERY BARRIER (spec 008, research R8). Do not reply OK until the batch's bytes
            // are actually visible to the reader. This is NOT belt-and-braces: the source buffer is
            // allocated by HostMemoryBuffer.allocate(bytes) at DirectWireDecoder:339, which prefers
            // pinned but SILENTLY FALLS BACK to pageable when PinnedMemoryPool.tryAllocate returns
            // null (HostMemoryBuffer.java:137-145). Pageable-source H2D is the one documented case
            // where cudaMemcpy returns after staging but BEFORE the DMA to the destination lands.
            // The reader then reads the offsets tail and gets garbage -> garbage realDataLen ->
            // [RESS_CORPUS] offsets OOB. It is load-dependent because the fallback only fires once
            // the pinned pool is exhausted, which is why the biggest queries hit it and a cluster
            // with a 32GB pool and a smaller working set never did.
            //
            // Stream-scoped on purpose. A device-wide Cuda.deviceSynchronize() would also mask it
            // and is FORBIDDEN (spec 008 FR-019): it stalls unrelated work in the hot reduce path.
            // This runs on the thread that issued the copy, so it is correct under both the legacy
            // null stream and per-thread default streams. In the common (pinned) case the copy has
            // already completed and this returns immediately.
            Cuda.DEFAULT_STREAM.sync();
            handoffRegistry.complete(req.batchId);
            long doneNs = System.nanoTime();
            long totalMs = (doneNs - acceptStartNs) / 1_000_000L;
            RessGauges.addAccept(actual, doneNs - h2dStartNs, doneNs - acceptStartNs);
            // [RESS_PATH] Delivery half: the host-to-device copy that hands the chunk to the
            // reader. h2dMs is the copy itself; acceptMs includes the lookup and pinned-buffer
            // handling before it.
            LOG.info(String.format(
                "[RESS_PATH] deliver batchId=%d h2dMs=%d acceptMs=%d",
                req.batchId, (doneNs - h2dStartNs) / 1_000_000L, totalMs));
            callback.onSuccess(new BatchDelivered(
                req.batchId, BatchDelivered.Status.OK, "").encode());
        } catch (Throwable t) {
            handoffRegistry.abortAccepted(req.batchId);
            LOG.log(Level.WARNING, String.format(
                "[RESS_HANDOFF] AcceptInto H2D failed stream=%d batch=%d bytes=%d",
                req.streamId, req.batchId, actual), t);
            callback.onSuccess(new BatchDelivered(
                req.batchId, BatchDelivered.Status.H2D_ERROR,
                "H2D failed: " + t.getMessage()).encode());
        }
    }
    /**
     * Synchronous host-to-device copy of the first {@code length} bytes of {@code src} to
     * {@code devPtr}. The device buffer only wraps {@code devPtr}: closing it frees nothing.
     */
    private static void copyToDevice(long devPtr, HostMemoryBuffer src, long length) {
        try (DeviceMemoryBuffer dst = DeviceMemoryBuffer.fromRmm(devPtr, length, 0L)) {
            dst.copyFromMemoryBuffer(0L, src, 0L, length, Cuda.DEFAULT_STREAM);
        }
    }

    private void copyH2DWithImportRetry(
            AcceptIntoRequest req,
            ImportedIpcPool peerPool,
            HostMemoryBuffer src,
            long actual,
            int devId,
            boolean pageableSrc) throws Exception {
        Throwable last = null;
        for (int attempt = 1; attempt <= 2; attempt++) {
            long peerDevPtr = 0L;
            long importStartNs = System.nanoTime();
            try {
                peerDevPtr = peerPool.importPointer(req.exportData);
                long importEndNs = System.nanoTime();
                // Pairs with [RESS_IPC_FREE]: the interval between the two is the lifetime of this
                // import, so two live imports of the same ptr show up as overlapping intervals.
                LOG.info(String.format(
                    "[RESS_IPC_IMPORT] path=h2d app=%s exec=%s stream=%d batch=%d pool=0x%x "
                        + "ptr=0x%x attempt=%d src=%s srcAddr=0x%x bytes=%d",
                    req.appId, req.execId, req.streamId, req.batchId, peerPool.handle(), peerDevPtr,
                    attempt, pageableSrc ? "pageable" : "pinned", src.getAddress(), actual));
                copyToDevice(peerDevPtr + req.destOffset, src, actual);
                Cuda.DEFAULT_STREAM.sync();
                long h2dDoneNs = System.nanoTime();
                return;
            } catch (Throwable t) {
                last = t;
                if (attempt >= 2) {
                    break;
                }
                LOG.log(Level.WARNING, String.format(
                    "[RESS_HANDOFF] AcceptInto H2D retry stream=%d batch=%d bytes=%d "
                        + "cap=%d attempt=%d",
                    req.streamId, req.batchId, actual, req.deviceCapacity, attempt), t);
                try { Thread.sleep(1L); } catch (InterruptedException ie) {
                    Thread.currentThread().interrupt();
                    throw ie;
                }
            } finally {
                if (peerDevPtr != 0L) {
                    logIpcFree(req, peerPool.handle(), peerDevPtr, attempt);
                    try { peerPool.freePointer(peerDevPtr); }
                    catch (Throwable ignored) {}
                }
            }
        }
        if (last instanceof Exception) {
            throw (Exception) last;
        }
        throw new RuntimeException(last);
    }
    /** Logged before every free of an imported pointer, so a crash inside cudaFree leaves the
     *  request it belonged to as the last [RESS_IPC_FREE] line of the crashing thread. */
    private static void logIpcFree(AcceptIntoRequest req, long peerPool, long peerDevPtr,
                                   int attempt) {
        LOG.info(String.format(
            "[RESS_IPC_FREE] path=h2d app=%s exec=%s stream=%d batch=%d pool=0x%x ptr=0x%x "
                + "attempt=%d",
            req.appId, req.execId, req.streamId, req.batchId, peerPool, peerDevPtr, attempt));
    }

    public void handleBatchAbort(
            TransportClient client,
            BatchAbort req, RpcResponseCallback callback) {
        if (!handoffEnabled) {
            callback.onSuccess(ByteBuffer.allocate(0));
            return;
        }
        String appId = req.batchId <= 0L
            ? handoffRegistry.streamAppId(req.streamId)
            : handoffRegistry.batchAppId(req.batchId);
        if (appId != null) {
            try {
                RessBlockHandler.checkAuth(client, appId);
            } catch (SecurityException e) {
                callback.onFailure(e);
                return;
            }
        }
        if (req.batchId <= 0L) {
            handoffRegistry.closeStream(req.streamId, false);
        } else {
            handoffRegistry.abort(req.batchId);
        }
        callback.onSuccess(ByteBuffer.allocate(0));
    }
    public void handleFetchNextChunk(
            TransportClient client,
            FetchNextChunk req,
            RpcResponseCallback callback) {
        if (!handoffEnabled) {
            callback.onFailure(new IllegalStateException(
                "[RESS_HANDOFF] disabled: set " + RessConf.HANDOFF_ENABLED_KEY + "=true"));
            return;
        }
        emitExecutor.submit(() -> {
            RessFetchHandoffRegistry.HandoffStream stream =
                handoffRegistry.lookupStream(req.streamId);
            if (stream == null) {
                callback.onSuccess(new StreamEnded(req.streamId).encode());
                return;
            }
            try {
                RessBlockHandler.checkAuth(client, stream.req.appId);
            } catch (SecurityException e) {
                callback.onFailure(e);
                return;
            }
            emitNextStreamChunk(stream, "fetch-next", RessBlockHandler.HANDOFF_RID.incrementAndGet(),
                System.nanoTime(), callback, true);
        });
    }
}
