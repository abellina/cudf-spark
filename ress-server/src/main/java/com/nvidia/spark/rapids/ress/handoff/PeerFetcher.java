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

import com.nvidia.spark.rapids.ress.RessBlockHandler;
import com.nvidia.spark.rapids.ress.RessFutures;
import com.nvidia.spark.rapids.ress.RessShuffleService;
import com.nvidia.spark.rapids.ress.metrics.RessGauges;
import java.nio.ByteBuffer;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.logging.Level;
import java.util.logging.Logger;
import org.apache.spark.network.buffer.ManagedBuffer;
import org.apache.spark.network.buffer.NioManagedBuffer;
import org.apache.spark.network.client.ChunkReceivedCallback;
import org.apache.spark.network.client.RpcResponseCallback;
import org.apache.spark.network.client.TransportClient;
import org.apache.spark.network.client.TransportClientFactory;
import org.apache.spark.network.shuffle.protocol.BlockTransferMessage;
import org.apache.spark.network.shuffle.protocol.FetchShuffleBlocks;
import org.apache.spark.network.shuffle.protocol.StreamHandle;
import java.util.concurrent.TimeoutException;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicLong;

/** Peer/proxy fetch client: pulls aggregate/adaptive chunk pieces from a peer NM's RESS
 *  serve endpoint over a gated TransportClient. Extracted from RessFetchHandler. */
final class PeerFetcher {
    private static final Logger LOG = Logger.getLogger(PeerFetcher.class.getName());
    private static final boolean GATE_ON_RECEIVE = RessShuffleService.getConf().gateOnReceive();
    private static final int     GATE_RETRY_MS   = RessShuffleService.getConf().gateOnReceiveRetryMs();
    private static final boolean STRIPE_CHUNKS   = RessShuffleService.getConf().fetchStripeChunks();
    private static final String  NOT_READY_MARKER = "[RESS_NOT_READY]";
    private final FetchGate fetchGate;
    private final TransportClientFactory proxyClientFactory;

    PeerFetcher(FetchGate fetchGate, TransportClientFactory proxyClientFactory) {
        this.fetchGate = fetchGate;
        this.proxyClientFactory = proxyClientFactory;
    }

    void close() {
        try { proxyClientFactory.close(); } catch (Throwable ignored) {}
    }

    private CompletableFuture<ArrayList<CompletableFuture<ManagedBuffer>>>
            fetchAdaptiveChunkPiecesFromPeerAsync(
            FetchShuffleBlocks req, String host, int port, String routeLabel,
            int expectedChunks, String adaptTag, long taskId) {
        // FRAME-SPLIT ADAPTATION (non-blocking core): the peer serve may SPLIT an oversized
        // chunk (>2GiB frame) into MULTIPLE block-aligned chunks, so served numChunks (n) can
        // exceed the client's expectedChunks. Every served chunk becomes one source piece to
        // the reduce decoder. n is only known once the StreamHandle reply arrives; this returns
        // a future that completes with EXACTLY n piece futures (each a <=2GiB source). Callers
        // that must size a decoder synchronously await this (fetchAdaptiveChunkPiecesFromPeer /
        // awaitAdaptivePieceList); callers with many maps fire several of these concurrently and
        // await once, so register round-trips overlap.
        final CompletableFuture<ArrayList<CompletableFuture<ManagedBuffer>>> listReady =
            new CompletableFuture<>();
        if (GATE_ON_RECEIVE) {
          final long startNs = System.nanoTime();
          final AtomicBoolean gaugeSettled =
              new AtomicBoolean(false);
          final Runnable decGauge = () -> {
              gaugeSettled.compareAndSet(false, true);
          };
          listReady.whenComplete((r, e) -> { if (e != null) decGauge.run(); });
          try {
            // [RESS_PEER] Split the peer-open cost: getting a pooled connection, the registration
            // round trip, and the wait for the first chunk to actually arrive. Stream open is ~84%
            // of all gather time and most of it was unattributed.
            final long connStartNs = System.nanoTime();
            TransportClient sourceClient = proxyClientFactory.createClient(host, port);
            final long connMs = (System.nanoTime() - connStartNs) / 1_000_000L;
            final long rpcStartNs = System.nanoTime();
            final AtomicBoolean firstChunkLogged =
                new AtomicBoolean(false);
            sourceClient.sendRpc(req.toByteBuffer(), new RpcResponseCallback() {
                @Override
                public void onSuccess(ByteBuffer response) {
                    final long regMs = (System.nanoTime() - rpcStartNs) / 1_000_000L;
                    final long afterRegNs = System.nanoTime();
                    try {
                        StreamHandle streamHandle = (StreamHandle)
                            BlockTransferMessage.Decoder.fromByteBuffer(response);
                        final int n = streamHandle.numChunks;
                        if (n != expectedChunks) {
                            LOG.info(String.format(
                                "[RESS_SPLIT] client adapt (%s) app=%s shuffle=%d expected=%d served=%d from=%s:%d",
                                adaptTag, req.appId, req.shuffleId, expectedChunks, n, host, port));
                        }
                        final ArrayList<CompletableFuture<ManagedBuffer>> pieceFutures =
                            new ArrayList<>(n);
                        for (int i = 0; i < n; i++) {
                            pieceFutures.add(new CompletableFuture<ManagedBuffer>());
                        }
                        CompletableFuture<Void> allDone = CompletableFuture.allOf(
                            pieceFutures.toArray(new CompletableFuture[0]));
                        allDone.whenComplete((r, e) -> decGauge.run());
                        if (!listReady.complete(pieceFutures)) {
                            IllegalStateException gone = new IllegalStateException(
                                "[RESS] adaptive source register raced past caller timeout " + host + ":" + port);
                            for (CompletableFuture<ManagedBuffer> pp : pieceFutures) pp.completeExceptionally(gone);
                            return;
                        }
                        for (int c = 0; c < n; c++) {
                            final int cc = c;
                            fetchChunkGatedWithRetry(sourceClient, host, port, taskId, streamHandle.streamId, cc, startNs,
                                new ChunkReceivedCallback() {
                                    @Override
                                    public void onSuccess(int chunkIndex, ManagedBuffer buffer) {
                                        if (firstChunkLogged.compareAndSet(false, true)) {
                                            LOG.info(String.format("[RESS_PEER] open target=%s:%d chunks=%d connMs=%d regMs=%d firstChunkMs=%d totalMs=%d",
                                                host, port, n, connMs, regMs, (System.nanoTime() - afterRegNs) / 1_000_000L,
                                                (System.nanoTime() - connStartNs) / 1_000_000L));
                                        }
                                        ManagedBuffer retained = buffer.retain();
                                        ArrayList<ManagedBuffer> single = new ArrayList<>(1);
                                        single.add(retained);
                                        ManagedBuffer piece = new ProxyAggregateManagedBuffer(single);
                                        if (!pieceFutures.get(cc).complete(piece)) piece.release();
                                    }
                                    @Override
                                    public void onFailure(int chunkIndex, Throwable e) {
                                        logProxyFetchFailure(routeLabel, host, port, req, "chunk=" + cc, e);
                                        pieceFutures.get(cc).completeExceptionally(e);
                                    }
                                });
                        }
                    } catch (Throwable t) {
                        if (!listReady.completeExceptionally(t)) {
                            ArrayList<CompletableFuture<ManagedBuffer>> pf = listReady.getNow(null);
                            if (pf != null) { for (CompletableFuture<ManagedBuffer> pp : pf) pp.completeExceptionally(t); }
                        }
                    }
                }
                @Override
                public void onFailure(Throwable e) {
                    logProxyFetchFailure(routeLabel, host, port, req, "rpc", e);
                    if (!listReady.completeExceptionally(e)) {
                        ArrayList<CompletableFuture<ManagedBuffer>> pf = listReady.getNow(null);
                        if (pf != null) { for (CompletableFuture<ManagedBuffer> pp : pf) pp.completeExceptionally(e); }
                    }
                }
            });
          } catch (Throwable t) {
            listReady.completeExceptionally(t);
          }
          return listReady;
        }
        // Exactly-once release of the fetch-gate permit + peer-fetch gauge. The permit returns
        // what its dispatch charged; released before dispatch, the gate drops the fetch unrun.
        final FetchGate.Permit gatePermit = new FetchGate.Permit(taskId);
        final AtomicBoolean gateSettled =
            new AtomicBoolean(false);
        final AtomicLong gateBytes =
            new AtomicLong(0L);
        final Runnable releaseGateAndGauge = () -> {
            if (gateSettled.compareAndSet(false, true)) {
                fetchGate.release(gatePermit, gateBytes.get());
            }
        };
        // Any EXCEPTIONAL completion of listReady (early failure, or a waiter timing out and
        // marking it failed) frees the gate/gauge. On SUCCESS, listReady completes normally and
        // the gate is released instead by allDone (when all n chunks land).
        listReady.whenComplete((r, e) -> { if (e != null) releaseGateAndGauge.run(); });
        final long startNs = System.nanoTime();
        fetchGate.submit(gatePermit, () -> {
          try {
            TransportClient sourceClient = proxyClientFactory.createClient(host, port);
            sourceClient.sendRpc(req.toByteBuffer(), new RpcResponseCallback() {
                @Override
                public void onSuccess(ByteBuffer response) {
                    try {
                        StreamHandle streamHandle = (StreamHandle)
                            BlockTransferMessage.Decoder.fromByteBuffer(response);
                        final int n = streamHandle.numChunks;
                        if (n != expectedChunks) {
                            LOG.info(String.format(
                                "[RESS_SPLIT] client adapt (%s) app=%s shuffle=%d expected=%d served=%d from=%s:%d",
                                adaptTag, req.appId, req.shuffleId, expectedChunks, n, host, port));
                        }
                        // Build EXACTLY n piece futures -- one per served chunk.
                        final ArrayList<CompletableFuture<ManagedBuffer>> pieceFutures =
                            new ArrayList<>(n);
                        for (int i = 0; i < n; i++) {
                            pieceFutures.add(new CompletableFuture<ManagedBuffer>());
                        }
                        // Release the fetch-gate permit + gauge once ALL n chunks land.
                        CompletableFuture<Void> allDone = CompletableFuture.allOf(
                            pieceFutures.toArray(new CompletableFuture[0]));
                        allDone.whenComplete((r, e) -> releaseGateAndGauge.run());
                        // Hand the correctly-sized list to the caller BEFORE issuing chunk
                        // fetches, so the reduce decoder is built with exactly n sources. If
                        // the caller already gave up (register raced past its timeout), do NOT
                        // fetch -- fail the (orphaned) pieces so the wired release fires and no
                        // retained buffers leak into futures nobody consumes.
                        if (!listReady.complete(pieceFutures)) {
                            IllegalStateException gone = new IllegalStateException(
                                "[RESS] adaptive source register raced past caller timeout "
                                    + host + ":" + port);
                            for (CompletableFuture<ManagedBuffer> p : pieceFutures) {
                                p.completeExceptionally(gone);
                            }
                            return;
                        }
                        for (int c = 0; c < n; c++) {
                            sourceClient.fetchChunk(streamHandle.streamId, c,
                                new ChunkReceivedCallback() {
                                    @Override
                                    public void onSuccess(int chunkIndex, ManagedBuffer buffer) {
                                        ManagedBuffer retained = buffer.retain();
                                        ArrayList<ManagedBuffer> single = new ArrayList<>(1);
                                        single.add(retained);
                                        ManagedBuffer piece =
                                            new ProxyAggregateManagedBuffer(single);
                                        if (!pieceFutures.get(chunkIndex).complete(piece)) {
                                            piece.release();
                                        }
                                    }

                                    @Override
                                    public void onFailure(int chunkIndex, Throwable e) {
                                        logProxyFetchFailure(routeLabel, host, port, req,
                                            "chunk=" + chunkIndex, e);
                                        pieceFutures.get(chunkIndex).completeExceptionally(e);
                                    }
                                });
                        }
                        if (LOG.isLoggable(Level.FINE)) {
                            LOG.fine(String.format(
                                "[RESS_PROTO] adaptive source fetch route=%s target=%s:%d "
                                    + "app=%s shuffle=%d chunks=%d registeredMs=%d",
                                routeLabel, host, port, req.appId, req.shuffleId, n,
                                (System.nanoTime() - startNs) / 1_000_000L));
                        }
                    } catch (Throwable t) {
                        // If listReady wasn't handed out yet, fail it (hook frees the gate);
                        // otherwise fail its pieces so allDone completes -> release fires.
                        if (!listReady.completeExceptionally(t)) {
                            ArrayList<CompletableFuture<ManagedBuffer>> pf =
                                listReady.getNow(null);
                            if (pf != null) {
                                for (CompletableFuture<ManagedBuffer> p : pf) {
                                    p.completeExceptionally(t);
                                }
                            }
                        }
                    }
                }

                @Override
                public void onFailure(Throwable e) {
                    logProxyFetchFailure(routeLabel, host, port, req, "rpc", e);
                    if (!listReady.completeExceptionally(e)) {
                        ArrayList<CompletableFuture<ManagedBuffer>> pf =
                            listReady.getNow(null);
                        if (pf != null) {
                            for (CompletableFuture<ManagedBuffer> p : pf) {
                                p.completeExceptionally(e);
                            }
                        }
                    }
                }
            });
          } catch (Throwable t) {
            listReady.completeExceptionally(t);
          }
        });
        return listReady;
    }
    private ArrayList<CompletableFuture<ManagedBuffer>>
            fetchAdaptiveChunkPiecesFromPeer(
            FetchShuffleBlocks req, String host, int port, String routeLabel,
            int expectedChunks, String adaptTag, long taskId) {
        return awaitAdaptivePieceList(
            fetchAdaptiveChunkPiecesFromPeerAsync(
                req, host, port, routeLabel, expectedChunks, adaptTag, taskId),
            expectedChunks);
    }
    ArrayList<CompletableFuture<ManagedBuffer>> awaitAdaptivePieceList(
            CompletableFuture<ArrayList<CompletableFuture<ManagedBuffer>>> listReady,
            int expectedChunks) {
        try {
            if (RessBlockHandler.CHUNK_FUTURE_TIMEOUT_MS > 0) {
                return listReady.get(RessBlockHandler.CHUNK_FUTURE_TIMEOUT_MS, TimeUnit.MILLISECONDS);
            }
            return listReady.get();
        } catch (Throwable e) {
            Throwable cause = (e instanceof ExecutionException
                && e.getCause() != null) ? e.getCause() : e;
            listReady.completeExceptionally(cause);
            int nFail = Math.max(1, expectedChunks);
            ArrayList<CompletableFuture<ManagedBuffer>> failed = new ArrayList<>(nFail);
            for (int i = 0; i < nFail; i++) {
                CompletableFuture<ManagedBuffer> pf = new CompletableFuture<>();
                pf.completeExceptionally(cause);
                failed.add(pf);
            }
            return failed;
        }
    }
    /**
     * The handoff gather's path, STRIPED across
     * {@code spark.rapids.ress.peerStreamsPerFetch} parallel streams (FR-052).
     *
     * <p>This path registers ONCE for the whole source and then asks for its N chunks
     * concurrently -- but {@code OneForOneStreamManager} hands a stream's chunks out strictly in
     * order ({@code getChunk} throws "Received out-of-order chunk index" otherwise), so those N
     * requests are served one at a time down one channel. Measured serve-side {@code writeMs} for
     * successive 6.4 MiB chunks: 1, 7, 15, 30, 41 ms -- cumulative queueing, not per-chunk cost.
     * One stream therefore sustains ~3 Gbit/s while a single iperf3 flow does 27-31 and the NIC
     * sits at ~25% (45-52 of 200 Gb/s).
     *
     * <p>Concurrency ACROSS streams is unconstrained, so the map range is split into K contiguous
     * groups, each registered separately. K streamIds means K iterators on K pooled connections
     * (numConnectionsPerPeer already provides them), draining at once.
     *
     * <p>Order is preserved: groups are contiguous and their piece lists are concatenated in group
     * order, so the byte sequence is identical to the unstriped fetch. {@code expectedChunks} is
     * recomputed per group with the peer's own maps-per-chunk formula, so each sub-stream's
     * expectation matches what that peer will actually serve.
     */
    ArrayList<CompletableFuture<ManagedBuffer>>
            lookupSourceStreamingChunksFromPeerAsync(
            FetchShuffleBlocks req, String host, int port, String routeLabel,
            int expectedChunks) {
        return lookupSourceStreamingChunksFromPeerAsync(req, host, port, routeLabel,
            expectedChunks, -1L);
    }

    /** As above; {@code taskId} is the reduce task attempt the fetches serve (FetchGate
     *  admitted-first ordering), -1 when unknown. */
    ArrayList<CompletableFuture<ManagedBuffer>>
            lookupSourceStreamingChunksFromPeerAsync(
            FetchShuffleBlocks req, String host, int port, String routeLabel,
            int expectedChunks, long taskId) {
        final int nMaps = req.mapIds == null ? 0 : req.mapIds.length;
        final int want = RessBlockHandler.HANDOFF_PEER_STREAMS_PER_FETCH;
        final boolean splittable = want > 1 && nMaps > 1
            && req.reduceIds != null && req.reduceIds.length == nMaps;
        if (!splittable) {
            return fetchAdaptiveChunkPiecesFromPeer(
                req, host, port, routeLabel, expectedChunks, "streaming", taskId);
        }
        final int stripes = Math.min(want, nMaps);
        final int per = (nMaps + stripes - 1) / stripes;
        final ArrayList<CompletableFuture<ManagedBuffer>> all = new ArrayList<>();
        int groups = 0;
        for (int from = 0; from < nMaps; from += per) {
            final int to = Math.min(nMaps, from + per);
            final int m = to - from;
            FetchShuffleBlocks sub = new FetchShuffleBlocks(
                req.appId, req.execId, req.shuffleId,
                Arrays.copyOfRange(req.mapIds, from, to),
                Arrays.copyOfRange(req.reduceIds, from, to),
                req.batchFetchEnabled);
            // Same formula the caller uses, applied to THIS group's map count.
            int subExpected = (RessBlockHandler.HANDOFF_SERVE_MAPS_PER_CHUNK > 1 && m > 0)
                ? (m + RessBlockHandler.HANDOFF_SERVE_MAPS_PER_CHUNK - 1)
                    / RessBlockHandler.HANDOFF_SERVE_MAPS_PER_CHUNK
                : m;
            all.addAll(fetchAdaptiveChunkPiecesFromPeer(
                sub, host, port, routeLabel, subExpected, "streaming", taskId));
            groups++;
        }
        LOG.info(String.format(
            "[RESS_STRIPE] streaming want=%d maps=%d groups=%d pieces=%d",
            want, nMaps, groups, all.size()));
        return all;
    }
    private void logProxyFetchFailure(String routeLabel, String host, int port,
                                      FetchShuffleBlocks req, String where, Throwable error) {
        String msg = String.format(
            "[RESS_PROTO] proxy fetch failed route=%s target=%s:%d app=%s shuffle=%d "
                + "maps=%s reduces=%s %s error=%s",
            routeLabel, host, port, req.appId, req.shuffleId,
            Arrays.toString(req.mapIds), RessBlockHandler.formatReduceIds(req.reduceIds), where, error);
        if ("owner".equals(routeLabel) && isUnavailableLocalState(error)) {
            LOG.fine(msg);
        } else {
            LOG.warning(msg);
        }
    }
    private static boolean isNotReady(Throwable t) {
        Throwable cur = t; int depth = 0;
        while (cur != null && depth++ < 16) {
            String m = cur.getMessage();
            if (m != null && m.contains(NOT_READY_MARKER)) return true;
            cur = cur.getCause();
        }
        return false;
    }
    private void fetchChunkGatedWithRetry(TransportClient client, String host, int port,
                                          long taskId, long streamId, int c,
                                          long startNs, ChunkReceivedCallback finalCb) {
        long deadline = RessBlockHandler.CHUNK_FUTURE_TIMEOUT_MS;
        if (deadline > 0 && (System.nanoTime() - startNs) / 1_000_000L >= deadline) {
            finalCb.onFailure(c, new TimeoutException(
                "[RESS] gate-on-receive chunk not ready within " + deadline
                    + "ms stream=" + streamId + " chunk=" + c));
            return;
        }
        // [RESS_CHUNK] T110: split the ack-to-data gap, which is 86.3% of stream-establishment
        // cost. The peer has chunk 0 ready 1 ms after the request arrives, yet the client waits a
        // mean of 98.9 ms (median 12, p99 1157) to receive it. 12 MB in 1157 ms is 0.08 Gbit/s, so
        // it is not bandwidth -- it is queueing or scheduling, and the median being far below the
        // mean says the TAIL is the target. gateMs is time queued for byte-budget admission;
        // wireMs is dispatch to arrival.
        final long submitNs = System.nanoTime();
        final FetchGate.Permit permit = new FetchGate.Permit(taskId);
        fetchGate.submit(permit, () -> {
            final long dispatchNs = System.nanoTime();
            final AtomicBoolean rel =
                new AtomicBoolean(false);
            final AtomicLong relBytes =
                new AtomicLong(0L);
            final Runnable release = () -> { if (rel.compareAndSet(false, true))
                fetchGate.release(permit, relBytes.get()); };
            try {
                // Served chunks are looked up by (streamId, chunkIndex) on the serve side, not by
                // channel, so any pooled connection to the peer can carry this chunk.
                TransportClient via = client;
                if (STRIPE_CHUNKS) {
                    try {
                        TransportClient pooled = proxyClientFactory.createClient(host, port);
                        if (pooled != null && pooled.isActive()) via = pooled;
                    } catch (Exception e) {
                        if (e instanceof InterruptedException) Thread.currentThread().interrupt();
                    }
                }
                via.fetchChunk(streamId, c, new ChunkReceivedCallback() {
                    @Override public void onSuccess(int idx, ManagedBuffer buffer) {
                        // Record the real size before releasing: the gate charges an estimate on
                        // dispatch and folds actuals into the next estimate.
                        if (buffer != null) relBytes.set(buffer.size());
                        long arriveNs = System.nanoTime();
                        RessGauges.addFetchWire(buffer == null ? 0L : buffer.size(),
                            dispatchNs - submitNs, arriveNs - dispatchNs);
                        LOG.info(String.format(
                            "[RESS_CHUNK] stream=%d chunk=%d bytes=%d gateMs=%d wireMs=%d totalMs=%d",
                            streamId, idx, buffer == null ? -1L : buffer.size(),
                            (dispatchNs - submitNs) / 1_000_000L,
                            (arriveNs - dispatchNs) / 1_000_000L,
                            (arriveNs - submitNs) / 1_000_000L));
                        release.run();
                        finalCb.onSuccess(idx, buffer);
                    }
                    @Override public void onFailure(int idx, Throwable e) {
                        release.run();
                        if (isNotReady(e)) {
                            RessGauges.incFetchNotReadyRetry();
                            RessFutures.TIMEOUT_SCHEDULER.schedule(
                                () -> fetchChunkGatedWithRetry(client, host, port, taskId, streamId, c, startNs, finalCb),
                                GATE_RETRY_MS, TimeUnit.MILLISECONDS);
                        } else {
                            finalCb.onFailure(idx, e);
                        }
                    }
                });
            } catch (Throwable t) {
                release.run();
                finalCb.onFailure(c, t);
            }
        });
    }
    private static boolean isUnavailableLocalState(Throwable t) {
        Throwable cur = t;
        int depth = 0;
        while (cur != null && depth++ < 16) {
            String msg = cur.getMessage();
            if (msg != null
                    && (msg.contains("no map output state")
                        || msg.contains("pushed map output not ready")
                        || msg.contains("chunkRange neither comp-mem nor comp-disk nor raw-mem ready")
                        || msg.contains("serveRange returned null after waiter completed"))) {
                return true;
            }
            cur = cur.getCause();
        }
        return false;
    }
}
