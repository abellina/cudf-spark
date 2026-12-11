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

package com.nvidia.spark.rapids.ress;
import com.nvidia.spark.rapids.ress.serve.RessServeHandler;
import com.nvidia.spark.rapids.ress.serve.RessAsyncStreamRegistry;
import com.nvidia.spark.rapids.ress.serve.RessStreamManager;
import com.nvidia.spark.rapids.ress.store.RessFileManager;
import com.nvidia.spark.rapids.ress.handoff.RessFetchHandler;
import com.nvidia.spark.rapids.ress.handoff.RessFetchHandoffRegistry;
import com.nvidia.spark.rapids.ress.handoff.FetchGate;
import com.nvidia.spark.rapids.ress.handoff.RessPeerClients;
import com.nvidia.spark.rapids.ress.store.RessMapOutputStore;
import com.nvidia.spark.rapids.ress.store.RessMapOutputServe;
import com.nvidia.spark.rapids.ress.memory.HostMemoryByteBufAllocator;

import com.nvidia.spark.rapids.ress.metrics.RessGauges;
import com.nvidia.spark.rapids.ress.metrics.RessNvtx;

import com.nvidia.spark.rapids.ress.rpc.*;

import io.netty.channel.AdaptiveRecvByteBufAllocator;
import io.netty.channel.Channel;
import org.apache.spark.network.buffer.ManagedBuffer;
import org.apache.spark.network.client.RpcResponseCallback;
import org.apache.spark.network.client.TransportClient;
import org.apache.spark.network.TransportContext;
import org.apache.spark.network.sasl.SecretKeyHolder;
import org.apache.spark.network.server.OneForOneStreamManager;
import org.apache.spark.network.server.NoOpRpcHandler;
import org.apache.spark.network.server.RpcHandler;
import org.apache.spark.network.server.StreamManager;
import org.apache.spark.network.shuffle.protocol.BlockTransferMessage;
import org.apache.spark.network.shuffle.protocol.DiagnoseCorruption;
import org.apache.spark.network.shuffle.protocol.FetchShuffleBlocks;
import org.apache.spark.network.shuffle.protocol.FinalizeShuffleMerge;
import org.apache.spark.network.shuffle.protocol.GetLocalDirsForExecutors;
import org.apache.spark.network.shuffle.protocol.OpenBlocks;
import org.apache.spark.network.shuffle.protocol.RegisterExecutor;
import org.apache.spark.network.shuffle.protocol.RemoveBlocks;
import org.apache.spark.network.util.TransportConf;

import java.nio.ByteBuffer;
import java.util.Arrays;
import java.util.Collections;
import java.util.Iterator;
import java.util.Set;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.atomic.AtomicLong;
import java.util.logging.Logger;
import java.io.File;
import java.io.InputStream;
import java.net.URL;
import java.security.CodeSource;
import java.security.MessageDigest;
import io.netty.channel.ChannelPipeline;
import java.io.FileInputStream;
import java.lang.reflect.InvocationTargetException;
import java.lang.reflect.Method;
import java.util.concurrent.CompletionException;
import org.apache.spark.network.util.TransportFrameDecoder;

/**
 * RESS RPC handler: serve plane (FetchShuffleBlocks / OpenBlocks), ingest plane (OpenIpcPool /
 * IpcCopy / IpcRelease), executor registration, block removal, local dirs and merge finalize.
 * The serve plane uses Spark's standard fetch protocol, so reducers need no
 * changes: point spark.shuffle.service.{enabled,host,port} at RESS.
 */
public class RessBlockHandler extends RpcHandler {

    private static final Logger LOG = Logger.getLogger(RessBlockHandler.class.getName());
    /** Bound on a handoff wait for a peer chunk future (0 = unbounded). */
    public static final long CHUNK_FUTURE_TIMEOUT_MS =
        RessShuffleService.getConf().chunkFetchFutureTimeoutMs();
    static final Method REGISTER_STREAM_LAZY_METHOD =
        findRegisterStreamLazyMethod();

    private final RessMapOutputStore store;
    private final RessFileManager fileManager;
    private final RessMapOutputServe serve;
    private final RessStreamManager streamManager;
    private final ExecutorService fetchExecutor;
    final ExecutorService serveExecutor;
    private final AtomicLong rpcCount = new AtomicLong(0);
    final RessServeHandler serveHandler;
    final RessFetchHandler fetchHandler;
    final RessIngestHandler ingestHandler;
    /** Peer fetch clients; one factory per app when authentication is on. */
    private final RessPeerClients peerClients;

    /**
     * Per-app fetch channels. stopApplication calls
     * {@link OneForOneStreamManager#connectionTerminated} on each so registered streams release
     * their buffers without waiting for a dying executor's channel to close.
     */
    private final ConcurrentHashMap<String, Set<Channel>> appFetchChannels =
        new ConcurrentHashMap<>();

    /** Largest socket read on a proxy-fetch channel. Netty's default adaptive allocator stops at
     *  64 KiB; each read is one HostMemoryByteBuf allocation, and on a free-list miss that is a
     *  HostAlloc allocation under its monitor (sparkh f82/f83 jstack: up to 16 of 28 proxy-fetch
     *  event loops BLOCKED there at once). The adaptive allocator grows toward this only while
     *  reads fill their buffer, i.e. while the socket has data waiting. */
    static final int PROXY_RECV_MAX_BYTES = 1 << 20;

    /** Per-channel setup of a proxy-fetch client channel. */
    static void configureProxyClientChannel(Channel channel) {
        channel.config().setAllocator(HostMemoryByteBufAllocator.INSTANCE);
        channel.config().setRecvByteBufAllocator(
            new AdaptiveRecvByteBufAllocator(4096, 65536, PROXY_RECV_MAX_BYTES));
        // Disable Spark's 20 MiB frame consolidation on this host-pool-backed
        // client. Each consolidate() copies ~20 MiB into the capped RESS host
        // pool; under skew that exhausts it -> CpuRetryOOM -> spurious map-stage
        // recompute. Our stream decoder reads the composite sequentially, so it
        // never needs a contiguous frame (see RessFrameDecoders).
        ChannelPipeline p = channel.pipeline();
        if (p.get(TransportFrameDecoder.HANDLER_NAME) != null) {
            p.replace(
                TransportFrameDecoder.HANDLER_NAME,
                TransportFrameDecoder.HANDLER_NAME,
                RessFrameDecoders.noConsolidate());
        }
    }

    /**
     * @param secretHolder the apps' secrets when {@code spark.authenticate} is on, else null.
     *     Peer fetches then authenticate as the app whose blocks they fetch.
     */
    public RessBlockHandler(
            RessMapOutputStore store,
            RessFileManager fileManager,
            RessMapOutputServe serve,
            TransportConf transportConf,
            RessConf ressConf,
            RessNvtx nvtx,
            SecretKeyHolder secretHolder) {
        boolean nvtxOn = nvtx.enabled();
        LOG.info("[RESS] RessNvtx ENABLED=" + nvtxOn);
        LOG.info("[RESS] codeSource " + codeSourceDigest());
        this.store = store;
        this.fileManager = fileManager;
        this.serve = serve;
        // Serves Spark's fetch-to-disk StreamRequests for RESS streams, which a plain
        // OneForOneStreamManager does not know about.
        this.streamManager = new RessStreamManager();
        // Give the proxy-fetch CLIENT channels a host-backed ByteBufAllocator so Netty's socket
        // read + frame decode land peer shuffle bytes DIRECTLY into RMM HostMemoryBuffers, never
        // into Netty's global DIRECT arena (whose exhaustion -> OutOfDirectMemoryError failed job
        // 202). The bootstrap runs per-connection before any fetch response is read.
        this.peerClients = new RessPeerClients(transportConf,
            new TransportContext(transportConf, new NoOpRpcHandler(), true),
            (client, channel) -> configureProxyClientChannel(channel), secretHolder);
        ExecutorService serveExecutor = RessPools.newFixed(
            "serve", Math.max(1, ressConf.serveThreads()), "ress-serve-worker");
        // Handoff reader pools: fetch (peer source fetches), emit (one per active stream),
        // h2d (pinned-to-device copies) and handoff-stream (FetchAndDecode dispatch).
        this.fetchExecutor = RessPools.newFixed(
            "fetch", Math.max(1, ressConf.fetchThreads()), "ress-fetch-worker");
        ExecutorService emitExecutor = RessPools.newFixed(
            "emit", Math.max(2, ressConf.emitThreads()), "ress-emit-worker");
        ExecutorService h2dExecutor = RessPools.newFixed(
            "h2d", Math.max(1, ressConf.h2dThreads()), "ress-h2d-worker");
        // Bounds in-flight remote source fetches by bytes.
        FetchGate fetchGate = new FetchGate(
            this.fetchExecutor, ressConf.fetchWindowBytes(), ressConf.fetchChunkEstimateBytes(),
            ressConf.fetchPrefetchInFlightBytes());
        // Feature 003 US2: the aggregate-build completions run here now, not on their own pool.
        this.serveExecutor = serveExecutor;
        // IPC ingest pool (import, D2H, free, ack), separate from the store's compression pool
        // so compression backlog cannot block acks of new IPC copies.
        int ingestThreads = Math.max(1, ressConf.ipcIngestThreads());
        ExecutorService ipcIngestExecutor =
            RessPools.newFixed("ipc-ingest", ingestThreads, "ress-ipc-ingest");
        RessGauges.init();
        ExecutorService handoffStreamExecutor = RessPools.newFixed(
            "handoff-stream", Math.max(1, ressConf.handoffStreamThreads()), "ress-handoff-stream-gate");
        int handoffMaxConcurrentStreams = ressConf.handoffMaxConcurrentStreams();
        LOG.info(String.format(
            "[RESS_STREAM] streamGate=%s targetBatchBytes=%d",
            handoffMaxConcurrentStreams > 0
                ? ("maxConcurrentStreams=" + handoffMaxConcurrentStreams)
                : "disabled",
            ressConf.handoffTargetBatchBytes()));
        RessFetchHandoffRegistry handoffRegistry = new RessFetchHandoffRegistry(
            ressConf.handoffBatchTimeoutMs(), handoffMaxConcurrentStreams);
        this.fetchHandler = new RessFetchHandler(this, emitExecutor, h2dExecutor,
            handoffStreamExecutor, fetchGate, peerClients, handoffRegistry,
            ressConf.handoffEnabled());
        this.ingestHandler =
            new RessIngestHandler(this, store, ipcIngestExecutor, nvtx);
        this.serveHandler = new RessServeHandler(this, serve, store, serveExecutor, ressConf, nvtx);
    }

    private static String codeSourceDigest() {
        CodeSource codeSource = RessBlockHandler.class.getProtectionDomain().getCodeSource();
        URL location = codeSource == null ? null : codeSource.getLocation();
        String locationText = location == null ? "unknown" : location.toString();
        try {
            if (location != null && "file".equals(location.getProtocol())) {
                File file = new File(location.toURI());
                if (file.isFile()) {
                    return locationText + " md5=" + md5(file);
                }
            }
        } catch (Exception e) {
            return locationText + " md5=unavailable error=" + e;
        }
        return locationText + " md5=unavailable";
    }

    private static String md5(File file) throws Exception {
        MessageDigest digest = MessageDigest.getInstance("MD5");
        byte[] buf = new byte[1024 * 1024];
        try (InputStream in = new FileInputStream(file)) {
            int read;
            while ((read = in.read(buf)) >= 0) {
                if (read > 0) {
                    digest.update(buf, 0, read);
                }
            }
        }
        byte[] bytes = digest.digest();
        StringBuilder sb = new StringBuilder(bytes.length * 2);
        for (byte b : bytes) {
            sb.append(String.format("%02x", b & 0xff));
        }
        return sb.toString();
    }

    // ---- Receive ----

    /**
     * With authentication on, a connection authenticated as one app may act only for that app,
     * as in Spark's ExternalBlockHandler.checkAuth. No-op when the connection did not
     * authenticate (authentication off) or for an in-process call ({@code client} null).
     */
    public static void checkAuth(TransportClient client, String appId) {
        if (client != null && client.getClientId() != null
                && !client.getClientId().equals(appId)) {
            throw new SecurityException(String.format(
                "[RESS] client authenticated as %s is not authorized for app %s",
                client.getClientId(), appId));
        }
    }

    @Override
    public void receive(TransportClient client, ByteBuffer message, RpcResponseCallback callback) {
        rpcCount.incrementAndGet();
        try {
            receiveChecked(client, message, callback);
        } catch (SecurityException e) {
            LOG.warning(e.getMessage());
            callback.onFailure(e);
        }
    }

    private void receiveChecked(TransportClient client, ByteBuffer message,
                                RpcResponseCallback callback) {
        // Intercept RESS-custom type bytes before Spark's decoder (Spark only knows types 0–19).
        byte typeId = message.get(0);  // absolute read — does not advance position
        if (typeId == OpenIpcPoolRequest.TYPE_ID) {
            OpenIpcPoolRequest req = OpenIpcPoolRequest.decode(message.slice());
            checkAuth(client, req.appId);
            ingestHandler.handleOpenIpcPool(req, client, callback);
            return;
        } else if (typeId == IpcCopyRequest.TYPE_ID) {
            IpcCopyRequest req = IpcCopyRequest.decode(message.slice());
            checkAuth(client, req.appId);
            ingestHandler.handleIpcCopy(req, callback);
            return;
        } else if (typeId == IpcReleaseRequest.TYPE_ID) {
            IpcReleaseRequest req = IpcReleaseRequest.decode(message.slice());
            checkAuth(client, req.appId);
            ingestHandler.handleIpcRelease(req, callback);
            return;
        } else if (typeId == SealMapRequest.TYPE_ID) {
            SealMapRequest req = SealMapRequest.decode(message.slice());
            checkAuth(client, req.appId);
            ingestHandler.handleSealMap(req, callback);
            return;
        } else if (typeId == FetchAndDecodeRequest.TYPE_ID) {
            FetchAndDecodeRequest req = FetchAndDecodeRequest.decode(message.slice());
            checkAuth(client, req.appId);
            fetchHandler.handleFetchAndDecode(client, req, callback);
            return;
        } else if (typeId == AcceptIntoRequest.TYPE_ID) {
            AcceptIntoRequest req = AcceptIntoRequest.decode(message.slice());
            checkAuth(client, req.appId);
            fetchHandler.handleAcceptInto(client, req, callback);
            return;
        } else if (typeId == BatchAbort.TYPE_ID) {
            // BatchAbort and FetchNextChunk carry ids only; RessFetchHandler checks the app
            // of the stream or batch they name.
            fetchHandler.handleBatchAbort(client, BatchAbort.decode(message.slice()), callback);
            return;
        } else if (typeId == FetchNextChunk.TYPE_ID) {
            fetchHandler.handleFetchNextChunk(client, FetchNextChunk.decode(message.slice()), callback);
            return;
        }
        BlockTransferMessage msg = BlockTransferMessage.Decoder.fromByteBuffer(message);
        checkAuth(client, appIdOf(msg));

        if (msg instanceof FetchShuffleBlocks) {
            serveHandler.handleFetchShuffleBlocks((FetchShuffleBlocks) msg, client, callback);
        } else if (msg instanceof OpenBlocks) {
            // Classic protocol: OneForOneBlockFetcher sends OpenBlocks when ids are not all
            // "shuffle_" blocks, e.g. batch-fetch "shuffleBatch_..." ids from AQE-coalesced reads.
            // Convert and serve through the same path so chunk i -> blockIds[i] is unchanged.
            serveHandler.handleFetchShuffleBlocks(
                openBlocksToFetchShuffleBlocks((OpenBlocks) msg), client, callback);
        } else if (msg instanceof RegisterExecutor) {
            handleRegisterExecutor((RegisterExecutor) msg, client, callback);
        } else if (msg instanceof RemoveBlocks) {
            serveHandler.handleRemoveBlocks((RemoveBlocks) msg, callback);
        } else if (msg instanceof GetLocalDirsForExecutors) {
            serveHandler.handleGetLocalDirs((GetLocalDirsForExecutors) msg, callback);
        } else if (msg instanceof FinalizeShuffleMerge) {
            serveHandler.handleFinalizeShuffleMerge((FinalizeShuffleMerge) msg, callback);
        } else if (msg instanceof DiagnoseCorruption) {
            DiagnoseCorruption dc = (DiagnoseCorruption) msg;
            LOG.warning(String.format("[RESS] DiagnoseCorruption app=%s shuffle=%d map=%d reduce=%d — not supported",
                dc.appId, dc.shuffleId, dc.mapId, dc.reduceId));
            callback.onFailure(new UnsupportedOperationException("DiagnoseCorruption not supported by RESS"));
        } else {
            LOG.warning("[RESS] Unhandled message type: " + msg.getClass().getSimpleName());
            callback.onFailure(new UnsupportedOperationException(
                "Unsupported message type: " + msg.getClass().getSimpleName()));
        }
    }

    /** The app a Spark shuffle message is for, or null for a type RESS does not handle. */
    private static String appIdOf(BlockTransferMessage msg) {
        if (msg instanceof FetchShuffleBlocks) return ((FetchShuffleBlocks) msg).appId;
        if (msg instanceof OpenBlocks) return ((OpenBlocks) msg).appId;
        if (msg instanceof RegisterExecutor) return ((RegisterExecutor) msg).appId;
        if (msg instanceof RemoveBlocks) return ((RemoveBlocks) msg).appId;
        if (msg instanceof GetLocalDirsForExecutors) return ((GetLocalDirsForExecutors) msg).appId;
        if (msg instanceof FinalizeShuffleMerge) return ((FinalizeShuffleMerge) msg).appId;
        if (msg instanceof DiagnoseCorruption) return ((DiagnoseCorruption) msg).appId;
        return null;
    }

    /**
     * Convert {@link OpenBlocks} into the equivalent {@link FetchShuffleBlocks}, preserving block
     * order 1:1 so chunk index -> block index is unchanged. Accepts
     * "shuffleBatch_<shuffle>_<map>_<startReduce>_<endReduce>" or "shuffle_<shuffle>_<map>_<reduce>".
     */
    static FetchShuffleBlocks openBlocksToFetchShuffleBlocks(OpenBlocks ob) {
        String[] ids = ob.blockIds;
        if (ids == null || ids.length == 0) {
            throw new IllegalArgumentException("[RESS] OpenBlocks carried no block IDs");
        }
        boolean batch = ids[0].startsWith("shuffleBatch_");
        int shuffleId = -1;
        long[] mapIds = new long[ids.length];
        int[][] reduceIds = new int[ids.length][];
        for (int i = 0; i < ids.length; i++) {
            String id = ids[i];
            String[] p = id.split("_");
            // shuffle_<s>_<m>_<r> or shuffleBatch_<s>_<m>_<start>_<end>
            if (batch ? p.length != 5 || !"shuffleBatch".equals(p[0])
                      : p.length != 4 || !"shuffle".equals(p[0])) {
                throw new IllegalArgumentException("[RESS] unexpected block id: " + id);
            }
            int sh = Integer.parseInt(p[1]);
            mapIds[i] = Long.parseLong(p[2]);
            reduceIds[i] = batch
                ? new int[] { Integer.parseInt(p[3]), Integer.parseInt(p[4]) }
                : new int[] { Integer.parseInt(p[3]) };
            if (shuffleId < 0) {
                shuffleId = sh;
            } else if (shuffleId != sh) {
                throw new IllegalArgumentException(
                    "[RESS] OpenBlocks spans multiple shuffles: " + shuffleId + " and " + sh);
            }
        }
        return new FetchShuffleBlocks(ob.appId, ob.execId, shuffleId, mapIds, reduceIds, batch);
    }

    private void handleRegisterExecutor(
            RegisterExecutor reg, TransportClient client, RpcResponseCallback callback) {
        // Record the executor's DiskBlockManager dirs; RESS writes its map output there at the
        // paths Spark would use (see RessFileManager).
        int reportedDirs = 0;
        if (reg.executorInfo != null && reg.executorInfo.localDirs != null) {
            fileManager.registerExecutorDirs(reg.appId, reg.execId, reg.executorInfo.localDirs,
                reg.executorInfo.subDirsPerLocalDir);
            reportedDirs = reg.executorInfo.localDirs.length;
        }
        LOG.info(String.format("[RESS] RegisterExecutor app=%s exec=%s reportedDirs=%d",
            reg.appId, reg.execId, reportedDirs));
        callback.onSuccess(ByteBuffer.allocate(0));
    }

    /** Monotonic correlation id for the handoff path. Lets us follow one
     *  reducer's FetchAndDecode request through every step on every thread. */
    public static final AtomicLong HANDOFF_RID =
        new AtomicLong();
    // K-maps-per-served-chunk. The reduce fetch is round-trip-latency bound (serve+GPU idle,
    // netty parked in epollWait): the streaming peer fetch issues one fetchChunk per map
    // (~2.9KB each). Grouping K consecutive maps into one zero-copy aggregate chunk
    // (MultiTierManagedBuffer composite of the group's body chunks -- gathered by the kernel, no
    // H2H copy) cuts fetchChunk round-trips ~K-fold. Default 1 = one chunk per map (unchanged).
    // Peer serve and local fetcher both read this so they agree on the chunk count.
    public static final int HANDOFF_SERVE_MAPS_PER_CHUNK = Math.max(1, RessShuffleService.getConf().serveMapsPerChunk());
    // Byte target for byte-driven serve-chunk coalescing (0 = off). See RessConf.serveTargetChunkBytes.
    public static final long HANDOFF_SERVE_TARGET_CHUNK_BYTES = RessShuffleService.getConf().serveTargetChunkBytes();
    // Parallel peer streams per logical source fetch (FR-052). See RessConf.peerStreamsPerFetch.
    public static final int HANDOFF_PEER_STREAMS_PER_FETCH =
        Math.max(1, RessShuffleService.getConf().peerStreamsPerFetch());
    // Classic block-fetch reader: serve headerless zstd-compressed kudo blocks, compressed-tier only.
    public static final boolean HANDOFF_READER_DEFAULT_API = RessShuffleService.getConf().readerDefaultApi();

    // FRAME-SPLIT threshold. Spark TransportFrameDecoder.MAX_FRAME_SIZE = Integer.MAX_VALUE
    // (2GiB) is a HARD, non-configurable cap: one ChunkFetchSuccess frame cannot exceed it.
    // Extreme map-level skew can make a single map's compressed output for one reduce
    // partition ~1.85-2.4GiB, which as a single served chunk overflows the frame and fails
    // the job. When a per-map BATCH chunk's estimated on-wire size exceeds this threshold,
    // the serve splits it into multiple block-aligned chunks (each <= this), and numChunks
    // reflects the split. Kept safely under 2GiB (default ~1.94GiB).
    public static final long SERVE_MAX_CHUNK_BYTES =
        RessShuffleService.getConf().serveMaxChunkBytes();




    /** Phase 1 against locally-owned state (writer-local map output, or data
     *  push deposited into this NM's compressedMemSlots).
     *
     *  <p>Uses the same {@code getAggregateBlockDataAsync} primitive the
     *  existing {@code handleFetchShuffleBlocks} path uses — it already does
     *  async waiting on partition-range readiness via
     *  {@code registerRangeWaiter}, so we don't have to
     *  reinvent peek-retry-loop semantics. Result is a wire-format
     *  ManagedBuffer which the stream decoder converts into pinned host
     *  chunks — exactly the same decode path the proxy fetch uses. */

    /** Phase 1 against a peer NM via the existing proxy fetch. The peer serves
     *  the entire request as one ManagedBuffer in RESS wire format ([algo:1B]
     *  [rawLen:8B BE][compLen:8B BE][payload])* which the stream decoder then
     *  decompresses into pinned host chunks.
     *
     *  <p>We do <em>not</em> peek raw bytes locally — only the peer knows. The
     *  peer's own handleFetchShuffleBlocks does the wait-for-state retry
     *  semantics before
     *  returning, so by the time the wire buffer arrives the data is ready. */
    /** Phase 4: one reducer request can name blocks from multiple source NMs.
     *  The local RESS server groups those tuples by source, fetches each source
     *  aggregate internally, and feeds one logical stream to the decoder. */


    /** Future-returning, frame-split-aware source aggregate fetch. The
     *  SOURCE route serves one map's whole reduce range as ONE aggregate chunk on the peer; for
     *  extreme skew that chunk is >2GiB and overflows Spark's frame limit. The serving peer now
     *  SPLITS such a chunk into N block-aligned pieces (numChunks=N); the returned future
     *  completes with N SEPARATE source pieces (each <= 2GiB). Returning a FUTURE (not blocking)
     *  lets the caller fire every per-map register concurrently and await once. NON-SOURCE routes
     *  keep the existing single-future behavior wrapped in an already-complete singleton list. */


    /** Shared phase-1 completion: given a wire-format ManagedBuffer (from
     *  either the local aggregate-fetch path or the cross-NM proxy fetch),
     *  register a handoff batch, decode the wire into a single pinned host
     *  buffer, mark the batch READY, and reply BatchReady. Both source labels
     *  use this same code so the decode + lifecycle is identical.
     *
     *  <p>Acquires the NM-wide {@code inFlightGate} (strict 1-at-a-time)
     *  AFTER the fetch buffer has arrived. The gate is released by the
     *  batch's terminal transition (complete / abort / abandon /
     *  abortChannel / removeApp) inside the registry. */


    /** Sum raw (uncompressed) bytes across all (map, range) tuples in the request
     *  without touching the data. Returns -1 if any map's state isn't ready yet
     *  (no finalBatchIndex or a batch is missing its raw-length metadata).
     *
     *  <p>Replaces the previous {@code estimateFetchAndDecodeBytes} which fully
     *  fetched each block just to take its compressed size — wrong twice over
     *  (compressed != raw size needed for device alloc; and the per-block fetch
     *  duplicates work the actual Phase B path must do again). */


    /** Local aggregate fetch for the handoff reader; completes on the serve pool. */
    public CompletableFuture<ManagedBuffer> getLocalAggregateBlockDataAsync(
            String appId, int shuffleId, long[] mapIds, int[][] reduceIds,
            boolean batchFetchEnabled) {
        return serve.getAggregateBlockDataAsync(
            appId, shuffleId, mapIds, reduceIds, batchFetchEnabled, serveExecutor);
    }

    public long peekRangeRawBytes(String appId, int shuffleId, long mapId,
                                  int startReduceId, int endReduceId) {
        return serve.peekRangeRawBytes(appId, shuffleId, mapId, startReduceId, endReduceId);
    }

    public CompletableFuture<ImportedIpcPool> getIpcPoolFuture(String key) {
        return ingestHandler.getIpcPoolFuture(key);
    }

    public Integer getIpcDevice(String key) {
        return ingestHandler.getIpcDevice(key);
    }

    private void cleanupHandoffForApp(String appId) {
        fetchHandler.handoffRemoveApp(appId);
    }
    /**
     * Channel closed: clear abandoned async streams so their buffers and pageable memory are
     * freed. Imported peer mempools are kept until stopApplication.
     */
    @Override
    public void channelInactive(TransportClient client) {
        Channel ch = client.getChannel();
        if (ch != null) {
            int aborted = fetchHandler.handoffAbortChannel(ch);
            if (aborted > 0) {
                LOG.fine(String.format(
                    "[RESS_HANDOFF] channelInactive aborted %d batch(es)", aborted));
            }
            int removed = RessAsyncStreamRegistry.channelClosed(ch);
            if (removed > 0) {
                LOG.fine(String.format(
                    "[RESS] channelInactive cleared %d abandoned streams", removed));
            }
        }
    }

    /**
     * stopContainer hook: destroy the imported peer mempool of the executor in
     * {@code containerId}, so a removed executor's GPU memory is released while its app runs.
     */
    public boolean destroyPeerPoolForContainer(String appId, String containerId) {
        return ingestHandler.destroyIpcPoolForContainer(appId, containerId);
    }

    /**
     * stopApplication hook: destroy every imported peer mempool of {@code appId} (a live import
     * keeps the executor's GPU memory allocated after it dies) and release the app's fetch
     * streams.
     */
    public void destroyPeerPoolsForApp(String appId) {
        int destroyed = ingestHandler.destroyIpcPoolsForApp(appId);
        cleanupHandoffForApp(appId);
        peerClients.removeApp(appId);
        // Release streams of this app's fetch channels now rather than when the channels close.
        Set<Channel> chans = appFetchChannels.remove(appId);
        int streamsCleared = 0;
        int asyncStreamsCleared = 0;
        if (chans != null) {
            for (Channel ch : chans) {
                try {
                    streamManager.connectionTerminated(ch);
                    streamsCleared++;
                } catch (Throwable t) {
                    LOG.warning(String.format(
                        "[RESS] stopApplication connectionTerminated failed app=%s: %s",
                        appId, t.getMessage()));
                }
                // Clean the async stream registry now too; channelInactive will no-op later.
                asyncStreamsCleared += RessAsyncStreamRegistry.channelClosed(ch);
            }
        }
        LOG.info(String.format(
            "[RESS] stopApplication app=%s scheduled-destroy=%d "
                + "fetch-channels-released=%d async-streams-cleared=%d",
            appId, destroyed, streamsCleared, asyncStreamsCleared));
    }

    // ---- Serve-plane state forwarders ----

    /** Track a fetch channel under its app so stopApplication can release leftover streams. */
    public void trackAppFetchChannel(String appId, Channel channel) {
        appFetchChannels.computeIfAbsent(appId,
            k -> Collections.newSetFromMap(new ConcurrentHashMap<>())).add(channel);
    }

    /** Register a lazily-cleaned stream of {@code appId}'s blocks with the stream manager
     *  (reflective fast path). With authentication on, only a connection authenticated as
     *  {@code appId} may fetch its chunks. */
    public long registerLazyStream(String appId, Iterator<ManagedBuffer> iter, Channel fetchChan) {
        if (REGISTER_STREAM_LAZY_METHOD == null) {
            return streamManager.registerStream(appId, iter, fetchChan);
        }
        try {
            return (Long) REGISTER_STREAM_LAZY_METHOD.invoke(
                streamManager, appId, iter, fetchChan, Boolean.TRUE);
        } catch (InvocationTargetException e) {
            Throwable cause = e.getCause();
            if (cause instanceof RuntimeException) {
                throw (RuntimeException) cause;
            }
            if (cause instanceof Error) {
                throw (Error) cause;
            }
            throw new RuntimeException("registerStream lazy cleanup failed", cause);
        } catch (IllegalAccessException e) {
            throw new RuntimeException("registerStream lazy cleanup is not accessible", e);
        }
    }

    public static Throwable rootCause(Throwable t) {
        Throwable cur = t;
        while ((cur instanceof CompletionException
                || cur instanceof ExecutionException)
                && cur.getCause() != null) {
            cur = cur.getCause();
        }
        return cur;
    }

    private static Method findRegisterStreamLazyMethod() {
        try {
            return OneForOneStreamManager.class.getMethod(
                "registerStream", String.class, Iterator.class, Channel.class, Boolean.TYPE);
        } catch (NoSuchMethodException e) {
            return null;
        }
    }

    public static String formatReduceIds(int[][] reduceIds) {
        if (reduceIds == null) {
            return "null";
        }
        StringBuilder sb = new StringBuilder("[");
        for (int i = 0; i < reduceIds.length; i++) {
            if (i > 0) {
                sb.append(',');
            }
            sb.append(Arrays.toString(reduceIds[i]));
        }
        return sb.append(']').toString();
    }

    @Override
    public StreamManager getStreamManager() {
        return streamManager;
    }

    public long getRpcCount() { return rpcCount.get(); }

    String handoffSnapshot() {
        return fetchHandler.handoffSnapshot();
    }

    public void close() {
        try { fetchHandler.close(); } catch (Throwable ignored) {}
        fetchExecutor.shutdownNow();
        try { serveHandler.close(); } catch (Throwable ignored) {}
        try { ingestHandler.close(); } catch (Throwable ignored) {}
    }

    void directRemoveBlocks(RemoveBlocks req, RpcResponseCallback callback) {
        serveHandler.handleRemoveBlocks(req, callback);
    }

    void directFetchAndDecode(FetchAndDecodeRequest req, RpcResponseCallback callback) {
        fetchHandler.handleFetchAndDecode(null, req, callback);
    }

    void directFetchNextChunk(FetchNextChunk req, RpcResponseCallback callback) {
        fetchHandler.handleFetchNextChunk(null, req, callback);
    }

    void directBatchAbort(BatchAbort req, RpcResponseCallback callback) {
        fetchHandler.handleBatchAbort(null, req, callback);
    }

    void directIpcCopy(IpcCopyRequest req, long devicePtr, int cudaDeviceId,
                       RpcResponseCallback callback) {
        ingestHandler.handleIpcCopy(req, callback, devicePtr, cudaDeviceId, true);
    }

    void directAcceptInto(AcceptIntoRequest req, long devicePtr, int cudaDeviceId,
                          RpcResponseCallback callback) {
        fetchHandler.handleAcceptInto(req, callback, devicePtr, cudaDeviceId, true);
    }

}

