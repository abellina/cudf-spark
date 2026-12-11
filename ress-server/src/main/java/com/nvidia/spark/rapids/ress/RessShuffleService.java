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

import com.nvidia.spark.rapids.ress.codec.RessCodec;
import com.nvidia.spark.rapids.ress.codec.RessCompressor;
import com.nvidia.spark.rapids.ress.metrics.RessCompressionStats;
import com.nvidia.spark.rapids.ress.metrics.RessNvtx;
import com.nvidia.spark.rapids.ress.store.CompressedBlockCache;
import com.nvidia.spark.rapids.ress.store.IngestBudget;
import com.nvidia.spark.rapids.ress.store.RessPartitionGroupedCompressor;
import com.nvidia.spark.rapids.ress.store.RessDiskSink;
import com.nvidia.spark.rapids.ress.store.RessFileManager;
import com.nvidia.spark.rapids.ress.store.RessMapOutputServe;
import com.nvidia.spark.rapids.ress.store.RessMapOutputStore;

import com.nvidia.spark.rapids.ress.metrics.RessMetrics;

import org.apache.spark.network.TransportContext;
import org.apache.spark.network.crypto.AuthServerBootstrap;
import org.apache.spark.network.sasl.SecretKeyHolder;
import org.apache.spark.network.sasl.ShuffleSecretManager;
import org.apache.spark.network.server.RpcHandler;
import org.apache.spark.network.server.TransportServer;
import org.apache.spark.network.server.TransportServerBootstrap;
import org.apache.spark.network.util.MapConfigProvider;
import org.apache.spark.network.util.TransportConf;

import java.io.IOException;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.logging.Level;
import java.util.logging.Logger;
import ai.rapids.cudf.PinnedMemoryPool;
import com.nvidia.spark.rapids.ress.metrics.RessGauges;
import io.netty.buffer.PoolArenaMetric;
import io.netty.buffer.PooledByteBufAllocator;
import java.util.concurrent.Executors;
import java.util.concurrent.ScheduledExecutorService;
import java.util.concurrent.TimeUnit;
import java.util.TreeMap;
import java.util.function.ToLongFunction;

/**
 * RESS shuffle service. Executors hand map output to RESS over CUDA IPC (OpenIpcPool /
 * IpcCopy); RESS compresses it, keeps it in memory and drains it to disk; reducers fetch via
 * the standard FetchShuffleBlocks protocol.
 */
public class RessShuffleService {

    private static final Logger LOG = Logger.getLogger(RessShuffleService.class.getName());

    /** Root of the RESS server java.util.logging tree; every server logger inherits from it. */
    private static final String RESS_LOGGER_ROOT = "com.nvidia.spark.rapids.ress";

    /** Apply {@code spark.rapids.ress.debug.verboseLogging} as a level on the RESS logger root.
     *  Level 0 sets WARNING, not OFF, so pinned-pool fallback and raw-admission warnings still
     *  surface. Server only: sql-plugin logs go through log4j. */
    private static void applyVerboseLoggingLevel(RessConf conf) {
        int level = conf == null ? 2 : conf.verboseLoggingLevel();
        java.util.logging.Level julLevel =
            level <= 0 ? java.util.logging.Level.WARNING : java.util.logging.Level.INFO;
        java.util.logging.Logger root = java.util.logging.Logger.getLogger(RESS_LOGGER_ROOT);
        root.setLevel(julLevel);
        // A handler at a coarser level would veto records the logger allows.
        for (java.util.logging.Handler h : root.getHandlers()) {
            h.setLevel(julLevel);
        }
        if (level > 0) {
            LOG.info(String.format(
                "[RESS_CONF] verboseLogging=%d (0=quiet/WARNING, 1=normal+ACCT, 2=+mem snapshot "
                    + "and shuffle table); RESS server loggers set to %s",
                level, julLevel));
        }
    }

    /** Built in {@link #start} and passed to every component it constructs. */
    private RessConf ressConf;

    /** The started service's conf, for the handoff reader classes that read startup-only
     *  settings into static fields. Set by {@link #start}. */
    private static volatile RessConf CONF;

    public static RessConf getConf() {
        RessConf c = CONF;
        if (c == null) {
            throw new IllegalStateException(
                "RessConf accessed before RessShuffleService.start() initialized it");
        }
        return c;
    }

    /** The started service's conf, or null before {@link #start} (e.g. a handler unit test). */
    public static RessConf confOrNull() {
        return CONF;
    }

    /** Publish a RessConf without starting the service. For tests only. */
    public static void initConfForTests(Map<String, String> conf) {
        CONF = new RessConf(conf);
    }
    private TransportServer server;
    private RessBlockHandler activeHandler;

    /** App secrets YARN hands the aux service at initializeApplication. Non-null only when
     *  {@code spark.authenticate} is on and no secret holder was passed to {@link #start}. */
    private volatile ShuffleSecretManager secretManager;
    private RessMapOutputStore store;
    private RessFileManager fileManager;
    private RessMapOutputServe serve;
    private volatile long configuredPinnedPoolSize;
    /** Read by the [RESS] mem snapshot: raw bytes held until compress-done, and pinned slabs. */
    private volatile IngestBudget ingestBudget;
    private volatile RessPartitionGroupedCompressor groupedCompressor;
    private volatile CompressedBlockCache blockCache;
    private volatile RessDiskSink diskSink;

    /** Log the transport settings Spark resolved, read back off {@link TransportConf} (including
     *  Spark defaults RESS never sets), under one [RESS_TRANSPORT] tag. */
    private static void reportEffectiveTransportConfig(TransportConf tc) {
        try {
            LOG.info(String.format(
                "[RESS_TRANSPORT] mode=%s connsPerPeer=%d clientThreads=%d serverThreads=%d "
                    + "recvBuf=%d sendBuf=%d",
                tc.ioMode(), tc.numConnectionsPerPeer(), tc.clientThreads(), tc.serverThreads(),
                tc.receiveBuf(), tc.sendBuf()));
        } catch (Throwable t) {
            // Reporting must never be able to prevent the service starting.
            LOG.warning("[RESS_TRANSPORT] unavailable: " + t);
        }
    }

    /** Start the service on {@code port} (0 = OS-assigned) with {@code conf} (spark.* keys). The
     *  service owns the pageable pool and shuts it down at {@link #stop}: the NodeManager's
     *  auxiliary service. */
    public void start(Map<String, String> conf, int port) throws IOException {
        start(conf, port, true);
    }

    /** As {@link #start(Map, int)}. {@code ownsPageablePool} is false in local mode, where the
     *  service runs in the executor and leaves the pageable pool to the executor's process. */
    public void start(Map<String, String> conf, int port, boolean ownsPageablePool)
            throws IOException {
        start(conf, port, ownsPageablePool, null);
    }

    /**
     * As {@link #start(Map, int, boolean)}. With {@code spark.authenticate} on, every connection
     * must pass Spark's RPC authentication before RESS sees a message, and a message is served
     * only for the app the connection authenticated as.
     *
     * @param secretHolder the app's secrets in local mode (the executor's SecurityManager).
     *     Null in the NodeManager, where the secrets arrive through {@link #registerAppSecret}.
     */
    public void start(Map<String, String> conf, int port, boolean ownsPageablePool,
                      SecretKeyHolder secretHolder) throws IOException {
        // RessChunkFetchHandler replaces the chunk-fetch handler Spark installs only when
        // chunkFetchHandlerThreadsPercent > 0; inject it before TransportConf reads the map.
        conf = new HashMap<>(conf);
        if (!conf.containsKey("spark.shuffle.server.chunkFetchHandlerThreadsPercent")) {
            conf.put("spark.shuffle.server.chunkFetchHandlerThreadsPercent", "100");
        }
        if (Integer.parseInt(
                conf.get("spark.shuffle.server.chunkFetchHandlerThreadsPercent").trim()) <= 0) {
            throw new IllegalArgumentException(
                "[RESS] spark.shuffle.server.chunkFetchHandlerThreadsPercent must be > 0");
        }
        ressConf = new RessConf(conf);
        CONF = ressConf;
        RessThreadAffinity.start(ressConf.codecDecompressCpus(), ressConf.codecCompressCpus(),
            ressConf.codecCompressNice());
        // Set the log level before anything else logs.
        applyVerboseLoggingLevel(ressConf);
        // Transport settings (spark.shuffle.io.*) are not set here; whoever launches the service
        // supplies them. See ress-server/RESS_ARCHITECTURE.md.
        TransportConf transportConf =
            new TransportConf("shuffle", new MapConfigProvider(conf));
        reportEffectiveTransportConfig(transportConf);

        long pinnedPoolSize = ressConf.pinnedPoolSize();
        fileManager = new RessFileManager();
        RessNvtx nvtx = new RessNvtx(ressConf.nvtxEnabled());

        // The store and its parts, built and closed by this service.
        blockCache = new CompressedBlockCache(ressConf, ownsPageablePool);
        diskSink = new RessDiskSink(ressConf.diskSinkThreads(), nvtx,
            ressConf.diskFutureAtime(), ressConf.diskSinkPerFileQueue(),
            ressConf.diskSinkDirectIO(), ressConf.diskSinkDirectIOZeroCopy());
        RessCompressor compressor = new RessCompressor(
            RessCodec.fromConf(ressConf), ressConf.ipcCompressFrameBytes());
        RessCompressionStats compressionStats =
            new RessCompressionStats(ressConf.compressLogMs());
        groupedCompressor = new RessPartitionGroupedCompressor(blockCache, compressor, ressConf);

        // Byte cap on in-flight ingest D2H host staging; defaults to the pinned pool size. A
        // batch larger than the cap is admitted alone (see IngestBudget).
        long ingestBudgetBytes = ressConf.ingestBudgetBytes();
        if (ingestBudgetBytes > pinnedPoolSize) {
            LOG.warning(String.format(
                "[RESS] ingest budget %dMiB exceeds pinned pool %dMiB: ingest borrows are "
                    + "preferPinned allocations from that arena, so the excess is served from "
                    + "pageable host memory the pinned pool does not account for",
                ingestBudgetBytes >> 20, pinnedPoolSize >> 20));
        }
        ingestBudget = new IngestBudget(ingestBudgetBytes);
        store = new RessMapOutputStore(fileManager, blockCache, groupedCompressor, diskSink,
            ingestBudget, compressionStats, ressConf);

        RessGauges.setPageableGauges(store::getPageableCompressedLiveBytes,
            store::getPageableCompressedPoolBytes);

        // Built after the store: reads the pageable pool size the block cache initializes.
        serve = new RessMapOutputServe(store, ressConf, nvtx);

        // IngestBudget borrows the IPC D2H landing buffers from this pool (preferPinned).
        configuredPinnedPoolSize = pinnedPoolSize;
        if (!PinnedMemoryPool.isInitialized()) {
            PinnedMemoryPool.initialize(pinnedPoolSize);
        }


        SecretKeyHolder authHolder = null;
        List<TransportServerBootstrap> serverBootstraps = new ArrayList<>();
        if (ressConf.authenticate()) {
            if (secretHolder != null) {
                authHolder = secretHolder;
            } else {
                secretManager = new ShuffleSecretManager();
                authHolder = secretManager;
            }
            serverBootstraps.add(new AuthServerBootstrap(transportConf, authHolder));
        }
        LOG.info("[RESS] authentication " + (authHolder != null ? "enabled" : "disabled"));

        activeHandler = new RessBlockHandler(
            store, fileManager, serve, transportConf, ressConf, nvtx, authHolder);
        LOG.info(String.format(
            "[RESS] Starting, pinned=%d", pinnedPoolSize));

        TransportContext context =
            new RessTransportContext(transportConf, activeHandler, true, nvtx);
        server = context.createServer(port, serverBootstraps);
        LOG.info("[RESS] Started on port " + server.getPort());

        startMemoryLogger();
    }

    /** The single scheduler for periodic diagnostics. */
    private ScheduledExecutorService shuffleLogger;

    private void startMemoryLogger() {
        shuffleLogger = RessPools.newScheduled("shuffleLogger", "ress-shuffle-logger");

        if (ressConf != null && ressConf.verboseLoggingLevel() >= 2) {
            shuffleLogger.scheduleAtFixedRate(this::logMemSnapshot, 2, 2, TimeUnit.SECONDS);
            shuffleLogger.scheduleAtFixedRate(this::logShuffleTable, 1, 1, TimeUnit.SECONDS);
        }

        // [RESS_ACCT] is always scheduled: it is the stall inventory. verboseLogging=0 silences it
        // only through the logger level, so raising the level at runtime restores it.
        shuffleLogger.scheduleAtFixedRate(this::logAccounting, 5, 5, TimeUnit.SECONDS);
    }

    /** Log one line per live shuffleId with compressed-mem and disk residency. */
    private void logShuffleTable() {
        try {
            if (store == null) return;
            TreeMap<Integer, long[]> per = store.snapshotPerShuffleBytes();
            if (per.isEmpty()) return;
            StringBuilder sb = new StringBuilder(128 + per.size() * 80);
            sb.append("[RESS] shuffles n=").append(per.size())
              .append(" (shuffleId, #entries, compMemMiB, diskMiB, totalMiB)");
            for (Map.Entry<Integer, long[]> e : per.entrySet()) {
                long[] v = e.getValue();
                sb.append('\n')
                  .append(String.format(
                      "  sId=%-5d #=%-5d compMem=%6dMiB disk=%6dMiB total=%6dMiB",
                      e.getKey(), v[2], v[0] >> 20, v[1] >> 20, (v[0] + v[1]) >> 20));
            }
            LOG.info(sb.toString());
        } catch (Throwable t) {
            LOG.warning("[RESS] shuffle table failed: " + t.getMessage());
        }
    }

    /** Always-on: pool saturation, pinned used/max, imported device bytes, ingest waiters. */
    private void logAccounting() {
        try {
            // TODO: PinnedMemoryPool.getAllocatedSize is not in cudf; -1 until it is.
            long pinUsedMiB = -1L; // PinnedMemoryPool.getAllocatedSize() >> 20;
            long pinMaxMiB = PinnedMemoryPool.getTotalPoolSizeBytes() >> 20;
            String handoffLive = activeHandler instanceof RessBlockHandler
                ? ((RessBlockHandler) activeHandler).handoffSnapshot()
                : "handoffLive=[disabled]";
            LOG.info(String.format(
                "[RESS_ACCT] %s pinned=%d/%dMiB "
                    + "importedDev=%d/%dMiBpeak "
                    + "ingestWaiters=%d %s",
                RessPools.snapshot(), pinUsedMiB, pinMaxMiB,
                // Device memory held by imported peer IPC pointers, current and peak.
                RessGauges.importedDeviceBytes() >> 20,
                RessGauges.importedDeviceBytesPeak() >> 20,
                RessGauges.ingestWaiters(),
                // Reduce budget state, registered by the handoff reader.
                RessGauges.fetchBudgetReport()));
        } catch (Throwable t) {
            LOG.warning("[RESS_ACCT] failed: " + t.getMessage());
        }
    }

    /** {@code store} is null until {@link #start} initializes it; returns 0 in that case. */
    private static long storeLong(RessMapOutputStore s,
                                  ToLongFunction<RessMapOutputStore> get) {
        return s == null ? 0L : get.applyAsLong(s);
    }

    private void logMemSnapshot() {
        try {
            // Netty pooled direct bytes in use. Compressed blocks are not Netty buffers.
            long nettyPinnedDirect = 0L;
            for (PoolArenaMetric a : PooledByteBufAllocator.DEFAULT.metric().directArenas()) {
                nettyPinnedDirect += a.numActiveBytes();
            }
            long maxNettyPinned = RessMetrics.observeNettyPinnedDirect(nettyPinnedDirect);

            RessMetrics.Snapshot s = RessMetrics.snapshot();
            // TODO: PinnedMemoryPool.getAllocatedSize/getMaxAllocatedSize are not in cudf;
            // -1 until they are.
            LOG.info(String.format(
                "[RESS] mem ressPinned=usage:%dMiB peak:%dMiB configured:%dMiB poolMax:%dMiB " +
                "pageableCompressed=usage:%dMiB peak:%dMiB limit:%dMiB " +
                "drainPending=%dMiB ingestHeld=%dMiB " +
                "compressInFlight=%d compressQueued=%d " +
                "nettyPinned=%d/%dMiB(cur/max) " +
                "tier=[mem:%d/%dMiB disk:%d/%dMiB raw:%d/%dMiB]",
                -1L, // PinnedMemoryPool.getAllocatedSize() >> 20,
                -1L, // PinnedMemoryPool.getMaxAllocatedSize() >> 20,
                configuredPinnedPoolSize >> 20,
                PinnedMemoryPool.getTotalPoolSizeBytes() >> 20,
                storeLong(store, RessMapOutputStore::getPageableCompressedLiveBytes) >> 20,
                storeLong(store, RessMapOutputStore::getPageableCompressedPeakBytes) >> 20,
                storeLong(store, RessMapOutputStore::getPageableCompressedPoolBytes) >> 20,
                RessMetrics.pendingDrainBytes() >> 20,
                ingestBudget == null ? 0L : ingestBudget.usedBytes() >> 20,
                groupedCompressor == null ? 0 : groupedCompressor.compressInFlight(),
                groupedCompressor == null ? 0 : groupedCompressor.compressQueued(),
                nettyPinnedDirect >> 20,
                maxNettyPinned >> 20,
                s.tierMemHits,
                s.tierMemBytes >> 20,
                s.tierDiskHits,
                s.tierDiskBytes >> 20,
                s.tierRawHits,
                s.tierRawBytes >> 20));
        } catch (Throwable t) {
            LOG.log(Level.WARNING, "[RESS] mem snapshot failed", t);
        }
    }

    /** Record an executor's local dirs. Local mode only: in YARN mode the dirs arrive in
     *  Spark's RegisterExecutor (see RessBlockHandler). */
    public void registerExecutorDirs(String appId, String execId, String[] dirs) {
        fileManager.registerExecutorDirs(appId, execId, dirs, ressConf.diskStoreSubDirectories());
    }

    /** Local mode: resolve RESS file paths through the executor's DiskBlockManager. */
    public void registerExecutorFileResolver(String appId, String execId,
                                             RessFileManager.FileResolver resolver) {
        fileManager.registerExecutorFileResolver(appId, execId, resolver);
    }

    public void stop() throws IOException {
        LOG.info(String.format("[RESS] Stopping — RPCs=%d", getRpcCount()));
        if (shuffleLogger != null) {
            try { shuffleLogger.shutdownNow(); } catch (Throwable ignored) {}
            shuffleLogger = null;
        }
        try { RessFutures.shutdown(); } catch (Throwable ignored) {}
        // Close the store first so a hanging server close cannot skip the scratch-dir wipe;
        // each close is guarded so one failure does not prevent the others.
        // The store's parts close in dependency order: stop compression, finish the drains,
        // release the store's blocks, then close the block cache, which shuts down the pageable
        // pool when the service owns it.
        if (groupedCompressor != null) {
            try { groupedCompressor.close(); }
            catch (Throwable t) { LOG.warning("[RESS] compressor close failed during stop: " + t); }
            groupedCompressor = null;
        }
        if (diskSink != null) {
            try { diskSink.close(); }
            catch (Throwable t) { LOG.warning("[RESS] disk sink close failed during stop: " + t); }
            diskSink = null;
        }
        if (store != null) {
            try { store.close(); }
            catch (Throwable t) { LOG.warning("[RESS] store close failed during stop: " + t); }
            store = null;
        }
        if (blockCache != null) {
            try { blockCache.close(); }
            catch (Throwable t) { LOG.warning("[RESS] block cache close failed during stop: " + t); }
            blockCache = null;
        }
        if (serve != null) {
            try { serve.close(); } catch (Throwable ignored) {}
            serve = null;
        }
        if (server != null) {
            try { server.close(); } catch (Throwable ignored) {}
            server = null;
        }
        if (activeHandler != null) {
            try { activeHandler.close(); } catch (Throwable ignored) {}
        }
        activeHandler = null;
        try { com.nvidia.spark.rapids.ress.memory.HostMemoryByteBuf.clearReceivePool(); }
        catch (Throwable ignored) {}
    }

    /**
     * Listen for executors' GPU mempool fds at {@code <spark.rapids.ress.ipc.socketDir>/
     * ress-ipc-<port>.sock}. The NodeManager service calls this after {@link #start}; executors
     * learn the path from their OpenIpcPool reply.
     */
    public void startPoolFdReceiver() throws IOException {
        String path = new java.io.File(ressConf.ipcSocketDir(), "ress-ipc-" + getPort() + ".sock")
            .getPath();
        activeHandler.ingestHandler.startFdReceiver(path);
    }

    public int getPort() {
        return server != null ? server.getPort() : -1;
    }

    public long getRpcCount() {
        return activeHandler != null ? activeHandler.getRpcCount() : 0;
    }

    /** Record {@code appId}'s secret (YARN initializeApplication). No-op unless the service
     *  started with {@code spark.authenticate} on and no secret holder. */
    public void registerAppSecret(String appId, String secret) {
        ShuffleSecretManager m = secretManager;
        if (m != null) {
            m.registerApp(appId, secret);
        }
    }

    /** Forget {@code appId}'s secret (YARN stopApplication). */
    public void unregisterAppSecret(String appId) {
        ShuffleSecretManager m = secretManager;
        if (m != null) {
            m.unregisterApp(appId);
        }
    }

    /** Drop all map output for an app (YARN stopApplication). No-op before start(). */
    public void removeApp(String appId) {
        RessMapOutputStore s = store;
        if (s != null) {
            s.removeApp(appId);
        }
    }

    /** Active block handler, for per-app teardown from the YARN aux-service. */
    public RpcHandler getActiveHandler() { return activeHandler; }
}
