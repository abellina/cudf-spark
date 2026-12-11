/*
 * Copyright (c) 2024, NVIDIA CORPORATION.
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

import java.lang.management.ManagementFactory;
import java.lang.management.OperatingSystemMXBean;
import java.util.ArrayList;
import java.util.Collections;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.logging.Logger;

import org.apache.spark.network.util.JavaUtils;

/**
 * All RESS configuration. Each typed accessor owns its key, default and parsing. A value
 * resolves as: system property {@code -Dspark.rapids.ress.X}, then the conf map
 * ({@code --conf} / yarn-site.xml), then the default. No env vars or aliases.
 *
 * <p>A {@code spark.rapids.ress.*} key in the conf map that no accessor reads is logged as a
 * warning at construction (a typo or a renamed key).
 */
public final class RessConf {

    private static final Logger LOG = Logger.getLogger(RessConf.class.getName());

    /** Namespace every RESS option lives under. */
    private static final String RESS_PREFIX = "spark.rapids.ress.";

    /** Every RESS key an accessor reads. Filled by {@link #ressKey}, so it is declared first. */
    private static final Set<String> KNOWN_KEYS = new HashSet<>();

    /** Register a RESS key as known and return it. */
    private static String ressKey(String suffix) {
        String key = RESS_PREFIX + suffix;
        KNOWN_KEYS.add(key);
        return key;
    }

    // ---- Keys ----

    // Memory: pools and budgets.
    private static final String PINNED_POOL_SIZE_KEY = ressKey("pinnedPoolSize");
    private static final String INGEST_BUDGET_BYTES_KEY = ressKey("ingestBudgetBytes");
    private static final String PAGEABLE_POOL_BYTES_KEY = ressKey("pageablePoolBytes");
    private static final String MAX_COMPRESSED_CACHED_MB_KEY = ressKey("maxCompressedCachedMB");
    private static final String COMPRESSED_POOL_WAIT_TIMEOUT_MS_KEY =
        ressKey("compressedPoolWaitTimeoutMs");

    // Compression.
    private static final String COMPRESS_ALGO_KEY = ressKey("compress.algo");
    private static final String COMPRESS_ZSTD_LEVEL_KEY = ressKey("compress.zstdLevel");
    private static final String COMPRESS_LZ4_BLOCK_SIZE_KEY = ressKey("compress.lz4BlockSize");
    private static final String COMPRESS_THREADS_KEY = ressKey("codecCompressThreads");
    private static final String COMPRESS_GROUP_SIZE_KEY = ressKey("compress.groupSize");
    private static final String COMPRESS_LOG_MS_KEY = ressKey("compress.logMs");
    private static final String IPC_COMPRESS_FRAME_BYTES_KEY = ressKey("ipcCompressFrameBytes");
    private static final String DROP_LOCAL_AFTER_DISK_KEY = ressKey("compress.dropLocalAfterDisk");

    // Disk sink.
    private static final String DISK_SINK_DISABLED_KEY = ressKey("diskSink.disabled");
    private static final String DRAIN_THREADS_KEY = ressKey("diskSinkThreads");
    private static final String DISK_SINK_PER_FILE_QUEUE_KEY = ressKey("diskSink.perFileQueue");
    private static final String DISK_SINK_DIRECT_IO_KEY = ressKey("diskSink.directIO");
    private static final String DISK_SINK_DIRECT_IO_ZERO_COPY_KEY =
        ressKey("diskSink.directIOZeroCopy");
    private static final String DISK_FUTURE_ATIME_KEY = ressKey("disk.futureAtime");

    // Diagnostics.
    private static final String NVTX_ENABLED_KEY = ressKey("nvtx.enabled");

    // Serve, fetch, handoff, decode and service settings.
    private static final String CHUNK_FETCH_FUTURE_TIMEOUT_MS_KEY =
        ressKey("chunkFetchFutureTimeoutMs");
    private static final String CODEC_COMPRESS_CPUS_KEY =
        ressKey("codecCompressCpus");
    private static final String CODEC_COMPRESS_NICE_KEY =
        ressKey("codecCompressNice");
    private static final String CODEC_DECOMPRESS_CPUS_KEY =
        ressKey("codecDecompressCpus");
    private static final String DECODE_AHEAD_KEY =
        ressKey("decodeAhead");
    private static final String DECODE_PUMP_THREADS_KEY =
        ressKey("decodePumpThreads");
    private static final String DECOMPRESS_THREADS_KEY =
        ressKey("codecDecompressThreads");
    private static final String DISK_STORE_SUB_DIRS_KEY = "spark.diskStore.subDirectories";
    private static final String DISPATCH_THREADS_KEY =
        ressKey("handoffStreamThreads");
    private static final String DURABLE_COMMIT_TIMEOUT_MS_KEY =
        ressKey("durableCommitTimeoutMs");
    private static final String EMIT_THREADS_KEY =
        ressKey("emitThreads");
    private static final String FALLBACK_PORT_KEY = "spark.shuffle.service.port";
    private static final String AUTHENTICATE_KEY = "spark.authenticate";
    private static final String IPC_SOCKET_DIR_KEY = ressKey("ipc.socketDir");
    private static final String FETCH_CHUNK_EST_KEY =
        ressKey("fetchChunkEstimateBytes");
    private static final String FETCH_LOG_MS_KEY =
        ressKey("fetchLogMs");
    private static final String FETCH_PREFETCH_INFLIGHT_BYTES_KEY =
        ressKey("fetch.prefetchInFlightBytes");
    private static final String FETCH_STRIPE_CHUNKS_KEY =
        ressKey("fetch.stripeChunks");
    private static final String FETCH_THREADS_KEY =
        ressKey("fetchThreads");
    private static final String FETCH_WAIT_BLOCK_READY_TIMEOUT_MS_KEY =
        ressKey("fetchWaitBlockReadyTimeoutMs");
    private static final String FETCH_WINDOW_BYTES_KEY =
        ressKey("fetchWindowBytes");
    private static final String FORCE_SERIAL_DECODE_KEY =
        ressKey("forceSerialDecode");
    private static final String GATE_ON_RECEIVE_KEY =
        ressKey("gateOnReceive");
    private static final String GATE_ON_RECEIVE_RETRY_MS_KEY =
        ressKey("gateOnReceiveRetryMs");
    private static final String H2D_THREADS_KEY =
        ressKey("h2dThreads");
    private static final String HANDOFF_BATCH_TIMEOUT_MS_KEY =
        ressKey("handoff.batchTimeoutMs");
    private static final String HANDOFF_BOUNCE_BYTES_KEY =
        ressKey("handoff.bounceBytes");
    private static final String HANDOFF_DECODE_AFTER_ADMISSION_KEY =
        ressKey("handoff.decodeAfterAdmission");
    public static final String HANDOFF_ENABLED_KEY =
        ressKey("handoff.enabled");
    private static final String HANDOFF_MAX_CONCURRENT_STREAMS_KEY =
        ressKey("handoff.maxConcurrentStreams");
    private static final String HANDOFF_ONE_SHOT_SCRATCH_MAX_KEY =
        ressKey("handoff.oneShotScratchMaxBytes");
    private static final String HANDOFF_TARGET_BATCH_BYTES_KEY =
        ressKey("handoff.targetBatchBytes");
    private static final String INGEST_THREADS_KEY =
        ressKey("ipcIngestThreads");
    private static final String MIN_PARALLEL_AVG_RAW_BYTES_KEY =
        ressKey("handoff.decompress.minParallelAvgRawBytes");
    private static final String MIN_PARALLEL_RAW_BYTES_KEY =
        ressKey("handoff.decompress.minParallelRawBytes");
    private static final String PEER_STREAMS_PER_FETCH_KEY =
        ressKey("peerStreamsPerFetch");
    private static final String PORT_KEY =
        ressKey("port");
    private static final String READER_DEFAULT_API_KEY =
        ressKey("reader.defaultApi");
    private static final String READY_AHEAD_BUDGET_BYTES_KEY =
        ressKey("handoff.readyAheadBudgetBytes");
    private static final String READY_AHEAD_WAIT_MS_KEY =
        ressKey("handoff.readyAheadWaitMs");
    private static final String SEND_LOG_KEY =
        ressKey("sendLog");
    private static final String SERVE_MAPS_PER_CHUNK_KEY =
        ressKey("handoff.serveMapsPerChunk");
    private static final String SERVE_MAX_CHUNK_BYTES_KEY =
        ressKey("serveMaxChunkBytes");
    private static final String SERVE_MAX_OPEN_FILES_KEY =
        ressKey("serve.maxOpenFiles");
    private static final String SERVE_SPLIT_GATE_LOG_MS_KEY =
        ressKey("serveSplitGateLogMs");
    private static final String SERVE_SPLIT_GATE_TIMEOUT_MS_KEY =
        ressKey("serveSplitGateTimeoutMs");
    private static final String SERVE_SPLIT_MAX_PINNED_MIB_KEY =
        ressKey("serveSplitMaxPinnedMiB");
    private static final String SERVE_SPLIT_THREADS_KEY =
        ressKey("serveSplitThreads");
    private static final String SERVE_TARGET_CHUNK_BYTES_KEY =
        ressKey("serveTargetChunkBytes");
    private static final String SERVE_THREADS_KEY =
        ressKey("serveThreads");
    private static final String SLOW_PATH_LOG_MS_KEY =
        ressKey("slowPathLogMs");
    private static final String VERBOSE_LOGGING_KEY =
        ressKey("debug.verboseLogging");

    private final Map<String, String> conf;

    public RessConf(Map<String, String> conf) {
        this.conf = conf;
        for (String key : unrecognizedKeys(conf)) {
            LOG.warning(String.format(
                "[RESS_CONF] unrecognized option %s=%s -- NOT read by RESS; it will have no "
                    + "effect. Check for a typo or a renamed key.", key, conf.get(key)));
        }
    }

    // ---- Memory ----

    /** Pinned host pool size in bytes (default 2g). */
    public long pinnedPoolSize() {
        return byteConf(PINNED_POOL_SIZE_KEY, "2g");
    }

    /** Pinned bytes RESS ingest may borrow (default {@link #pinnedPoolSize()}). A larger budget
     *  admits work that preferPinned silently serves from pageable memory the pinned pool does
     *  not account for. */
    public long ingestBudgetBytes() {
        return byteConf(INGEST_BUDGET_BYTES_KEY, String.valueOf(pinnedPoolSize()));
    }

    /** Compressed block cache limit in MiB. The default is {@code pageablePoolBytes} in MiB when
     *  that is set, else 28000. 0 holds no compressed block in memory: see
     *  {@link com.nvidia.spark.rapids.ress.store.CompressedBlockCache}. */
    public int maxCompressedCachedMb() {
        String pageable = resolve(PAGEABLE_POOL_BYTES_KEY, null);
        String def = pageable == null ? "28000"
            : String.valueOf(RessUtil.mibOf(JavaUtils.byteStringAsBytes(pageable)));
        return intConf(MAX_COMPRESSED_CACHED_MB_KEY, def);
    }

    /** Deadline in ms for a compressor thread waiting on the full compressed block cache
     *  (default 300000, 0 waits without a deadline). */
    public long compressedPoolWaitTimeoutMs() {
        return longConf(COMPRESSED_POOL_WAIT_TIMEOUT_MS_KEY, "300000");
    }


    // ---- Compression ----

    /** Codec RESS compresses with: none, lz4 or zstd (default lz4). */
    public String compressAlgo() {
        return resolve(COMPRESS_ALGO_KEY, "lz4").trim().toLowerCase();
    }

    /** zstd compression level (default 1). */
    public String compressZstdLevel() {
        return resolve(COMPRESS_ZSTD_LEVEL_KEY, "1");
    }

    /** LZ4 block size in bytes (default 32k). */
    public long lz4BlockSize() {
        return byteConf(COMPRESS_LZ4_BLOCK_SIZE_KEY, "32k");
    }

    /** Compressor thread count (default half the cores, at most 16). */
    public int codecCompressThreads() {
        int halfCores = Math.max(1, Runtime.getRuntime().availableProcessors() / 2);
        return intConf(COMPRESS_THREADS_KEY, String.valueOf(Math.min(16, halfCores)));
    }

    /** Partitions per compress group. The caller gives the default, derived from the compressor
     *  thread count. */
    public int compressGroupSize(int def) {
        return intConf(COMPRESS_GROUP_SIZE_KEY, String.valueOf(def));
    }

    /** Batches whose compression takes longer than this many ms log at INFO (default 200). */
    public long compressLogMs() {
        return longConf(COMPRESS_LOG_MS_KEY, "200");
    }

    /** Raw frame size whose compressed bound sizes each compressor thread's scratch (default
     *  128m). */
    public long ipcCompressFrameBytes() {
        return byteConf(IPC_COMPRESS_FRAME_BYTES_KEY, "128m");
    }

    /** Free a block's memory as soon as it drains to disk instead of queueing it for eviction
     *  (default false). */
    public boolean dropLocalAfterDisk() {
        return boolConf(DROP_LOCAL_AFTER_DISK_KEY, "false");
    }

    // ---- Disk sink ----

    /** Memory-only mode: skip the disk drain (default false). */
    public boolean diskSinkDisabled() {
        return boolConf(DISK_SINK_DISABLED_KEY, "false");
    }

    /** Drain thread count (default 128). Without perFileQueue, the drains of one .cdata file wait
     *  on its write lock and hold their threads, so other files' drains need threads to spare.
     *  Measured on NDS-H: the mean drain backlog was about 4x lower at 128 threads than at 32,
     *  with the same query times. */
    public int diskSinkThreads() {
        return intConf(DRAIN_THREADS_KEY, "128");
    }

    /** Queue drains per .cdata file, at most one running per file (default false: one FIFO
     *  queue, and drains of one file wait on its write lock). See RessDiskSink. */
    public boolean diskSinkPerFileQueue() {
        return boolConf(DISK_SINK_PER_FILE_QUEUE_KEY, "false");
    }

    /** Write .cdata files with O_DIRECT through an aligned staging copy (default false: buffered
     *  writes through the page cache). Needs JDK 10+, and is ignored with a warning otherwise. */
    public boolean diskSinkDirectIO() {
        return boolConf(DISK_SINK_DIRECT_IO_KEY, "false");
    }

    /** With {@link #diskSinkDirectIO}, write each block straight from its pool buffer instead of
     *  through the staging copy (default false). Blocks are then allocated 4096-aligned and
     *  4096-padded, and each starts at a 4096-aligned file offset. */
    public boolean diskSinkDirectIOZeroCopy() {
        return boolConf(DISK_SINK_DIRECT_IO_ZERO_COPY_KEY, "false");
    }

    /** Set each .cdata file's atime one hour ahead when the drain opens it, so a relatime mount
     *  never updates atime when the file is served (default false). That update needs an ext4
     *  journal handle, and it blocked serve event loops in do_get_write_access for 250-350 ms
     *  while map output was being flushed. */
    public boolean diskFutureAtime() {
        return boolConf(DISK_FUTURE_ATIME_KEY, "false");
    }

    // ---- Diagnostics ----

    /** NVTX ranges, on unless set to false, 0, no or off. */
    public boolean nvtxEnabled() {
        String v = resolve(NVTX_ENABLED_KEY, "true").trim().toLowerCase();
        return !(v.equals("false") || v.equals("0") || v.equals("no") || v.equals("off"));
    }

    // ---- Serve, fetch, handoff, decode and service ----

    /** Timeout in ms for a chunk fetch's future (default 90000). */
    public long chunkFetchFutureTimeoutMs() { return longConf(CHUNK_FETCH_FUTURE_TIMEOUT_MS_KEY, "90000"); }

    public String  codecCompressCpus()   { return resolve(CODEC_COMPRESS_CPUS_KEY, ""); }

    /** Niceness added to compress-pool threads (0 = unchanged). Compression of finished map output is
     *  off the reduce's critical path; at a positive nice the kernel gives the decode pool the CPU
     *  first when both are runnable (R2 start: compress held ~60 of 128 hw threads for ~2.4 s). */
    public int     codecCompressNice()   { return intConf(CODEC_COMPRESS_NICE_KEY, "0"); }

    public String  codecDecompressCpus() { return resolve(CODEC_DECOMPRESS_CPUS_KEY, ""); }

    public int  codecDecompressThreads()     { return intConf(DECOMPRESS_THREADS_KEY, String.valueOf(clamp(1, 16, (cores() * 3) / 4))); }

    public int  decodeAhead()           { return intConf(DECODE_AHEAD_KEY, "2"); }

    public int  decodePumpThreads()     { return intConf(DECODE_PUMP_THREADS_KEY, "8"); }

    /** {@code spark.diskStore.subDirectories} (default 64), for local-mode registration. */
    public int     diskStoreSubDirectories() { return intConf(DISK_STORE_SUB_DIRS_KEY, "64"); }

    /** Writer-side durable-commit barrier deadline in ms (default 300000). */
    public long durableCommitTimeoutMs()    { return longConf(DURABLE_COMMIT_TIMEOUT_MS_KEY, "300000"); }

    public int  emitThreads()       { return intConf(EMIT_THREADS_KEY, "8"); }

    /** Seed for the gate's per-chunk estimate; it self-corrects from observed sizes. */
    public long fetchChunkEstimateBytes() { return byteConf(FETCH_CHUNK_EST_KEY, "16m"); }

    /** Fetches slower than this many ms are logged (default 50). */
    public long fetchLogMs()                { return longConf(FETCH_LOG_MS_KEY, "50"); }

    /** Admitted-first peer fetch dispatch: prefetch (not-yet-admitted task) fetches dispatch only
     *  when no admitted task's fetch is waiting, within this many bytes in flight. 0 (default)
     *  keeps arrival order. */
    public long fetchPrefetchInFlightBytes() {
        return byteConf(FETCH_PREFETCH_INFLIGHT_BYTES_KEY, "0");
    }

    /** Dispatch each peer chunk fetch on a pooled client chosen per chunk (any of the
     *  numConnectionsPerPeer connections to that peer) instead of the stream's registration
     *  client, so one stream's chunks spread over the peer's connections (default false). */
    public boolean fetchStripeChunks()  { return boolConf(FETCH_STRIPE_CHUNKS_KEY, "false"); }

    public int  fetchThreads()      { return intConf(FETCH_THREADS_KEY, String.valueOf(clamp(8, 32, cores()))); }

    /** Max ms a fetch waits for its block to become ready (default 300000). */
    public long fetchWaitBlockReadyTimeoutMs() {
        return longConf(FETCH_WAIT_BLOCK_READY_TIMEOUT_MS_KEY, "300000");
    }

    /** FR-049: in-flight peer-fetch bound in BYTES. 4 GiB reproduces the throughput of the
     *  best count setting (256 permits at the ~16 MB chunks measured) without being a count. */
    public long fetchWindowBytes()  { return byteConf(FETCH_WINDOW_BYTES_KEY, "4g"); }

    public boolean forceSerialDecode()  { return boolConf(FORCE_SERIAL_DECODE_KEY, "false"); }

    /** Hold the FetchGate permit only across an active chunk transfer, not the peer produce-wait:
     *  serve replies NOT_READY fast + client retries ungated. Default ON. */
    public boolean gateOnReceive()      { return boolConf(GATE_ON_RECEIVE_KEY, "true"); }

    public int  gateOnReceiveRetryMs()  { return intConf(GATE_ON_RECEIVE_RETRY_MS_KEY, "20"); }

    public int  h2dThreads()        { return intConf(H2D_THREADS_KEY, String.valueOf(clamp(4, 16, cores()))); }

    public long    handoffBatchTimeoutMs()          { return longConf(HANDOFF_BATCH_TIMEOUT_MS_KEY, "300000"); }

    /** Stream reduce-side decode block-by-block through fixed pinned bounces into the reducer
     *  device buffer, instead of decompressing into one raw-sized pinned buffer. Kills the giant
     *  per-decode pinned allocation (see RESS_NEXT_STEPS section 4). Default OFF. */
    /** Per-thread pinned bounce size (2 per decode thread, never freed). Default 8 MiB. */
    public int  handoffBounceBytes()     { return intConf(HANDOFF_BOUNCE_BYTES_KEY, String.valueOf(8 * 1024 * 1024)); }

    /** Largest compressed block that spans several received fragments and is still decoded
     *  one-shot: its bytes are copied into a per-decode-thread direct scratch first. Larger
     *  blocks go through the streaming decoder (default 1m). */
    /** When true, a fetch stream of a reduce task not yet admitted to the GPU
     *  ({@link RessTaskAdmission}) holds its fetched compressed bytes and does not decode them
     *  into pinned memory until the task is admitted. Default false. */
    public boolean handoffDecodeAfterAdmission() {
        return boolConf(HANDOFF_DECODE_AFTER_ADMISSION_KEY, "false");
    }

    public boolean handoffEnabled()    { return boolConf(HANDOFF_ENABLED_KEY, "false"); }

    public int     handoffMaxConcurrentStreams()    { return intConf(HANDOFF_MAX_CONCURRENT_STREAMS_KEY, "0"); }

    public int  handoffOneShotScratchMaxBytes() {
        return (int) Math.min(Integer.MAX_VALUE, byteConf(HANDOFF_ONE_SHOT_SCRATCH_MAX_KEY, "1m"));
    }

    public int  handoffStreamThreads()   { return intConf(DISPATCH_THREADS_KEY, String.valueOf(clamp(8, 16, cores() / 2))); }

    public long    handoffTargetBatchBytes()        { return longConf(HANDOFF_TARGET_BATCH_BYTES_KEY, "1073741824"); }

    /** IPC ingest thread pool size (default 8). */
    public int  ipcIngestThreads()     { return intConf(INGEST_THREADS_KEY, "8"); }

    public int  minParallelAvgRawBytes() { return intConf(MIN_PARALLEL_AVG_RAW_BYTES_KEY, String.valueOf(64 * 1024)); }

    public int  minParallelRawBytes()    { return intConf(MIN_PARALLEL_RAW_BYTES_KEY, String.valueOf(4 * 1024 * 1024)); }

    /**
     * How many PARALLEL peer streams one logical source fetch is striped across.
     *
     * <p>OneForOneStreamManager delivers a stream's chunks strictly in order, one at a time, so
     * a stream is pinned to one channel and its writes drain serially: measured serve-side
     * writeMs for successive 6.4 MiB chunks was 1, 7, 16, 26, 39, 54, 72, 89 ms -- cumulative,
     * not per-chunk. That caps ONE stream at ~3 Gbit/s while the fabric does 27-31 and the NIC
     * sits at ~25%. Nothing constrains concurrency ACROSS streams, so splitting a fetch into K
     * sub-requests gives K independent iterators on K pooled connections.
     *
     * <p>1 = today's behaviour exactly (single stream, no split).
     */
    public int    peerStreamsPerFetch()  { return intConf(PEER_STREAMS_PER_FETCH_KEY, "1"); }

    // typed per-config accessors
    /** Require Spark's RPC authentication on every RESS connection, as Spark's YARN shuffle
     *  service does: in the NodeManager from yarn-site.xml, in local mode from the app's conf. */
    public boolean authenticate() {
        return boolConf(AUTHENTICATE_KEY, "false");
    }

    /** Directory of the AF_UNIX socket executors send their GPU mempool fd to (default /tmp).
     *  Executors must be able to search it. */
    public String ipcSocketDir() {
        return resolve(IPC_SOCKET_DIR_KEY, "/tmp");
    }

    /** Bind port: {@link #PORT_KEY} > {@link #FALLBACK_PORT_KEY} (ESS) > {@code defaultPort}. */
    public int port(int defaultPort) {
        String v = resolve(PORT_KEY, null);
        if (v == null) v = resolve(FALLBACK_PORT_KEY, null);
        return v == null ? defaultPort : Integer.parseInt(v.trim());
    }

    // Classic block-fetch reader: serve raw zstd-compressed kudo blocks (NO 17-byte RESS header,
    // compressed-tier only) so Spark's standard multithreaded GPU reader can decompress + kudo-decode.
    public boolean readerDefaultApi()   { return boolConf(READER_DEFAULT_API_KEY, "false"); }

    public long readyAheadBudgetBytes() { return longConf(READY_AHEAD_BUDGET_BYTES_KEY, String.valueOf(4L << 30)); }

    public long readyAheadWaitMs()      { return longConf(READY_AHEAD_WAIT_MS_KEY, "30000"); }

    /** Logs per-served-buffer send timing (default false). */
    public boolean sendLog()            { return boolConf(SEND_LOG_KEY, "false"); }

    public int     serveMapsPerChunk()  { return intConf(SERVE_MAPS_PER_CHUNK_KEY, "1"); }

    // 256MiB, not ~1.94GiB. This value is the READER's reservation unit: a chunk request must
    // reserve enough budget to cover the biggest reply it could receive, because `expand` cannot
    // refuse bytes already in host memory. At ~1.94GiB the reduce budget could admit only 4 tasks
    // at a time out of 8GiB, and a free budget of 2.07GiB still could not seat one more -- 12
    // tasks waited behind 2 holders (application_1787842084579_0044). Smaller chunks cost more
    // round trips only in the skewed case that needs splitting at all; the common path is already
    // serveTargetChunkBytes (4MiB). Must stay in step with spark.rapids.ress.serveMaxChunkBytes
    // on the reader side.
    public long    serveMaxChunkBytes() { return longConf(SERVE_MAX_CHUNK_BYTES_KEY, String.valueOf(256L << 20)); }

    /** Cap on open .cdata serve fds (default RLIMIT_NOFILE - max(1024, 20%), in [256, 65536]). */
    public int  serveMaxOpenFiles()         { return intConf(SERVE_MAX_OPEN_FILES_KEY,
                                                  String.valueOf(defaultServeMaxOpenFiles())); }

    public long serveSplitGateLogMs()   { return longConf(SERVE_SPLIT_GATE_LOG_MS_KEY, "50"); }

    public long serveSplitGateTimeoutMs() { return longConf(SERVE_SPLIT_GATE_TIMEOUT_MS_KEY, "300000"); }

    public int  serveSplitMaxPinnedMiB(int def) { return intConf(SERVE_SPLIT_MAX_PINNED_MIB_KEY, String.valueOf(def)); }

    public int  serveSplitThreads()     { return intConf(SERVE_SPLIT_THREADS_KEY, "8"); }

    // Byte target for coalescing consecutive maps into ONE serve chunk. Pack maps until the
    // group's estimated compressed size reaches this, so the wire carries chunky messages
    // instead of one tiny chunk per map. 0 disables byte-based grouping. Default 4 MiB.
    public long    serveTargetChunkBytes() { return byteConf(SERVE_TARGET_CHUNK_BYTES_KEY, "4m"); }

    /** Fetch-serve thread pool size (default: cores clamped to [8, 32]). */
    public int  serveThreads()      { return intConf(SERVE_THREADS_KEY, String.valueOf(clamp(8, 32, cores()))); }

    /** Serve slow-path events slower than this many ms are logged (default 500). */
    public long slowPathLogMs()             { return longConf(SLOW_PATH_LOG_MS_KEY, "500"); }

    /** Logging level: 0 = WARNING+ only (silences {@code [RESS_ACCT]}); 1 = {@code [RESS*]} INFO
     *  plus the 5s {@code [RESS_ACCT]} inventory; 2 (default) = adds the 2s memory snapshot and
     *  1s per-shuffle tier table. {@code true}/{@code false} map to 2/1. */
    public int verboseLoggingLevel() {
        String raw = resolve(VERBOSE_LOGGING_KEY, "2");
        if (raw == null) return 2;
        String v = raw.trim().toLowerCase(java.util.Locale.ROOT);
        if (v.equals("true")  || v.equals("yes") || v.equals("on"))  return 2;
        if (v.equals("false") || v.equals("no")  || v.equals("off")) return 1;
        try {
            return clamp(0, 2, Integer.parseInt(v));
        } catch (NumberFormatException e) {
            LOG.warning("[RESS_CONF] " + VERBOSE_LOGGING_KEY + "=" + raw
                + " is not 0, 1, 2, true or false -- defaulting to 2");
            return 2;
        }
    }

    private static int defaultServeMaxOpenFiles() {
        long maxFd = -1L;
        try {
            OperatingSystemMXBean os =
                ManagementFactory.getOperatingSystemMXBean();
            if (os instanceof com.sun.management.UnixOperatingSystemMXBean) {
                maxFd = ((com.sun.management.UnixOperatingSystemMXBean) os).getMaxFileDescriptorCount();
            }
        } catch (Throwable ignored) { /* fall through to a safe default */ }
        if (maxFd <= 0L) return 4096;
        long b = maxFd - Math.max(1024L, maxFd / 5L);   // reserve max(1024, 20%) headroom
        if (b < 256L)   b = 256L;
        if (b > 65536L) b = 65536L;
        return (int) b;
    }

    private static int cores() {
        return Runtime.getRuntime().availableProcessors();
    }

    private static int clamp(int lo, int hi, int v) {
        return Math.max(lo, Math.min(hi, v));
    }

    // ---- Resolution ----

    /** Keys under the RESS namespace that no accessor reads. Package-private for tests. */
    static List<String> unrecognizedKeys(Map<String, String> conf) {
        List<String> unknown = new ArrayList<>();
        if (conf != null) {
            for (String key : conf.keySet()) {
                if (key != null && key.startsWith(RESS_PREFIX) && !KNOWN_KEYS.contains(key)) {
                    unknown.add(key);
                }
            }
        }
        Collections.sort(unknown);
        return unknown;
    }

    /** The system property, else the conf map's value, else {@code defaultValue}. */
    private String resolve(String key, String defaultValue) {
        String v = System.getProperty(key);
        if (v == null && conf != null) {
            v = conf.get(key);
        }
        return v == null ? defaultValue : v;
    }

    private int intConf(String key, String def) {
        return Integer.parseInt(resolve(key, def).trim());
    }

    private long longConf(String key, String def) {
        return Long.parseLong(resolve(key, def).trim());
    }

    private long byteConf(String key, String def) {
        return JavaUtils.byteStringAsBytes(resolve(key, def));
    }

    private boolean boolConf(String key, String def) {
        return Boolean.parseBoolean(resolve(key, def));
    }
}
