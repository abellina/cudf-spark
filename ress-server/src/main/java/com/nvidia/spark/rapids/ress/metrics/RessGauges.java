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

package com.nvidia.spark.rapids.ress.metrics;

import ai.rapids.cudf.NvtxCounter;
import ai.rapids.cudf.NvtxScope;
import ai.rapids.cudf.PinnedMemoryPool;

import java.util.concurrent.atomic.AtomicLong;
import java.util.function.IntSupplier;
import java.util.function.LongSupplier;

/**
 * RESS-server counter writers and the NVTX gauges. Byte, time and waiter counters live in
 * {@link RessThroughputMetrics} (spec 010 US4, T043): cumulative, counted whether or not NVTX is enabled,
 * and read by the NVTX sampler, Hadoop metrics2 and Spark's MetricsSystem alike. The NVTX gauges
 * are sampled on the {@link NvtxSampler} thread for nsys timelines: memory gauges are instantaneous;
 * throughput gauges are per-interval deltas of the cumulative counters per second. The sampler
 * is registered only with {@code -Dai.rapids.cudf.nvtx.enabled=true}.
 */
public final class RessGauges {
    private RessGauges() {}


    /** Device bytes RESS holds from imported peer pointers, and the peak. Updated where the
     *  import and free happen, so the value is exact rather than sampled from a device total. */
    private static final AtomicLong importedDeviceBytes     = new AtomicLong();
    private static final AtomicLong importedDeviceBytesPeak = new AtomicLong();

    private static volatile boolean started = false;

    // IPC budget suppliers (sub-limit of the shared pinned pool), set before init().
    private static volatile LongSupplier ipcUsedMB;
    private static volatile LongSupplier ipcTotalMB;
    private static volatile IntSupplier ipcWaiters;
    // Compressed block cache: bytes allocated and its limit, set by the service.
    private static volatile LongSupplier pageableUsedBytes;
    private static volatile LongSupplier pageableLimitBytes;
    // Reduce-side fetch budget (RessReduceBudget): per-executor shared host-memory budget the
    // reduce reader claims before fetching. Distinct from the ingest-side ipc budget above.
    private static volatile LongSupplier fetchBudInflightMB;
    private static volatile LongSupplier fetchBudTotalMB;
    private static volatile IntSupplier fetchBudWaiters;
    private static volatile IntSupplier fetchOpenSources;
    private static volatile IntSupplier fetchStarvedSources;
    private static volatile LongSupplier fetchSourceSpreadMB;

    /** The compressed block cache's allocated bytes and limit, sampled as NVTX counters. */
    public static void setPageableGauges(LongSupplier usedBytes, LongSupplier limitBytes) {
        pageableUsedBytes = usedBytes;
        pageableLimitBytes = limitBytes;
    }

    /** The ingest budget's bytes held, cap and blocked borrowers. */
    public static void setIpcBudgetGauges(LongSupplier usedMB, LongSupplier totalMB,
                                          IntSupplier waiters) {
        ipcUsedMB = usedMB; ipcTotalMB = totalMB; ipcWaiters = waiters;
        RessThroughputMetrics.registerGauge("ipcBudgetUsedMB", usedMB);
        RessThroughputMetrics.registerGauge("ipcBudgetTotalMB", totalMB);
        RessThroughputMetrics.registerGauge("ipcBudgetWaiters", waiters::getAsInt);
    }

    /**
     * The reduce budget's own one-line state report: usage, holders, waiters, reconciliation delta.
     *
     * <p>Registered by the reduce reader. Distinct from the gauges above, which surface only as NVTX
     * counters in an nsys profile -- i.e. nowhere an operator reading a stalled run will ever look.
     * The q58 stall of 2026-08-27 could not be diagnosed from a complete 12-executor capture WITH
     * jstacks because of exactly that gap: the only budget figure in the logs was the LIMIT
     * (spec 009 US0).
     */
    private static volatile java.util.function.Supplier<String> fetchBudgetReport;

    /** Set by the reduce reader so [RESS_ACCT] can carry the budget's state. */
    public static void setFetchBudgetReport(java.util.function.Supplier<String> report) {
        fetchBudgetReport = report;
    }

    /** The registered report, or a marker saying nothing registered -- never a silent empty string,
     *  because "no budget in the log" and "budget is fine" must not look identical. */
    public static String fetchBudgetReport() {
        java.util.function.Supplier<String> r = fetchBudgetReport;
        if (r == null) return "[RESS_BUDGET] unregistered";
        try {
            return r.get();
        } catch (Throwable t) {
            return "[RESS_BUDGET] report-failed: " + t.getClass().getSimpleName();
        }
    }

    /** Set by the reduce reader (RessShuffleReader.RessReduceBudget). */
    public static void setFetchBudgetGauges(
            LongSupplier inflightMB, LongSupplier totalMB, IntSupplier waiters) {
        fetchBudInflightMB = inflightMB; fetchBudTotalMB = totalMB; fetchBudWaiters = waiters;
        RessThroughputMetrics.registerGauge("fetchBudgetInflightMB", inflightMB);
        RessThroughputMetrics.registerGauge("fetchBudgetTotalMB", totalMB);
        RessThroughputMetrics.registerGauge("fetchBudgetWaiters", waiters::getAsInt);
    }

    /**
     * Set by the reduce reader (RessSchedulerRegistry).
     *
     * <p>SC-014/FR-041: without these the spread between the most- and least-advanced source is
     * invisible, and an unfair reader looks exactly like a fair one.
     */
    public static void setFetchSourceGauges(
            IntSupplier openSources, IntSupplier starvedSources, LongSupplier spreadMB) {
        fetchOpenSources = openSources;
        fetchStarvedSources = starvedSources;
        fetchSourceSpreadMB = spreadMB;
        RessThroughputMetrics.registerGauge("fetchOpenSources", openSources::getAsInt);
        RessThroughputMetrics.registerGauge("fetchStarvedSources", starvedSources::getAsInt);
        RessThroughputMetrics.registerGauge("fetchSourceSpreadMB", spreadMB);
    }

    /**
     * Tests only: sample the per-source fetch suppliers. Returns null when unregistered.
     */
    public static long[] fetchSourceSampleForTests() {
        IntSupplier open = fetchOpenSources, starved = fetchStarvedSources;
        LongSupplier spread = fetchSourceSpreadMB;
        if (open == null || starved == null || spread == null) return null;
        return new long[] { open.getAsInt(), starved.getAsInt(), spread.getAsLong() };
    }

    /**
     * Tests only: sample the fetch-budget suppliers directly.
     *
     * <p>These gauges otherwise surface only as NVTX counters in an nsys profile, so without this
     * there is no way to prove the wiring exists short of profiling a cluster run. Returns null
     * when nothing has registered them.
     */
    public static long[] fetchBudgetSampleForTests() {
        LongSupplier in = fetchBudInflightMB, tot = fetchBudTotalMB;
        IntSupplier w = fetchBudWaiters;
        if (in == null || tot == null || w == null) return null;
        return new long[] { in.getAsLong(), tot.getAsLong(), w.getAsInt() };
    }

    /** Raw device->host bytes ingested (per interval). */
    /** An imported peer pointer is now resident on this device. */
    public static void addImportedDevice(long n) {
        if (n <= 0) return;
        long cur = importedDeviceBytes.addAndGet(n);
        long old;
        do {
            old = importedDeviceBytesPeak.get();
            if (cur <= old) break;
        } while (!importedDeviceBytesPeak.compareAndSet(old, cur));
    }

    public static void releaseImportedDevice(long n) {
        if (n > 0) importedDeviceBytes.addAndGet(-n);
    }

    public static long importedDeviceBytes()     { return importedDeviceBytes.get(); }
    public static long importedDeviceBytesPeak() { return importedDeviceBytesPeak.get(); }

    /** Test seam: reset both so a suite can assert on a known starting point. */
    public static void resetImportedDeviceForTests() {
        importedDeviceBytes.set(0L);
        importedDeviceBytesPeak.set(0L);
    }

    /** Raw bytes received from executors (IPC ingest). */
    public static void addIngest(long n) {
        if (n > 0) RessThroughputMetrics.INGEST_RAW_BYTES.mark(n);
    }
    /** Raw bytes fed through the compressor. */
    public static void addCompress(long n) {
        if (n > 0) RessThroughputMetrics.COMPRESS_RAW_BYTES.mark(n);
    }
    /** Codec-only throughput, as distinct from whole-compressor throughput (which includes a copy). */
    public static void addCompressCodec(long n, long codecNanos) {
        if (n > 0 && codecNanos > 0) RessThroughputMetrics.COMPRESS_CODEC.add(n, codecNanos);
    }
    /** Page-cache write speed: per-thread bytes and writev-only nanos, summed as rates. */
    public static void addDiskWrite(long n, long writeNanos) {
        if (n > 0 && writeNanos > 0) RessThroughputMetrics.DISK_WRITE.add(n, writeNanos);
    }
    /** Compressed bytes handed to the disk drain. */
    public static void addDrain(long n) {
        if (n > 0) RessThroughputMetrics.DRAIN_COMP_BYTES.mark(n);
    }
    /** Compressed bytes served to a reducer (serve side). */
    public static void addServe(long n) {
        if (n > 0) RessThroughputMetrics.SERVE_COMP_BYTES.mark(n);
    }
    /** Compressed bytes gathered for handoff decode (reader side, every source, counted once). */
    public static void addFetch(long n) {
        if (n > 0) RessThroughputMetrics.FETCH_COMP_BYTES.mark(n);
    }
    /** One peer chunk received: its bytes, gate-queue nanos and dispatch-to-arrival nanos. */
    public static void addFetchWire(long n, long gateNanos, long wireNanos) {
        if (n > 0) RessThroughputMetrics.FETCH_WIRE_BYTES.mark(n);
        if (gateNanos > 0) RessThroughputMetrics.FETCH_GATE_NANOS.inc(gateNanos);
        if (wireNanos > 0) RessThroughputMetrics.FETCH_WIRE_NANOS.inc(wireNanos);
    }
    /** Serve side: a chunk fetch was answered NOT_READY. */
    public static void incServeNotReady() { RessThroughputMetrics.SERVE_NOT_READY.inc(); }
    /** Serve side: one chunk became ready produceNanos after its stream was registered. */
    public static void addServeProduce(long produceNanos) {
        if (produceNanos > 0) RessThroughputMetrics.SERVE_PRODUCE_NANOS.inc(produceNanos);
    }
    /** Serve side: one chunk response of n bytes finished writing writeNanos after writeAndFlush. */
    public static void addServeWrite(long n, long writeNanos) {
        if (n > 0) RessThroughputMetrics.SERVE_WRITE_BYTES.mark(n);
        if (writeNanos > 0) RessThroughputMetrics.SERVE_WRITE_NANOS.inc(writeNanos);
    }
    /** Serve side: one transferTo of a disk-tier body sent n bytes in nanos (event-loop time). */
    public static void addServeDiskSend(long n, long nanos) {
        if (n > 0) RessThroughputMetrics.SERVE_DISK_SEND_BYTES.mark(n);
        if (nanos > 0) RessThroughputMetrics.SERVE_DISK_SEND_NANOS.inc(nanos);
    }
    /** Reader side: a peer chunk fetch was answered NOT_READY and will be retried. */
    public static void incFetchNotReadyRetry() { RessThroughputMetrics.FETCH_NOT_READY_RETRIES.inc(); }
    /** A Netty receive buffer came from the free list. */
    public static void incReadBufHit() { RessThroughputMetrics.READ_BUF_HITS.inc(); }
    /** A Netty receive buffer missed the free list and was allocated in allocNanos. */
    public static void addReadBufMiss(long allocNanos) {
        RessThroughputMetrics.READ_BUF_MISSES.inc();
        if (allocNanos > 0) RessThroughputMetrics.READ_BUF_ALLOC_NANOS.inc(allocNanos);
    }
    /** A released Netty receive buffer was freed because its size class was full. */
    public static void incReadBufPoolFull() { RessThroughputMetrics.READ_BUF_POOL_FULL.inc(); }
    /** Codec-only decode: raw bytes produced in codecNanos on the calling thread. */
    public static void addDecompressCodec(long rawN, long codecNanos) {
        if (rawN > 0 && codecNanos > 0) RessThroughputMetrics.DECOMPRESS_CODEC.add(rawN, codecNanos);
    }
    /** One AcceptInto delivery: bytes copied, H2D nanos, and arrival-to-reply nanos. */
    public static void addAccept(long n, long h2dNanos, long acceptNanos) {
        if (n > 0) RessThroughputMetrics.H2D_BYTES.mark(n);
        if (h2dNanos > 0) RessThroughputMetrics.H2D_NANOS.inc(h2dNanos);
        if (acceptNanos > 0) RessThroughputMetrics.ACCEPT_NANOS.inc(acceptNanos);
    }
    public static void incOutstandingChunks() { RessThroughputMetrics.OUTSTANDING_CHUNKS.inc(); }
    public static void decOutstandingChunks() { RessThroughputMetrics.OUTSTANDING_CHUNKS.dec(); }
    public static void incIngestWait()  { RessThroughputMetrics.INGEST_WAITERS.inc(); }
    public static void decIngestWait()  { RessThroughputMetrics.INGEST_WAITERS.dec(); }
    public static void addIngestWaitMs(long ms) {
        if (ms > 0) RessThroughputMetrics.INGEST_WAIT_MS.inc(ms);
    }

    // Getter for the compact [RESS_ACCT] accounting snapshot.
    public static long ingestWaiters() { return RessThroughputMetrics.INGEST_WAITERS.getCount(); }
    /** Decode throughput: rawN = decompressed (raw) output bytes, compN = compressed input bytes. */
    public static void addDecompress(long rawN, long compN) {
        if (rawN > 0)  RessThroughputMetrics.DECOMPRESS_RAW_BYTES.mark(rawN);
        if (compN > 0) RessThroughputMetrics.DECOMPRESS_COMP_BYTES.mark(compN);
    }

    /** Sample a gauge only once its supplier is installed; unwired sources sample nothing. */
    private static void sampleIfSet(LongSupplier src, NvtxCounter gauge) {
        if (src != null) gauge.sample(src.getAsLong());
    }

    private static void sampleIfSet(IntSupplier src, NvtxCounter gauge) {
        if (src != null) gauge.sample((long) src.getAsInt());
    }

    /** Register the gauges and sampler once. Idempotent; no-op when NVTX is disabled. */
    public static synchronized void init() {
        if (started || !NvtxSampler.isEnabled()) {
            return;
        }
        NvtxScope scope = new NvtxScope("RESS server");
        final NvtxCounter pinnedUsedMB    = scope.makeCounter("pinned pool used (MB)");
        final NvtxCounter pinnedTotalMB   = scope.makeCounter("pinned pool total (MB)");
        final NvtxCounter pageableUsedMB  = scope.makeCounter("compressed block cache used (MB)");
        final NvtxCounter pageableTotalMB = scope.makeCounter("compressed block cache limit (MB)");
        final NvtxCounter ipcUsed     = scope.makeCounter("ipc budget used (MB)");
        final NvtxCounter ipcTotal    = scope.makeCounter("ipc budget total (MB)");
        final NvtxCounter ipcWait     = scope.makeCounter("ipc budget waiters");
        final NvtxCounter fetchBudInflight = scope.makeCounter("fetch budget in-flight (MB)");
        final NvtxCounter fetchBudTotal    = scope.makeCounter("fetch budget total (MB)");
        final NvtxCounter fetchBudWait     = scope.makeCounter("fetch budget waiters");
        final NvtxCounter fetchOpenSrc     = scope.makeCounter("fetch open sources");
        final NvtxCounter fetchStarvedSrc  = scope.makeCounter("fetch starved sources");
        final NvtxCounter fetchSrcSpread   = scope.makeCounter("fetch source progress spread (MB)");
        final NvtxCounter outstandingChunksG = scope.makeCounter("shuffle outstanding chunks");
        final NvtxCounter ingestWaitG        = scope.makeCounter("ingest wait (count)");
        final NvtxCounter ingestWaitMsG      = scope.makeCounter("ingest wait (ms/sec)", NvtxCounter.Type.FLOAT64);
        final NvtxCounter ingestTp   = scope.makeCounter("ingest (MB/sec)",     NvtxCounter.Type.FLOAT64);
        final NvtxCounter compressTp = scope.makeCounter("compress (MB/sec)",   NvtxCounter.Type.FLOAT64);
        final NvtxCounter compressCodecTp = scope.makeCounter("compress codec (MB/sec)",   NvtxCounter.Type.FLOAT64);
        final NvtxCounter diskWriteTp  = scope.makeCounter("page-cache write (MB/sec)", NvtxCounter.Type.FLOAT64);
        final NvtxCounter drainTp    = scope.makeCounter("disk drain (MB/sec)", NvtxCounter.Type.FLOAT64);
        final NvtxCounter fetchTp    = scope.makeCounter("fetch (MB/sec)",      NvtxCounter.Type.FLOAT64);
        final NvtxCounter serveTp    = scope.makeCounter("serve (MB/sec)",      NvtxCounter.Type.FLOAT64);
        final NvtxCounter wireTp     = scope.makeCounter("fetch wire (MB/sec)", NvtxCounter.Type.FLOAT64);
        final NvtxCounter wireInFlight = scope.makeCounter("fetch wire chunks in flight", NvtxCounter.Type.FLOAT64);
        final NvtxCounter decompCodecTp = scope.makeCounter("decompress codec (MB/sec)", NvtxCounter.Type.FLOAT64);
        final NvtxCounter h2dTp      = scope.makeCounter("h2d (MB/sec)",        NvtxCounter.Type.FLOAT64);
        final NvtxCounter acceptBusy = scope.makeCounter("accepts in progress", NvtxCounter.Type.FLOAT64);
        final NvtxCounter serveNotReadyG = scope.makeCounter("serve not ready (/sec)", NvtxCounter.Type.FLOAT64);
        final NvtxCounter serveWriting   = scope.makeCounter("serve writes in progress", NvtxCounter.Type.FLOAT64);
        final NvtxCounter decompRawTp  = scope.makeCounter("decompress raw (MB/sec)", NvtxCounter.Type.FLOAT64);
        final NvtxCounter decompCompTp = scope.makeCounter("decompress (MB/sec)",     NvtxCounter.Type.FLOAT64);

        // Each delta reader starts at the current cumulative count; the metrics are never reset.
        final RessThroughputMetrics.CountDelta ingestD =
            new RessThroughputMetrics.CountDelta(RessThroughputMetrics.INGEST_RAW_BYTES);
        final RessThroughputMetrics.CountDelta compressD =
            new RessThroughputMetrics.CountDelta(RessThroughputMetrics.COMPRESS_RAW_BYTES);
        final RessThroughputMetrics.CountDelta drainD =
            new RessThroughputMetrics.CountDelta(RessThroughputMetrics.DRAIN_COMP_BYTES);
        final RessThroughputMetrics.CountDelta fetchD =
            new RessThroughputMetrics.CountDelta(RessThroughputMetrics.FETCH_COMP_BYTES);
        final RessThroughputMetrics.CountDelta serveD =
            new RessThroughputMetrics.CountDelta(RessThroughputMetrics.SERVE_COMP_BYTES);
        final RessThroughputMetrics.CountDelta wireD =
            new RessThroughputMetrics.CountDelta(RessThroughputMetrics.FETCH_WIRE_BYTES);
        final RessThroughputMetrics.CountDelta wireNsD =
            new RessThroughputMetrics.CountDelta(RessThroughputMetrics.FETCH_WIRE_NANOS);
        final RessThroughputMetrics.CountDelta h2dD =
            new RessThroughputMetrics.CountDelta(RessThroughputMetrics.H2D_BYTES);
        final RessThroughputMetrics.CountDelta acceptNsD =
            new RessThroughputMetrics.CountDelta(RessThroughputMetrics.ACCEPT_NANOS);
        final RessThroughputMetrics.CountDelta serveNotReadyD =
            new RessThroughputMetrics.CountDelta(RessThroughputMetrics.SERVE_NOT_READY);
        final RessThroughputMetrics.CountDelta serveWriteNsD =
            new RessThroughputMetrics.CountDelta(RessThroughputMetrics.SERVE_WRITE_NANOS);
        final RessThroughputMetrics.PerThreadBytesNanos.RateDelta decodeD =
            RessThroughputMetrics.DECOMPRESS_CODEC.newRateDelta();
        final RessThroughputMetrics.CountDelta decompRawD =
            new RessThroughputMetrics.CountDelta(RessThroughputMetrics.DECOMPRESS_RAW_BYTES);
        final RessThroughputMetrics.CountDelta decompCompD =
            new RessThroughputMetrics.CountDelta(RessThroughputMetrics.DECOMPRESS_COMP_BYTES);
        final RessThroughputMetrics.CountDelta ingestWaitMsD =
            new RessThroughputMetrics.CountDelta(RessThroughputMetrics.INGEST_WAIT_MS);
        final RessThroughputMetrics.PerThreadBytesNanos.RateDelta codecD =
            RessThroughputMetrics.COMPRESS_CODEC.newRateDelta();
        final RessThroughputMetrics.PerThreadBytesNanos.RateDelta diskWriteD =
            RessThroughputMetrics.DISK_WRITE.newRateDelta();

        NvtxSampler.register(elapsedSeconds -> {
            try {
                // TODO: PinnedMemoryPool.getAllocatedSize is not in cudf; not sampled until it is.
                // pinnedUsedMB.sample(Math.max(0L, PinnedMemoryPool.getAllocatedSize()) >> 20);
                pinnedTotalMB.sample(Math.max(0L, PinnedMemoryPool.getTotalPoolSizeBytes()) >> 20);
                LongSupplier used = pageableUsedBytes;
                LongSupplier limit = pageableLimitBytes;
                if (used != null && limit != null) {
                    pageableUsedMB.sample(Math.max(0L, used.getAsLong()) >> 20);
                    pageableTotalMB.sample(Math.max(0L, limit.getAsLong()) >> 20);
                }
                ingestTp.sample((ingestD.next()   / 1_000_000.0) / elapsedSeconds);
                compressTp.sample((compressD.next() / 1_000_000.0) / elapsedSeconds);
                // Sum over compressor threads of bytes / codec-seconds.
                compressCodecTp.sample(codecD.nextSumMBs());
                // Sum over disk threads of bytes / writev-seconds.
                diskWriteTp.sample(diskWriteD.nextSumMBs());
                drainTp.sample((drainD.next()      / 1_000_000.0) / elapsedSeconds);
                fetchTp.sample((fetchD.next()      / 1_000_000.0) / elapsedSeconds);
                serveTp.sample((serveD.next()      / 1_000_000.0) / elapsedSeconds);
                wireTp.sample((wireD.next()        / 1_000_000.0) / elapsedSeconds);
                // Sum of per-chunk wire nanos over the interval = mean chunks on the wire.
                wireInFlight.sample((wireNsD.next() / 1e9) / elapsedSeconds);
                // Sum over decode threads of raw bytes / codec-seconds.
                decompCodecTp.sample(decodeD.nextSumMBs());
                h2dTp.sample((h2dD.next()          / 1_000_000.0) / elapsedSeconds);
                acceptBusy.sample((acceptNsD.next() / 1e9) / elapsedSeconds);
                serveNotReadyG.sample(serveNotReadyD.next() / elapsedSeconds);
                serveWriting.sample((serveWriteNsD.next() / 1e9) / elapsedSeconds);
                decompRawTp.sample((decompRawD.next()   / 1_000_000.0) / elapsedSeconds);
                decompCompTp.sample((decompCompD.next() / 1_000_000.0) / elapsedSeconds);
                sampleIfSet(ipcUsedMB, ipcUsed);
                sampleIfSet(ipcTotalMB, ipcTotal);
                sampleIfSet(ipcWaiters, ipcWait);
                sampleIfSet(fetchBudInflightMB, fetchBudInflight);
                sampleIfSet(fetchBudTotalMB, fetchBudTotal);
                sampleIfSet(fetchBudWaiters, fetchBudWait);
                sampleIfSet(fetchOpenSources, fetchOpenSrc);
                sampleIfSet(fetchStarvedSources, fetchStarvedSrc);
                sampleIfSet(fetchSourceSpreadMB, fetchSrcSpread);
                outstandingChunksG.sample(
                    Math.max(0L, RessThroughputMetrics.OUTSTANDING_CHUNKS.getCount()));
                ingestWaitG.sample(Math.max(0L, RessThroughputMetrics.INGEST_WAITERS.getCount()));
                ingestWaitMsG.sample((double) ingestWaitMsD.next() / elapsedSeconds);
            } catch (Throwable ignored) {
                // gauges are best-effort; never let sampling disturb the server
            }
        });
        started = true;
    }
}
