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

import com.codahale.metrics.Counter;
import com.codahale.metrics.Counting;
import com.codahale.metrics.Gauge;
import com.codahale.metrics.Meter;
import com.codahale.metrics.MetricRegistry;

import java.util.HashMap;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.atomic.AtomicLong;
import java.util.function.LongSupplier;

/**
 * The single source of RESS throughput counters (spec 010 US4, T043): one Dropwizard
 * {@link MetricRegistry}, cumulative, never reset, counted whether or not NVTX is enabled.
 *
 * <p>Readers, all of the same objects:
 * <ul>
 *   <li>the NVTX sampler in {@link RessGauges}, through {@link CountDelta} and
 *       {@link PerThreadBytesNanos.RateDelta} (delta of the cumulative value per sample);</li>
 *   <li>NodeManager aux-service mode: Hadoop metrics2, through {@link RessMetrics2Source}
 *       (the pattern of Spark's {@code YarnShuffleServiceMetrics});</li>
 *   <li>executor local mode: Spark's MetricsSystem, through a Spark {@code Source} wrapping
 *       {@link #registry()} (the pattern of Spark's {@code ShuffleMetricsSource}).</li>
 * </ul>
 *
 * <p>Writers go through {@link RessGauges}' {@code add*} methods. Every metric below is
 * registered in the static initializer so an idle service reports 0, not nothing.
 */
public final class RessThroughputMetrics {
    private RessThroughputMetrics() {}

    private static final MetricRegistry REGISTRY = new MetricRegistry();

    /** Raw bytes received from executors (IPC ingest). */
    static final Meter INGEST_RAW_BYTES = REGISTRY.meter("ingestRawBytes");
    /** Raw bytes fed through the compressor. */
    static final Meter COMPRESS_RAW_BYTES = REGISTRY.meter("compressRawBytes");
    /** Compressed bytes handed to the disk drain. */
    static final Meter DRAIN_COMP_BYTES = REGISTRY.meter("drainCompBytes");
    /** Compressed bytes this service served to reducers (serve side, any peer). */
    static final Meter SERVE_COMP_BYTES = REGISTRY.meter("serveCompBytes");
    /** Compressed bytes this service gathered for handoff decode (reader side, all sources). */
    static final Meter FETCH_COMP_BYTES = REGISTRY.meter("fetchCompBytes");
    /** Compressed bytes of peer chunks received over the network (reader side). */
    static final Meter FETCH_WIRE_BYTES = REGISTRY.meter("fetchWireBytes");
    /** Sum over peer chunks of dispatch-to-arrival nanos; its rate is the mean chunks in flight. */
    static final Counter FETCH_WIRE_NANOS = REGISTRY.counter("fetchWireNanos");
    /** Sum over peer chunks of nanos queued for fetch-gate (byte budget) admission. */
    static final Counter FETCH_GATE_NANOS = REGISTRY.counter("fetchGateNanos");
    /** Serve side: chunk fetches answered NOT_READY (gate-on-receive; the reader retries). */
    static final Counter SERVE_NOT_READY = REGISTRY.counter("serveNotReady");
    /** Serve side: sum over chunks of stream-registration-to-chunk-ready nanos. */
    static final Counter SERVE_PRODUCE_NANOS = REGISTRY.counter("serveProduceNanos");
    /** Serve side: bytes of chunk responses written, and sum of writeAndFlush-to-done nanos. */
    static final Meter SERVE_WRITE_BYTES = REGISTRY.meter("serveWriteBytes");
    static final Counter SERVE_WRITE_NANOS = REGISTRY.counter("serveWriteNanos");
    /** Serve side: disk-tier body bytes sent with FileChannel.transferTo on the Netty event loop,
     *  and nanos in those calls (a page-cache miss blocks the event loop for the disk read). */
    static final Meter SERVE_DISK_SEND_BYTES = REGISTRY.meter("serveDiskSendBytes");
    static final Counter SERVE_DISK_SEND_NANOS = REGISTRY.counter("serveDiskSendNanos");
    /** Reader side: peer chunk fetches answered NOT_READY and retried. */
    static final Counter FETCH_NOT_READY_RETRIES = REGISTRY.counter("fetchNotReadyRetries");
    /** Netty receive buffers (HostMemoryByteBuf.allocate): free-list hits, misses (including
     *  requests above the largest size class), nanos spent in HostMemoryBuffer.allocate on a miss
     *  (includes waiting for HostAlloc's monitor), and buffers freed because their class was full. */
    static final Counter READ_BUF_HITS = REGISTRY.counter("readBufPoolHits");
    static final Counter READ_BUF_MISSES = REGISTRY.counter("readBufPoolMisses");
    static final Counter READ_BUF_ALLOC_NANOS = REGISTRY.counter("readBufAllocNanos");
    static final Counter READ_BUF_POOL_FULL = REGISTRY.counter("readBufPoolFull");
    /** Decoded bytes copied host-to-device into a reducer's buffer (AcceptInto). */
    static final Meter H2D_BYTES = REGISTRY.meter("h2dBytes");
    /** Sum over AcceptInto calls of H2D copy + stream sync nanos. */
    static final Counter H2D_NANOS = REGISTRY.counter("h2dNanos");
    /** Sum over AcceptInto calls of request-arrival-to-reply nanos (lookup + H2D). */
    static final Counter ACCEPT_NANOS = REGISTRY.counter("acceptNanos");
    /** Decode output (raw) and input (compressed) bytes. */
    static final Meter DECOMPRESS_RAW_BYTES = REGISTRY.meter("decompressRawBytes");
    static final Meter DECOMPRESS_COMP_BYTES = REGISTRY.meter("decompressCompBytes");
    /** Wall ms ingest threads spent blocked on the raw-admission budget. */
    static final Counter INGEST_WAIT_MS = REGISTRY.counter("ingestWaitMs");
    /** Ingest threads currently blocked on the raw-admission budget. */
    static final Counter INGEST_WAITERS = REGISTRY.counter("ingestWaiters");
    /** Shuffle chunks issued and not yet consumed by the reduce reader. */
    static final Counter OUTSTANDING_CHUNKS = REGISTRY.counter("outstandingChunks");

    /** Codec-only bytes and nanos, per compressor thread. */
    static final PerThreadBytesNanos COMPRESS_CODEC = new PerThreadBytesNanos();
    /** Page-cache write bytes and writev nanos, per disk thread. */
    static final PerThreadBytesNanos DISK_WRITE = new PerThreadBytesNanos();
    /** Codec-only decompressed (raw) bytes and nanos, per decode thread. */
    static final PerThreadBytesNanos DECOMPRESS_CODEC = new PerThreadBytesNanos();

    static {
        REGISTRY.register("compressCodecBytes", (Gauge<Long>) COMPRESS_CODEC::totalBytes);
        REGISTRY.register("compressCodecNanos", (Gauge<Long>) COMPRESS_CODEC::totalNanos);
        REGISTRY.register("diskWriteBytes", (Gauge<Long>) DISK_WRITE::totalBytes);
        REGISTRY.register("diskWriteNanos", (Gauge<Long>) DISK_WRITE::totalNanos);
        REGISTRY.register("decompressCodecBytes", (Gauge<Long>) DECOMPRESS_CODEC::totalBytes);
        REGISTRY.register("decompressCodecNanos", (Gauge<Long>) DECOMPRESS_CODEC::totalNanos);
        REGISTRY.register("serveTierMemBytes", (Gauge<Long>) RessMetrics::tierMemBytes);
        REGISTRY.register("serveTierDiskBytes", (Gauge<Long>) RessMetrics::tierDiskBytes);
        REGISTRY.register("serveTierRawBytes", (Gauge<Long>) RessMetrics::tierRawBytes);
        REGISTRY.register("importedDeviceBytes", (Gauge<Long>) RessGauges::importedDeviceBytes);
        REGISTRY.register("importedDeviceBytesPeak",
            (Gauge<Long>) RessGauges::importedDeviceBytesPeak);
    }

    /** The registry every reader uses. */
    public static MetricRegistry registry() {
        return REGISTRY;
    }

    /** Register (or replace) a gauge backed by a supplier owned elsewhere. */
    static synchronized void registerGauge(String name, LongSupplier supplier) {
        REGISTRY.remove(name);
        REGISTRY.register(name, (Gauge<Long>) supplier::getAsLong);
    }

    /**
     * Reader-side delta of a cumulative count. Each reader owns its own instance, so readers
     * never interfere and the underlying metric is never reset. Not thread-safe; one reader.
     */
    public static final class CountDelta {
        private final Counting source;
        private long last;

        public CountDelta(Counting source) {
            this.source = source;
            this.last = source.getCount();
        }

        /** Count added since the previous call (or since construction). */
        public long next() {
            long now = source.getCount();
            long d = now - last;
            last = now;
            return d;
        }
    }

    /**
     * Cumulative bytes and nanos per thread. The NVTX codec and page-cache gauges are the SUM over
     * threads of each thread's bytes / its own busy seconds, which needs per-thread values; the
     * registry exposes the totals as gauges, both read from these same accumulators.
     */
    public static final class PerThreadBytesNanos {
        private static final class Acc {
            final AtomicLong bytes = new AtomicLong();
            final AtomicLong nanos = new AtomicLong();
        }

        private final ConcurrentHashMap<Long, Acc> byThread = new ConcurrentHashMap<>();

        public void add(long bytes, long nanos) {
            Acc a = byThread.computeIfAbsent(Thread.currentThread().getId(), k -> new Acc());
            a.bytes.addAndGet(bytes);
            a.nanos.addAndGet(nanos);
        }

        public long totalBytes() {
            long s = 0L;
            for (Acc a : byThread.values()) s += a.bytes.get();
            return s;
        }

        public long totalNanos() {
            long s = 0L;
            for (Acc a : byThread.values()) s += a.nanos.get();
            return s;
        }

        public RateDelta newRateDelta() {
            return new RateDelta();
        }

        /** One reader's view: per-thread deltas since its previous call. Not thread-safe. */
        public final class RateDelta {
            private final Map<Long, long[]> last = new HashMap<>();

            private RateDelta() {
                for (Map.Entry<Long, Acc> e : byThread.entrySet()) {
                    last.put(e.getKey(),
                        new long[] { e.getValue().bytes.get(), e.getValue().nanos.get() });
                }
            }

            /** Sum over threads of (bytes added / nanos added) since the previous call, in MB/s. */
            public double nextSumMBs() {
                double sum = 0.0;
                for (Map.Entry<Long, Acc> e : byThread.entrySet()) {
                    long b = e.getValue().bytes.get();
                    long n = e.getValue().nanos.get();
                    long[] prev = last.computeIfAbsent(e.getKey(), k -> new long[2]);
                    long db = b - prev[0];
                    long dn = n - prev[1];
                    prev[0] = b;
                    prev[1] = n;
                    if (dn > 0L) sum += (db / 1_000_000.0) / (dn / 1_000_000_000.0);
                }
                return sum;
            }
        }
    }
}
