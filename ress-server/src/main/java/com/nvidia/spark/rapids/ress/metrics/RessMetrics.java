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

import java.util.concurrent.atomic.AtomicLong;

/** Process-wide counters of the RESS store that are not in {@link RessThroughputMetrics}. */
public final class RessMetrics {

    private RessMetrics() {}

    /** Compressed bytes handed to the disk sink and not yet written (or failed). */
    private static final AtomicLong pendingDrainBytes = new AtomicLong();

    public static void addPendingDrainBytes(long delta) {
        pendingDrainBytes.addAndGet(delta);
    }

    public static long pendingDrainBytes() {
        return pendingDrainBytes.get();
    }

    // ---- Serve tiers ----

    // One hit per block served, by tier.
    private static final AtomicLong tierMemHits   = new AtomicLong();
    private static final AtomicLong tierDiskHits  = new AtomicLong();
    private static final AtomicLong tierMemBytes  = new AtomicLong();
    private static final AtomicLong tierDiskBytes = new AtomicLong();

    // Raw (uncompressed ingest slab) serves, handoff path only.
    private static final AtomicLong tierRawHits   = new AtomicLong();
    private static final AtomicLong tierRawBytes  = new AtomicLong();

    public static void recordTierMemHit(long bytes) {
        tierMemHits.incrementAndGet();
        if (bytes > 0) tierMemBytes.addAndGet(bytes);
    }

    public static void recordTierRawHit(long bytes) {
        tierRawHits.incrementAndGet();
        if (bytes > 0) tierRawBytes.addAndGet(bytes);
    }

    public static void recordTierDiskHit(long bytes) {
        tierDiskHits.incrementAndGet();
        if (bytes > 0) tierDiskBytes.addAndGet(bytes);
    }

    public static long tierMemBytes()  { return tierMemBytes.get(); }
    public static long tierDiskBytes() { return tierDiskBytes.get(); }
    public static long tierRawBytes()  { return tierRawBytes.get(); }

    private static final AtomicLong maxNettyPinnedDirect = new AtomicLong();

    /** Record the current Netty direct byte count. Returns the running peak. */
    public static long observeNettyPinnedDirect(long bytes) {
        return maxNettyPinnedDirect.accumulateAndGet(bytes, Math::max);
    }

    /** Snapshot of the serve-tier counters. Each is read once, not atomically across counters. */
    public static Snapshot snapshot() {
        Snapshot s = new Snapshot();
        s.tierMemHits   = tierMemHits.get();
        s.tierDiskHits  = tierDiskHits.get();
        s.tierMemBytes  = tierMemBytes.get();
        s.tierDiskBytes = tierDiskBytes.get();
        s.tierRawHits   = tierRawHits.get();
        s.tierRawBytes  = tierRawBytes.get();
        return s;
    }

    /** Plain value object for the [RESS] mem log line. */
    public static final class Snapshot {
        public long tierMemHits;
        public long tierDiskHits;
        public long tierMemBytes;
        public long tierDiskBytes;
        public long tierRawHits;
        public long tierRawBytes;
    }
}
