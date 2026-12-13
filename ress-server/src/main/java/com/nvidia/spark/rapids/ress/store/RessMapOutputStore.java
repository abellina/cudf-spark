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
import com.nvidia.spark.rapids.ress.metrics.RessCompressionStats;
import com.nvidia.spark.rapids.ress.metrics.RessLife;

import java.io.Closeable;
import java.util.Iterator;
import java.util.Map;
import java.util.TreeMap;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.logging.Logger;

/**
 * Store for the map outputs that executors write to RESS. There is one per RESS service: per
 * NodeManager when RESS runs as a YARN auxiliary service, per executor in local mode.
 *
 * <p>A batch is written as:
 * <pre>
 * MapOutputBatchWrite w = store.beginBatch(...); // registers the batch, borrows the slab
 * copy the batch into w.slab()                   // the caller's device-to-host copy
 * w.commit();                                    // or w.abort(cause) if anything failed
 * </pre>
 * The caller copies by CUDA IPC (YARN auxiliary service) or by a local device-to-host copy
 * (local mode). From {@link MapOutputBatchWrite#commit} on, the write runs compression
 * ({@link RessPartitionGroupedCompressor}) into {@link CompressedBlockCache}, the drains to a
 * per-(map, batch) {@code .cdata} file ({@link RessDiskSink}), and its own finalize. Drained
 * blocks leave memory as the block cache evicts them.
 *
 * <p>Owns the registry of {@link MapOutput}s: created by {@link #beginBatch} or {@link #sealMap},
 * removed by {@link #removeShuffle} or {@link #removeApp}.
 *
 * <p>Each task attempt writes its own map output. With the default protocol Spark's mapId is the
 * task attempt id, so two attempts of a map never share a {@link MapOutputId}. With
 * {@code spark.shuffle.useOldFetchProtocol=true} the mapId is the partition id, the same for every
 * attempt, so each {@link MapOutput} records the attempt that wrote it: a batch or SealMap from a
 * newer attempt removes the older attempt's map output and starts a new one, and one from an older
 * attempt is rejected. Without speculation a map is retried only after its previous attempt
 * failed, so the newest attempt is the one whose MapStatus the driver registers.
 *
 * <p>Thread-safe. A fetch arriving before all of a map's batches commit blocks on that map's
 * output {@link CompletableFuture}.
 */
public class RessMapOutputStore implements Closeable {

    private static final Logger LOG = Logger.getLogger(RessMapOutputStore.class.getName());

    // ---- Registry ----

    /** One map output per (appId, shuffleId, mapId), the only index of a map's batches. It is
     *  created on the map's first batch or SealMap, and removed at removeApp or removeShuffle. */
    private final ConcurrentHashMap<MapOutputId, MapOutput> mapOutputs =
        new ConcurrentHashMap<>();

    // ---- Parts ----

    private final RessFileManager fileManager;

    /** The compressed blocks in host memory: the pageable pool, allocation and eviction. */
    private final CompressedBlockCache blockCache;

    /** Compresses each committed batch. */
    private final RessPartitionGroupedCompressor compressor;

    /** Write-cost stats, logged and dropped at removeShuffle and removeApp. */
    private final RessCompressionStats compressionStats;

    /** The parts every write goes through. */
    private final WritePipeline pipeline;

    /** The parts are built, started and closed by the caller (the bench, or the RESS service).
     *  The store uses them and closes none of them. */
    public RessMapOutputStore(RessFileManager fileManager, CompressedBlockCache blockCache,
                              RessPartitionGroupedCompressor compressor, RessDiskSink diskSink,
                              IngestBudget ingestBudget, RessCompressionStats compressionStats,
                              RessConf conf) {
        this.fileManager = fileManager;
        this.blockCache = blockCache;
        this.compressor = compressor;
        this.compressionStats = compressionStats;
        this.pipeline = new WritePipeline(ingestBudget, compressor,
            conf.diskSinkDisabled() ? null : diskSink, blockCache, compressionStats);
    }

    // ---- Writing ----

    /**
     * Register one batch of a map output and borrow its ingest slab, blocking while the ingest
     * budget is exhausted. The caller copies the batch into {@link MapOutputBatchWrite#slab}
     * and calls {@link MapOutputBatchWrite#commit}, or {@link MapOutputBatchWrite#abort}. An
     * empty batch gets no slab and is finished here. If the borrow throws, the write has
     * aborted itself.
     */
    public MapOutputBatchWrite beginBatch(
            String appId, String execId, int shuffleId, long mapId, long attemptId,
            int batchIndex, boolean isFinalBatch,
            int numPartitions, long[] partitionOffsets, boolean[] hasRows) {
        long arrivedNs = System.nanoTime();
        validatePartitionOffsets(numPartitions, partitionOffsets);
        MapOutput map = getOrCreate(appId, execId, shuffleId, mapId, attemptId, numPartitions);
        long totalBytes = partitionOffsets[numPartitions];

        // A duplicate batch RPC reuses the existing batch.
        MapOutputBatch batch = map.addBatch(batchIndex, partitionOffsets, hasRows);
        RessLife.event(RessLife.batch(shuffleId, mapId, batchIndex), "INGESTED",
            "parts=" + numPartitions + " raw=" + totalBytes);
        if (isFinalBatch) {
            map.recordNumBatches(batchIndex + 1);
        }
        return MapOutputBatchWrite.begin(batch, pipeline, arrivedNs);
    }

    /**
     * SealMap: the map is made of batches 0..numBatches-1 (0 = no batches). Records the count and
     * seals the map if every counted batch is already serveable. {@code execId} and
     * {@code numPartitions} are used only when SealMap is the map's first message, for a map
     * with no batches.
     */
    public void sealMap(
            String appId, String execId, int shuffleId, long mapId, long attemptId,
            int numBatches, int numPartitions) {
        getOrCreate(appId, execId, shuffleId, mapId, attemptId, numPartitions)
            .markFinal(numBatches);
    }

    private static void validatePartitionOffsets(int numPartitions, long[] partitionOffsets) {
        if (partitionOffsets == null || partitionOffsets.length != numPartitions + 1) {
            throw new IllegalArgumentException(
                "partition offsets length mismatch: numPartitions=" + numPartitions
                    + " offsets=" + (partitionOffsets == null ? 0 : partitionOffsets.length));
        }
        if (partitionOffsets[0] != 0L) {
            throw new IllegalArgumentException(
                "partition offsets must start at zero, got " + partitionOffsets[0]);
        }
        for (int p = 0; p < numPartitions; p++) {
            if (partitionOffsets[p + 1] < partitionOffsets[p]) {
                throw new IllegalArgumentException(String.format(
                    "partition offsets must be non-decreasing at %d: %d < %d",
                    p + 1, partitionOffsets[p + 1], partitionOffsets[p]));
            }
        }
    }

    // ---- Registry access ----

    static MapOutputId key(String appId, int shuffleId, long mapId) {
        return new MapOutputId(appId, shuffleId, mapId);
    }

    /** The registered state for (appId, shuffleId, mapId), or null. */
    MapOutput lookup(String appId, int shuffleId, long mapId) {
        return mapOutputs.get(key(appId, shuffleId, mapId));
    }

    /** The map output of {@code attemptId}, created on its first message (a batch or SealMap).
     *  A registered map output of an older attempt is removed first: its batches were sized and
     *  split for that attempt's data, and must not receive this attempt's. A message from an
     *  attempt older than the registered one is rejected.
     *  @throws IllegalStateException for a message from an older attempt */
    private MapOutput getOrCreate(
            String appId, String execId, int shuffleId, long mapId, long attemptId,
            int numPartitions) {
        MapOutputId key = key(appId, shuffleId, mapId);
        while (true) {
            AtomicBoolean created = new AtomicBoolean(false);
            MapOutput map = mapOutputs.computeIfAbsent(key, id -> {
                created.set(true);
                return new MapOutput(fileManager, blockCache, id, execId, attemptId,
                    numPartitions);
            });
            if (created.get()) {
                map.lifeCreated();
            }
            long registered = map.attemptId();
            if (registered == attemptId) {
                return map;
            }
            if (attemptId < registered) {
                throw new IllegalStateException(String.format(
                    "[RESS] map output of a newer attempt is registered: %s, rejected message "
                        + "from attempt=%d exec=%s", map.describe(), attemptId, execId));
            }
            if (mapOutputs.remove(key, map)) {
                LOG.warning(String.format(
                    "[RESS] attempt=%d exec=%s replaces the map output of the older attempt: %s",
                    attemptId, execId, map.describe()));
                map.cleanup(new IllegalStateException(
                    "[RESS] map output replaced by attempt " + attemptId + ": " + map.describe()));
                afterRemoval(1);
            }
        }
    }

    // ---- Removal ----

    /** Remove every map output of an application (ApplicationRemoved), and its app dir.
     *  Returns the number of map outputs removed. */
    public int removeApp(String appId) {
        IllegalStateException cause = new IllegalStateException(
            "[RESS] map output cleanup: app=" + appId);

        int removed = 0;
        Iterator<Map.Entry<MapOutputId, MapOutput>> it =
            mapOutputs.entrySet().iterator();
        while (it.hasNext()) {
            Map.Entry<MapOutputId, MapOutput> e = it.next();
            if (!e.getKey().appId.equals(appId)) {
                continue;
            }
            it.remove();
            e.getValue().cleanupForAppRemoval(cause);
            removed++;
        }
        afterRemoval(removed);
        compressionStats.removeApp(appId);
        fileManager.removeApp(appId);
        return removed;
    }

    /** Remove every map output of (appId, shuffleId) owned by this RESS, whichever executor on
     *  this host ingested it. Returns the number removed. */
    public int removeShuffle(String appId, int shuffleId) {
        int removed = 0;
        for (MapOutputId k : mapOutputs.keySet()) {
            if (!(k.appId.equals(appId) && k.shuffleId == shuffleId)) {
                continue;
            }
            MapOutput state = mapOutputs.remove(k);
            if (state != null) {
                state.cleanup(new IllegalStateException(
                    "[RESS] map output cleanup: shuffle=" + shuffleId + " map=" + k.mapId));
                removed++;
            }
        }

        afterRemoval(removed);
        compressionStats.removeShuffle(appId, shuffleId);
        return removed;
    }

    /** The removed maps' mem slots are released, so their eviction-queue nodes are stale: drop
     *  them, or they pin torn-down batches and slow every evict. Their queued compress groups
     *  are cancelled now, so their slabs go back to the ingest budget without waiting for a
     *  compressor thread. */
    private void afterRemoval(int removed) {
        if (removed > 0) {
            blockCache.removeStaleGroups();
            compressor.dropCancelled();
        }
    }

    // ---- Gauges ----

    /** Per-shuffle residency sorted by shuffleId: long[3] {compressedMemBytes, diskBytes,
     *  batchCount}. A block on disk and still in memory counts in both columns. */
    public TreeMap<Integer, long[]> snapshotPerShuffleBytes() {
        TreeMap<Integer, long[]> out = new TreeMap<>();
        for (MapOutput map : mapOutputs.values()) {
            map.addTierBytes(out.computeIfAbsent(map.shuffleId(), k -> new long[3]));
        }
        return out;
    }

    public long getPageableCompressedLiveBytes() {
        return blockCache.allocatedBytes();
    }

    public long getPageableCompressedPeakBytes() {
        return blockCache.peakBytes();
    }

    /** The block cache's limit: maxCompressedCachedMB, or the pool's size if smaller. */
    public long getPageableCompressedPoolBytes() {
        return blockCache.limitBytes();
    }

    // ---- Shutdown ----

    /** Release every map's blocks still in memory. The owner closes the compressor and the
     *  disk sink before this, so nothing is compressing or writing, and the block cache after. */
    @Override
    public void close() {
        for (MapOutput state : mapOutputs.values()) {
            state.releaseSlots();
        }
    }
}
