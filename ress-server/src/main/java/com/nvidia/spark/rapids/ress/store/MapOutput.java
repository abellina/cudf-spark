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
import com.nvidia.spark.rapids.ress.RessShuffleService;
import com.nvidia.spark.rapids.ress.codec.RessCodec;
import com.nvidia.spark.rapids.ress.codec.RessCompressor;
import com.nvidia.spark.rapids.ress.memory.HostMemoryByteBuf;
import com.nvidia.spark.rapids.ress.memory.MultiTierManagedBuffer;
import com.nvidia.spark.rapids.ress.memory.ServeFileChannels;
import com.nvidia.spark.rapids.ress.metrics.RessCompressionStats;
import com.nvidia.spark.rapids.ress.metrics.RessLife;
import com.nvidia.spark.rapids.ress.metrics.RessMetrics;

import ai.rapids.cudf.HostMemoryBuffer;
import io.netty.buffer.ByteBuf;
import io.netty.buffer.Unpooled;
import org.apache.spark.network.buffer.ManagedBuffer;

import java.io.File;
import java.util.ArrayList;
import java.util.Iterator;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.TreeMap;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.ConcurrentSkipListMap;
import java.util.concurrent.atomic.AtomicInteger;

/**
 * One map output, keyed by (appId, shuffleId, mapId): its {@link MapOutputBatch}es, each served
 * per partition from the compressed-mem or compressed-disk tier.
 *
 * <p>Lifecycle: the state is registered (refs = 1), then batches are added and compressed. The
 * batch count is recorded (SealMap or a final batch). Once every batch is in memory or on disk,
 * {@link #trySeal} completes {@link #outputFuture}. When refs reaches 0, {@link #release}
 * unlinks the .cdata files.
 */
final class MapOutput {

    // ---- Identity ----

    /** (appId, shuffleId, mapId), the store's key for this map. */
    private final MapOutputId id;

    /** Executor that produced this map. Its registered dirs hold the .cdata files. */
    private final String execId;

    /** Spark task attempt id (taskAttemptId) of the attempt whose batches this holds. Under
     *  spark.shuffle.useOldFetchProtocol=true the mapId is the partition id, the same for every
     *  attempt, so the store replaces this map output when a newer attempt sends a batch. */
    private final long attemptId;

    private final int numPartitions;

    // ---- Services ----

    /** Resolves and cleans this map's .cdata paths. */
    private final RessFileManager fileManager;

    /** Holds this map's compressed blocks. */
    private final CompressedBlockCache blockCache;

    // ---- Batches ----

    private final ConcurrentSkipListMap<Integer, MapOutputBatch> batches =
        new ConcurrentSkipListMap<>();

    /** -1 until the batch count is known (SealMap, or a data batch tagged final), then the
     *  number of batches 0..n-1 that make up the map. 0 is a map with no batches. It is written
     *  under this object's monitor, and is volatile because the fast path reads it without the
     *  lock. */
    private volatile int numBatches = -1;

    // ---- Lifecycle ----

    /** Starts at 1, the registration reference, which removeShuffle or removeApp releases. Each
     *  in-flight batch holds one more reference. {@link #release} unlinks the files when the count
     *  reaches 0. */
    private final AtomicInteger refs = new AtomicInteger(1);

    /** Set by {@link #cleanup} and {@link #cleanupForAppRemoval}. Queued compression groups
     *  discard themselves once it is set. */
    private volatile boolean removed;

    /** Set by {@link #cleanupForAppRemoval}: the executor dirs' owner deletes the .cdata files,
     *  so the last reference does not unlink them. */
    private volatile boolean filesLeftToDirOwner;

    /** Completed by {@link #trySeal}, or failed by {@link #failOutput} on tear-down. */
    private final CompletableFuture<MapOutput> outputFuture = new CompletableFuture<>();

    /** Created by the writer's first beginBatch, so numPartitions is known. */
    MapOutput(RessFileManager fileManager, CompressedBlockCache blockCache, MapOutputId id,
              String execId, long attemptId, int numPartitions) {
        this.fileManager = fileManager;
        this.blockCache = blockCache;
        this.id = id;
        this.execId = execId;
        this.attemptId = attemptId;
        this.numPartitions = numPartitions;
    }

    /** Task attempt id of the attempt that wrote this map output. */
    long attemptId() {
        return attemptId;
    }

    // ---- Identity ----

    /** {@code shuffle=S map=M}, for log lines. */
    String describe() {
        return "shuffle=" + id.shuffleId + " map=" + id.mapId + " attempt=" + attemptId;
    }

    /** This map's .cdata file for {@code batchIndex}, in its executor's registered dirs. Use
     *  {@link MapOutputBatch#cdataFile}. */
    File cdataFile(int batchIndex) {
        return fileManager.partFileCompressedBatch(id.appId, execId, id.shuffleId, id.mapId,
            attemptId, batchIndex);
    }

    // ---- Batches ----

    /** Add batch {@code batchIndex}, or return the existing one (a duplicate RPC).
     *  {@code partitionOffsets} holds numPartitions + 1 offsets. {@code hasRows} may be null,
     *  see {@link MapOutputBatch}. */
    MapOutputBatch addBatch(int batchIndex, long[] partitionOffsets, boolean[] hasRows) {
        return batches.computeIfAbsent(batchIndex,
            i -> new MapOutputBatch(this, i, partitionOffsets, hasRows));
    }

    /** Return every batch's compressed-mem slots. */
    void releaseSlots() {
        for (MapOutputBatch be : batches.values()) {
            blockCache.releaseSlotsFor(be);
        }
    }

    /** Compressed bytes of every batch of this map. Call once the map has sealed. */
    long compressedBytes() {
        long total = 0L;
        for (MapOutputBatch e : batches.values()) {
            total += e.compressedBytes();
        }
        return total;
    }

    // ---- Lifecycle: references, removal, output future and seal ----

    /** Take a reference. Returns false if refs already reached 0 (the state must not be used). */
    boolean retain() {
        while (true) {
            int n = refs.get();
            if (n <= 0) return false;
            if (refs.compareAndSet(n, n + 1)) return true;
        }
    }

    /** Drop a reference. The last one unlinks this map's .cdata files, unless the map was
     *  removed with its app. */
    void release() {
        if (refs.decrementAndGet() == 0 && !filesLeftToDirOwner) {
            unlinkFiles();
        }
    }

    /** Unlink this map's .cdata files. Called once, when refs reaches 0. */
    private void unlinkFiles() {
        Set<Integer> batchKeys = batches.keySet();
        int[] batchIdx = new int[batchKeys.size()];
        int bki = 0;
        for (Integer k : batchKeys) batchIdx[bki++] = k;
        fileManager.unlinkCdataFiles(id.appId, execId, id.shuffleId, id.mapId, attemptId,
            batchIdx);
    }

    /** Tear down this state once it is out of the store's registry (removeShuffle): mark it
     *  removed, release its mem slots, fail its output future, and drop the registration
     *  reference. Each committed batch holds its own reference until its write finalizes, and
     *  the last reference unlinks the .cdata files. */
    void cleanup(Throwable cause) {
        tearDown("REMOVED", null, cause);
    }

    /** Tear down this state at removeApp: as {@link #cleanup}, but the .cdata files are left to
     *  the executor dirs' owner (YARN, or DiskBlockManager in local mode), which deletes them at
     *  app end. */
    void cleanupForAppRemoval(Throwable cause) {
        filesLeftToDirOwner = true;
        tearDown("REMOVED", "app", cause);
    }

    private void tearDown(String event, String detail, Throwable cause) {
        lifeTable();
        RessLife.event(lifeMap(), event, detail);
        removed = true;
        failOutput(cause);
        failAllRangeWaiters(cause);
        releaseSlots();
        release();
    }

    /** Release {@code batch}'s blocks still in memory if this map was removed. Removal releases
     *  the blocks published until then. A group that was already compressing publishes its
     *  blocks after that, so its write calls this at finalize, when no group or drain of the
     *  batch is running. */
    void releaseLateSlots(MapOutputBatch batch) {
        if (removed) {
            blockCache.releaseSlotsFor(batch);
        }
    }

    boolean isRemoved() {
        return removed;
    }

    /** Fail the output future so anything chained on it fails instead of hanging. Idempotent. */
    boolean failOutput(Throwable cause) {
        return outputFuture.completeExceptionally(cause);
    }

    /** Whether trySeal or failOutput has fired. Lock-free. */
    boolean isOutputDone() {
        return outputFuture.isDone();
    }

    /** True if the output future failed (tear-down), as opposed to a clean seal. */
    boolean isOutputFailed() {
        return outputFuture.isCompletedExceptionally();
    }

    /** Run {@code r} once the output future completes: sealed, or failed. It runs
     *  synchronously if the future is already complete. */
    void onOutputDone(Runnable r) {
        outputFuture.whenComplete((v, t) -> r.run());
    }

    /** Record the batch count (SealMap) and seal if ready. A duplicate is a no-op. */
    void markFinal(int numBatches) {
        if (!recordNumBatches(numBatches)) return;

        // If not ready yet, a later batch completion seals it.
        trySeal();
    }

    /** Set {@link #numBatches} once. Returns false for a duplicate. */
    synchronized boolean recordNumBatches(int n) {
        if (numBatches >= 0) return false;
        numBatches = n;

        // Waiters could not complete before the count was known.
        signalRangeWaiters(-1);
        return true;
    }

    /** Complete the output future if {@link #readyToSeal}. Idempotent, and one caller wins. */
    void trySeal() {
        if (readyToSeal() && outputFuture.complete(this)) {
            RessLife.event(lifeMap(), "SEALED", null);
        }
    }

    /** True if the batch count is known and every partition of batches 0..numBatches-1 is
     *  serveable. Does not wait for the disk drain. */
    private synchronized boolean readyToSeal() {
        return numBatches >= 0 && allBatchesReady(0, numPartitions);
    }

    /** True if every non-empty (partition, batch) in [start, end) is in compressed-mem or
     *  compressed-disk for batches 0..numBatches-1. Requires {@code numBatches >= 0}. */
    private boolean allBatchesReady(int startReduceId, int endReduceId) {
        for (int b = 0; b < numBatches; b++) {
            MapOutputBatch e = batches.get(b);
            if (e == null || e.numPartitions() == 0) return false;
            if (!e.rangeReady(startReduceId, endReduceId)) return false;
        }
        return true;
    }

    // ---- Logging and diagnostics ----

    String lifeMap() {
        return RessLife.map(id.shuffleId, id.mapId);
    }

    String lifeBatch(int batchIndex) {
        return RessLife.batch(id.shuffleId, id.mapId, batchIndex);
    }

    void lifeCreated() {
        RessLife.event(lifeMap(), "CREATED", "parts=" + numPartitions);
    }

    void lifeTable() {
        RessLife.table(lifeMap(), lifeTableSummary());
    }

    /** One line per batch for [RESS_TABLE], e.g. "  b0: mem=200 disk=200 empty=0 notReady=0
     *  np=200". A partition can count in both mem and disk, and notReady counts non-empty
     *  partitions in neither tier. */
    String lifeTableSummary() {
        StringBuilder sb = new StringBuilder();
        for (MapOutputBatch e : new TreeMap<>(batches).values()) {
            if (sb.length() > 0) sb.append('\n');
            sb.append("  b").append(e.batchIndex()).append(": ").append(e.tierSummary());
        }
        return sb.toString();
    }

    void recordWriteCost(RessCompressionStats stats, long compMs, long queueMs, long codecMs,
                         long fileWriteMs, long rawBytes, long compressedBytes) {
        stats.recordMapWriteCost(id.appId, id.shuffleId, id.mapId, numPartitions, compMs, queueMs,
            codecMs, fileWriteMs, rawBytes, compressedBytes);
    }

    // ---- Identity accessors ----

    String appId() {
        return id.appId;
    }

    int shuffleId() {
        return id.shuffleId;
    }

    long mapId() {
        return id.mapId;
    }

    /** Batch {@code batchIndex}, or null. */
    MapOutputBatch batch(int batchIndex) {
        return batches.get(batchIndex);
    }

    /** Add tier residency into {@code out} = {compressedMemBytes, diskBytes, batchCount}. A
     *  block on disk and still in memory counts in both. */
    void addTierBytes(long[] out) {
        for (MapOutputBatch b : batches.values()) {
            out[2] += 1;
            b.addTierBytes(out);
        }
    }

    // ---- Serving ----
    // A served buffer holds a reference on this map ({@link #retain}) until the transport
    // releases it, so the .cdata files outlive every serve. Each (partition, batch) block is
    // read from the first tier that has it: raw slab (handoff reader only), compressed memory,
    // then disk.

    /** Drops a serve's reference on this map. */
    private final Runnable serveOnRelease = this::release;

    /** Codec algo byte written into handoff block headers, read once from the service conf. */
    static final class HandoffAlgo {

        /** True when the handoff reader is in use (spark.rapids.ress.reader.defaultApi=false):
         *  every served block carries the 17-byte header. */
        static final boolean HEADERS;
        static final byte ALGO;
        /** The configured codec, used only for its worst-case output size. Null without a conf. */
        static final RessCodec CODEC;

        static {

            // No started service (a store unit test): headerless, as the stock reader expects.
            RessConf c = RessShuffleService.confOrNull();
            HEADERS = c != null && !c.readerDefaultApi();
            ALGO = c == null ? RessCompressor.ALGO_NONE : RessCompressor.algoOf(c.compressAlgo());
            CODEC = c == null ? null : RessCodec.fromConf(c);
        }
    }

    /**
     * Upper bound on the bytes an uncompressed block of {@code rawLen} bytes can take on the wire.
     *
     * <p>Chunk sizes are planned when the fetch request arrives, but each block's bytes are chosen
     * later, when the chunk is built: the raw slab if the block is still uncompressed then
     * ({@link #appendHandoffBlock} serves it with ALGO_NONE at {@code rawLen} bytes), or the
     * compressed block if compression finished in between. Compression is not guaranteed to
     * shrink a block -- the codec bound ({@link RessCodec#maxCompressedLength}) is larger than
     * {@code rawLen}, and the compressed block is published whatever its size -- so neither
     * {@code 0} nor {@code rawLen} is a safe size for an uncompressed block. Undercounting here
     * let the serve pack many uncompressed maps into one chunk past the 2 GiB frame limit.
     */
    static long uncompressedBlockBound(long rawLen) {
        RessCodec codec = HandoffAlgo.CODEC;
        // A block over 2 GiB cannot go through the int-sized codec API, so it is never compressed.
        if (codec == null || rawLen > Integer.MAX_VALUE) return rawLen;
        return Math.max(rawLen, codec.maxCompressedLength((int) rawLen));
    }

    /**
     * Wire bytes of block (p, b) for chunk planning: the exact compressed length once the block
     * is compressed (that length is what any tier serves from then on), otherwise
     * {@link #uncompressedBlockBound}. Plus the per-block header.
     */
    private static long plannedBlockWireBytes(MapOutputBatch b, int p, long h) {
        int compLen = b.compressedLen(p);
        if (compLen > 0) return h + compLen;
        return h + uncompressedBlockBound(b.rawLength(p));
    }

    /**
     * A {@link ManagedBuffer} for partitions [start, end), each (partition, batch) block in that
     * order. Returns null if this map is torn down, and a 0-byte buffer for an empty range.
     */
    ManagedBuffer serveRange(int startReduceId, int endReduceId, boolean sendLog,
                             ServeFileChannels fileChannels) {
        if (!retain()) return null;
        try {
            List<MultiTierManagedBuffer.BodyChunk> chunks = HandoffAlgo.HEADERS
                ? buildHandoffChunks(startReduceId, endReduceId, fileChannels)
                : buildBodyChunks(startReduceId, endReduceId, fileChannels);
            if (chunks == null || chunks.isEmpty()) {
                chunks = new ArrayList<>(1);
                chunks.add(HandoffAlgo.HEADERS ? handoffEmptyChunk() : emptyChunk());
            }
            return MultiTierManagedBuffer.ofBodyChunks(chunks, serveOnRelease, sendLog);
        } catch (Throwable t) {
            release();
            throw t;
        }
    }

    /**
     * Append the range's chunks to a caller-owned aggregate fetch. Returns the release hook the
     * caller runs when the aggregate buffer is released, or null if this map is torn down.
     */
    Runnable appendRangeChunks(int startReduceId, int endReduceId,
                               List<MultiTierManagedBuffer.BodyChunk> out,
                               ServeFileChannels fileChannels) {
        if (!retain()) return null;
        boolean success = false;
        try {
            List<MultiTierManagedBuffer.BodyChunk> chunks =
                buildHandoffChunks(startReduceId, endReduceId, fileChannels);
            if (chunks != null && !chunks.isEmpty()) {
                out.addAll(chunks);
            } else {
                out.add(handoffEmptyChunk());
            }
            success = true;
            return serveOnRelease;
        } finally {
            if (!success) {
                release();
            }
        }
    }

    /** Header-prefixed chunks for the handoff reader. Throws if a non-empty block is in no
     *  tier. Null for an empty range. */
    private List<MultiTierManagedBuffer.BodyChunk> buildHandoffChunks(
            int startReduceId, int endReduceId, ServeFileChannels fileChannels) {
        List<MultiTierManagedBuffer.BodyChunk> chunks =
            new ArrayList<>(Math.max(0, endReduceId - startReduceId));
        try {
            for (int p = startReduceId; p < endReduceId; p++) {
                for (MapOutputBatch b : batches.values()) {
                    appendHandoffBlock(p, b, chunks, fileChannels);
                }
            }
        } catch (Throwable t) {
            MultiTierManagedBuffer.releaseUnservedChunks(chunks);
            throw t;
        }
        return chunks.isEmpty() ? null : chunks;
    }

    /** Headerless chunks for the stock reader. Throws if a non-empty block is in no compressed
     *  tier. Null for an empty range. */
    private List<MultiTierManagedBuffer.BodyChunk> buildBodyChunks(
            int startReduceId, int endReduceId, ServeFileChannels fileChannels) {
        List<MultiTierManagedBuffer.BodyChunk> chunks =
            new ArrayList<>(Math.max(0, endReduceId - startReduceId));
        try {
            for (int p = startReduceId; p < endReduceId; p++) {
                for (MapOutputBatch b : batches.values()) {
                    appendOneBlock(p, b, chunks, fileChannels);
                }
            }
        } catch (Throwable t) {
            MultiTierManagedBuffer.releaseUnservedChunks(chunks);
            throw t;
        }
        if (chunks.isEmpty()) return null;
        if (RessLife.enabled()) {
            RessLife.event(lifeMap(), "SERVED", "r[" + startReduceId + "," + endReduceId + ") "
                + MultiTierManagedBuffer.serveSummary(chunks));
        }
        return chunks;
    }

    private static MultiTierManagedBuffer.BodyChunk handoffEmptyChunk() {
        return new MultiTierManagedBuffer.MemChunk(
            RessCompressor.buildHeaderBytes(HandoffAlgo.ALGO, 0L, 0L), Unpooled.EMPTY_BUFFER, 0);
    }

    private static MultiTierManagedBuffer.BodyChunk emptyChunk() {
        return new MultiTierManagedBuffer.MemChunk(Unpooled.EMPTY_BUFFER, 0);
    }

    /** Test hook run between the raw-tier pin and the other tiers in {@link #appendHandoffBlock},
     *  where a concurrent compress-done can land. Null outside tests. */
    static volatile Runnable handoffTierGapForTests;

    /**
     * Append the header-prefixed chunk for (partition p, batch b): none for an empty block, and
     * throws if the block is in no tier.
     *
     * <p>Tiers retire in a fixed order: compress-done publishes every partition to compressed
     * memory before the raw slab is unpublished, and eviction takes a block only once it is on
     * disk. Reading raw, then memory, then disk, the reverse of that order, always finds one. The
     * raw slab is pinned first so it stays valid if it is the tier served, and unpinned
     * otherwise.
     */
    private void appendHandoffBlock(int p, MapOutputBatch b,
                                    List<MultiTierManagedBuffer.BodyChunk> chunks,
                                    ServeFileChannels fileChannels) {
        long rawLen = b.rawLength(p);
        if (rawLen <= 0) return;
        ByteBuf rawView = pinRawView(b, p, rawLen);
        try {
            Runnable gap = handoffTierGapForTests;
            if (gap != null) gap.run();

            int compLen = b.compressedLen(p);
            ByteBuf view = compLen > 0 ? b.retainedMemView(p, compLen) : null;
            if (view != null) {
                try {
                    chunks.add(new MultiTierManagedBuffer.MemChunk(
                        RessCompressor.buildHeaderBytes(HandoffAlgo.ALGO, rawLen, compLen),
                        view, compLen));
                } catch (Throwable t) {
                    try { view.release(); } catch (Throwable ignored) {}
                    throw t;
                }
                RessMetrics.recordTierMemHit(compLen);
                return;
            }
            long fileOffset = b.fileOffset(p);
            if (fileOffset >= 0L && compLen > 0) {
                chunks.add(new MultiTierManagedBuffer.DiskChunk(
                    RessCompressor.buildHeaderBytes(HandoffAlgo.ALGO, rawLen, compLen),
                    b.cdataFile(), fileOffset, compLen, fileChannels));
                RessMetrics.recordTierDiskHit(compLen);
                return;
            }
            if (rawView != null) {
                chunks.add(new MultiTierManagedBuffer.MemChunk(
                    RessCompressor.buildHeaderBytes(RessCompressor.ALGO_NONE, rawLen, rawLen),
                    rawView, (int) rawLen));
                rawView = null;
                RessMetrics.recordTierRawHit(rawLen);
                return;
            }
        } finally {
            if (rawView != null) {
                try { rawView.release(); } catch (Throwable ignored) {}
            }
        }
        throw new IllegalStateException(String.format(
            "[RESS] handoff block not serveable shuffle=%d map=%d reduce=%d batch=%d",
            id.shuffleId, id.mapId, p, b.batchIndex()));
    }

    /** A view of p's raw bytes holding its own reference on the ingest slab, or null once the
     *  slab is unpublished (compress-done) or the block is too large for one view. */
    private static ByteBuf pinRawView(MapOutputBatch b, int p, long rawLen) {
        HostMemoryBuffer raw = b.rawSlab;
        if (raw == null || rawLen > Integer.MAX_VALUE) return null;
        try {
            return HostMemoryByteBuf.wrap(raw, b.rawOffset(p), rawLen);
        } catch (RuntimeException closed) {

            // Released between the read above and the reference.
            return null;
        }
    }

    /** {@link #appendHandoffBlock} by batch index, for the split serve. */
    void appendHandoffBlock(int p, int batchIndex,
                            List<MultiTierManagedBuffer.BodyChunk> chunks,
                            ServeFileChannels fileChannels) {
        appendHandoffBlock(p, batchOrThrow(p, batchIndex), chunks, fileChannels);
    }

    /** Append the headerless chunk for (partition p, batch b) from compressed memory or disk:
     *  none for an empty block, and throws if the block is in neither. */
    private void appendOneBlock(int p, MapOutputBatch b,
                                List<MultiTierManagedBuffer.BodyChunk> chunks,
                                ServeFileChannels fileChannels) {
        if (b.rawLength(p) <= 0) return;
        int compLen = b.compressedLen(p);
        ByteBuf view = compLen > 0 ? b.retainedMemView(p, compLen) : null;
        if (view != null) {
            try {
                chunks.add(new MultiTierManagedBuffer.MemChunk(view, compLen));
            } catch (Throwable t) {
                try { view.release(); } catch (Throwable ignored) {}
                throw t;
            }
            RessMetrics.recordTierMemHit(compLen);
            return;
        }
        long fileOffset = b.fileOffset(p);
        if (fileOffset >= 0L && compLen > 0) {
            chunks.add(new MultiTierManagedBuffer.DiskChunk(
                b.cdataFile(), fileOffset, compLen, fileChannels));
            RessMetrics.recordTierDiskHit(compLen);
            return;
        }
        throw new IllegalStateException(String.format(
            "[RESS] block in neither compressed tier shuffle=%d map=%d reduce=%d batch=%d",
            id.shuffleId, id.mapId, p, b.batchIndex()));
    }

    /** {@link #appendOneBlock} by batch index, for the split serve. */
    void appendOneBlock(int p, int batchIndex,
                        List<MultiTierManagedBuffer.BodyChunk> chunks,
                        ServeFileChannels fileChannels) {
        appendOneBlock(p, batchOrThrow(p, batchIndex), chunks, fileChannels);
    }

    /** The split plan listed this batch, so serving without it would drop a block. */
    private MapOutputBatch batchOrThrow(int p, int batchIndex) {
        MapOutputBatch b = batches.get(batchIndex);
        if (b == null) {
            throw new IllegalStateException(String.format(
                "[RESS] split serve: batch missing shuffle=%d map=%d reduce=%d batch=%d",
                id.shuffleId, id.mapId, p, batchIndex));
        }
        return b;
    }

    /** Per-block wire overhead: the 17-byte header in handoff mode, none otherwise. */
    private static long wireHeaderBytes() {
        return HandoffAlgo.HEADERS ? RessCompressor.headerSize() : 0L;
    }

    /** Metadata-only block plan for [start, end): one {@link RessMapOutputServe.SplitBlockRef}
     *  per non-empty (partition, batch), in the order the chunk builders emit them. */
    void appendBlockPlan(int startReduceId, int endReduceId,
                         List<RessMapOutputServe.SplitBlockRef> out) {
        long h = wireHeaderBytes();
        for (int p = startReduceId; p < endReduceId; p++) {
            for (MapOutputBatch b : batches.values()) {
                if (b.rawLength(p) <= 0) continue;
                // Not h + compressedLen(p): that is 0 for a block still uncompressed, which
                // under-sizes the split parts. See plannedBlockWireBytes.
                out.add(new RessMapOutputServe.SplitBlockRef(
                    this, p, b.batchIndex(), plannedBlockWireBytes(b, p, h)));
            }
        }
    }

    /** Metadata-only wire size of [start, end), to decide whether a reply would exceed the frame
     *  limit and must be split, and how many maps fit in one chunk. An upper bound while any
     *  block is still uncompressed (see plannedBlockWireBytes); exact once all are compressed. */
    long rangeCompressedBytes(int startReduceId, int endReduceId) {
        long h = wireHeaderBytes();
        long total = 0L;
        boolean any = false;
        for (MapOutputBatch b : batches.values()) {
            for (int p = startReduceId; p < endReduceId; p++) {
                if (b.rawLength(p) <= 0) continue;
                total += plannedBlockWireBytes(b, p, h);
                any = true;
            }
        }
        return any ? total : h;
    }

    /** Sum of raw bytes of [start, end) over all batches, or -1 if the range is not available.
     *  The handoff reader sizes its device buffer from this. */
    long peekRangeRawBytes(int startReduceId, int endReduceId) {
        if (!areRequestedRangeAvailable(startReduceId, endReduceId)) return -1L;
        long total = 0L;
        for (MapOutputBatch b : batches.values()) {
            for (int p = startReduceId; p < endReduceId; p++) {
                total += b.rawLength(p);
            }
        }
        return total;
    }

    // ---- Readiness ----

    /** True if the batch count is known and every non-empty block of [start, end) can be
     *  served: from a compressed tier, or, for the handoff reader, from a raw slab still
     *  published. Lock-free; a missed publication returns false and the caller waits. */
    boolean areRequestedRangeAvailable(int startReduceId, int endReduceId) {
        return numBatches >= 0
            && (HandoffAlgo.HEADERS
                ? allBatchesServeable(startReduceId, endReduceId)
                : allBatchesReady(startReduceId, endReduceId));
    }

    /** {@link #allBatchesReady}, also counting a batch whose raw slab is published. Serve
     *  readiness only: the seal stays on allBatchesReady. */
    private boolean allBatchesServeable(int startReduceId, int endReduceId) {
        for (int i = 0; i < numBatches; i++) {
            MapOutputBatch b = batches.get(i);
            if (b == null || b.numPartitions() == 0) return false;
            if (b.rawSlab != null) continue;
            if (!b.rangeReady(startReduceId, endReduceId)) return false;
        }
        return true;
    }

    /** Diagnostic for a stuck range: availability, batch count, waiters, and each block's tier
     *  (m compressed memory, d disk). avail=true on a timed-out fetch means a lost wakeup. */
    String readinessDiag(int startReduceId, int endReduceId) {
        StringBuilder sb = new StringBuilder(160);
        sb.append("diag[avail=").append(areRequestedRangeAvailable(startReduceId, endReduceId))
          .append(" numBatches=").append(numBatches)
          .append(" waiters=").append(rangeWaiters.size())
          .append(" batches=").append(batches.size());
        int shown = 0;
        for (Map.Entry<Integer, MapOutputBatch> en : batches.entrySet()) {
            for (int p = Math.max(0, startReduceId); p < endReduceId; p++) {
                sb.append(" b").append(en.getKey()).append('p').append(p).append(':')
                  .append(en.getValue().tierLabel(p));
                if (++shown >= 32) {
                    return sb.append(" ...]").toString();
                }
            }
        }
        return sb.append(']').toString();
    }

    /** A fetcher waiting for partitions [start, end) to become available. */
    private static final class RangeWaiter {
        final int startReduceId;
        final int endReduceId;
        final CompletableFuture<Void> future = new CompletableFuture<>();

        RangeWaiter(int startReduceId, int endReduceId) {
            this.startReduceId = startReduceId;
            this.endReduceId = endReduceId;
        }
    }

    private final Set<RangeWaiter> rangeWaiters = ConcurrentHashMap.newKeySet();

    /** Completes when [start, end) becomes available, or fails on tear-down. Re-checks after
     *  registering, which closes the race with the signal and fail paths. */
    CompletableFuture<Void> registerRangeWaiter(int startReduceId, int endReduceId) {
        if (areRequestedRangeAvailable(startReduceId, endReduceId)) {
            return CompletableFuture.completedFuture(null);
        }
        RangeWaiter w = new RangeWaiter(startReduceId, endReduceId);
        rangeWaiters.add(w);
        w.future.whenComplete((v, t) -> rangeWaiters.remove(w));
        if (areRequestedRangeAvailable(startReduceId, endReduceId)) {
            w.future.complete(null);
        } else if (isRemoved() || isOutputFailed()) {

            // Tear-down marks the map removed or failed before it fails the waiters, so a
            // waiter added after that sweep is failed here.
            w.future.completeExceptionally(new IllegalStateException(String.format(
                "[RESS] map output torn down while registering a range waiter "
                    + "shuffle=%d map=%d reduce=[%d,%d) removed=%b outputFailed=%b",
                id.shuffleId, id.mapId, startReduceId, endReduceId, isRemoved(),
                isOutputFailed())));
        }
        return w.future;
    }

    /** Complete the waiters whose range is now available, only those covering
     *  {@code publishedPartition} (-1 checks all). */
    void signalRangeWaiters(int publishedPartition) {
        Iterator<RangeWaiter> it = rangeWaiters.iterator();
        while (it.hasNext()) {
            RangeWaiter w = it.next();
            if (publishedPartition >= 0
                && (publishedPartition < w.startReduceId
                    || publishedPartition >= w.endReduceId)) {
                continue;
            }
            if (areRequestedRangeAvailable(w.startReduceId, w.endReduceId)
                    && w.future.complete(null)) {
                it.remove();
            }
        }
    }

    /** Tear-down: fail every pending waiter so fetchers do not hang. */
    void failAllRangeWaiters(Throwable cause) {
        Iterator<RangeWaiter> it = rangeWaiters.iterator();
        while (it.hasNext()) {
            RangeWaiter w = it.next();
            if (w.future.completeExceptionally(cause)) {
                it.remove();
            }
        }
    }
}
