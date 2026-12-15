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

import com.nvidia.spark.rapids.ress.RessShuffleService;
import com.nvidia.spark.rapids.ress.codec.RessCompressor;
import com.nvidia.spark.rapids.ress.codec.RessLz4Codec;
import com.nvidia.spark.rapids.ress.memory.MmapUnmapper;
import com.nvidia.spark.rapids.ress.metrics.RessGauges;
import com.nvidia.spark.rapids.ress.rpc.*;
import ai.rapids.cudf.HostMemoryBuffer;
import ai.rapids.cudf.PinnedMemoryPool;
import com.github.luben.zstd.ZstdDecompressCtx;
import com.github.luben.zstd.ZstdInputStreamNoFinalizer;
import org.apache.spark.network.buffer.ManagedBuffer;
import io.netty.buffer.ByteBuf;
import io.netty.buffer.ByteBufInputStream;
import java.nio.MappedByteBuffer;
import java.io.IOException;
import java.io.InputStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.Arrays;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.ThreadFactory;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicLong;
import java.util.concurrent.atomic.AtomicReference;
import java.util.logging.Level;
import java.util.logging.Logger;
import com.nvidia.spark.rapids.jni.IpcMemUtils;
import com.nvidia.spark.rapids.ress.memory.MultiTierManagedBuffer;
import com.nvidia.spark.rapids.ress.handoff.ChunkDecoder.DecodedChunk;
import com.nvidia.spark.rapids.ress.RessPools;

    /**
     * Direct wire decoder for the source/remote path: iterates one or more source
     * wires (each a random-access {@link ByteBuffer} from {@link ManagedBuffer#nioByteBuffer()},
     * DIRECT for network-received Netty buffers) and decodes each block straight from
     * a direct slice -- NO InputStream, NO heap materialization of the wire, NO 64KB
     * scratch bounce. Only a heap-backed source wire + ZSTD needs a single block-sized
     * copy into a direct scratch (zstd requires a direct src); LZ4/NONE and any direct
     * wire decode with zero copy. Mirrors {@link StreamDecoder}'s chunking/alignment/
     * offset/parallel-decode behaviour exactly. Owns the source ManagedBuffers and
     * releases them on {@link #close()}.
     */
final class DirectWireDecoder implements ChunkDecoder {

    private static final Logger LOG = Logger.getLogger(DirectWireDecoder.class.getName());

    private static final ThreadLocal<ZstdDecompressCtx> TL_ZSTD_D =
        ThreadLocal.withInitial(ZstdDecompressCtx::new);

    private static final long MIN_STREAM_OFFSET_BYTES = 2L * 1024L * 1024L;
    private static final long MAX_STREAM_OFFSET_BYTES = 8L * 1024L * 1024L;
    // MUST match kudo's split_align (shuffle_split_detail.hpp: split_align = 64): the GPU
    // assemble (KudoGpuSerializer.assembleFromDeviceRaw) requires every kudo partition (block)
    // to START on a 64-byte boundary so each column's buffers inside it stay aligned. Packing
    // blocks at 4-byte alignment leaves int64/bitmask column buffers at misaligned absolute
    // device addresses -> cudaErrorMisalignedAddress in the assemble reduce (CudaJni.cpp:314).
    private static final long KUDO_PARTITION_ALIGNMENT = 64L;

    // Pool sized to soak up decode-queue contention: with N concurrent reduce streams each
    // submitting hundreds of per-block decompress tasks, a small (old default 16) pool serializes
    // decode and dominates readyWait (queue wait, not compute). Scale to the box; override with
    // -Dress.decompressThreads=<n> (NON-spark prefix so it is allowed in executor extraJavaOptions;
    // -Dspark.* is rejected by Spark). spark.rapids.ress.codecDecompressThreads kept for compat.
    // Default OFF: with the (b) coalescing above, a chunk holds a target's worth of blocks that
    // SHOULD decompress in parallel. The size heuristic in decodeTasks still falls back to serial
    // for a lone/tiny block, so this only parallelizes big chunks (per-block pool overhead amortized).
    private static final boolean FORCE_SERIAL_DECODE =
        RessShuffleService.getConf().forceSerialDecode();
    private static final int DECOMPRESS_THREADS = RessShuffleService.getConf().codecDecompressThreads();
    /** Parallel block decompress for one chunk (see decodeTasks). */
    private static final java.util.concurrent.ExecutorService DECOMPRESS_POOL =
        RessPools.newFixed("codec-decompress", Math.max(1, DECOMPRESS_THREADS), "ress-codec-decompress");
    private static final int MIN_PARALLEL_RAW_BYTES = RessShuffleService.getConf().minParallelRawBytes();
    private static final int MIN_PARALLEL_AVG_RAW_BYTES = RessShuffleService.getConf().minParallelAvgRawBytes();


    static {
    }

    /** How many times the decode buffer fell back from pinned to pageable. Non-zero means the
     *  pinned pool is undersized for the workload, and every accept is paying a stream sync. */
    private static final java.util.concurrent.atomic.AtomicLong PAGEABLE_FALLBACKS =
        new java.util.concurrent.atomic.AtomicLong();

    static {
        LOG.info(String.format(
            "[RESS_HANDOFF] decompressPool threads=%d minParallelRawBytes=%d " +
                "minParallelAvgRawBytes=%d",
            DECOMPRESS_THREADS, MIN_PARALLEL_RAW_BYTES, MIN_PARALLEL_AVG_RAW_BYTES));
    }

    private static final class DecodeTask {
        final ByteBuffer input;
        final long destOffset;
        final int rawLen;
        final int compLen;
        final byte algo;
        // Composite (fragmented network) source: this block's compressed bytes live at the
        // composite ByteBuf's LOGICAL slice [compBufOffset, compBufOffset+compLen). Non-null
        // compBuf => decode ALWAYS streams (the bytes may span wire fragments), input is null.
        final ByteBuf compBuf;
        final int compBufOffset;
        private final AtomicBoolean released = new AtomicBoolean(false);
        Runnable onRelease;   // release the retained zero-copy source ref after decode

        // {@code input} is a zero-copy view of the source; onRelease drops its retain.
        DecodeTask(ByteBuffer input, long destOffset, int rawLen, int compLen, byte algo) {
            this.input = input;
            this.destOffset = destOffset;
            this.rawLen = rawLen;
            this.compLen = compLen;
            this.algo = algo;
            this.compBuf = null;
            this.compBufOffset = 0;
        }

        // Composite-source task: compressed bytes are read (streamed) from the composite ByteBuf's
        // logical slice; input is null. Retains handled by the block reader + onRelease.
        DecodeTask(long destOffset, int rawLen, int compLen, byte algo,
                ByteBuf compBuf, int compBufOffset) {
            this.input = null;
            this.destOffset = destOffset;
            this.rawLen = rawLen;
            this.compLen = compLen;
            this.algo = algo;
            this.compBuf = compBuf;
            this.compBufOffset = compBufOffset;
        }

        void release() {
            if (released.compareAndSet(false, true)) {
                if (onRelease != null) {
                    try { onRelease.run(); } catch (Throwable ignored) {}
                }
            }
        }
    }

    private static final class DecodeStats {
        long taskNsSum;
        long taskNsMax;
        long parallelNs;
        int maxParallel;
    }

    /** DecodedChunk of the header-only walk: block descriptors + output layout, with NO
     *  decompression and NO output buffer allocated. Reusable by both the classic
     *  decode-into-pinned path and the streaming decode-into-device path. */
    static final class DecodeLayout {
        final List<DecodeTask> tasks;
        final long[] offsets;       // offsets[0..blockIdx], data-section byte offsets
        final int blockIdx;
        final long actualBytes;
        final long actualOffsetsBase;
        final long actualOffsetsLen;
        // logging counters carried from the walk
        final long noneBytes;
        final long codecRawBytes;
        final long codecCompBytes;
        final int algoMask;
        final long wireReadNs;
        DecodeLayout(List<DecodeTask> tasks, long[] offsets, int blockIdx, long actualBytes,
               long actualOffsetsBase, long actualOffsetsLen, long noneBytes,
               long codecRawBytes, long codecCompBytes, int algoMask, long wireReadNs) {
            this.tasks = tasks; this.offsets = offsets; this.blockIdx = blockIdx;
            this.actualBytes = actualBytes; this.actualOffsetsBase = actualOffsetsBase;
            this.actualOffsetsLen = actualOffsetsLen; this.noneBytes = noneBytes;
            this.codecRawBytes = codecRawBytes; this.codecCompBytes = codecCompBytes;
            this.algoMask = algoMask; this.wireReadNs = wireReadNs;
        }
    }

        private final List<ManagedBuffer> wires;
        private final CompositeBlockReader reader;
        private final FetchAndDecodeRequest req;
        private final long targetBatchBytes;
        private final int maxBlocks;
        private final AtomicBoolean closed = new AtomicBoolean(false);
        private long remainingRawHint;
        private long chunksProduced;

        DirectWireDecoder(List<Source> sources, List<ManagedBuffer> wireRefs,
                FetchAndDecodeRequest req, long totalRawHint) {
            this.wires = wireRefs;
            this.reader = new CompositeBlockReader(sources);
            this.req = req;
            this.targetBatchBytes = req.targetBatchBytes > 0L
                ? req.targetBatchBytes : Long.MAX_VALUE;
            this.remainingRawHint = Math.max(0L, totalRawHint);
            this.maxBlocks = Math.max(1, maxDecodeBlocks(req));
        }

        private void ensureOpen() throws IOException {
            if (closed.get()) {
                throw new IOException("[RESS_HANDOFF] direct wire decoder is closed");
            }
        }

        @Override
        public synchronized boolean hasNext() throws IOException {
            ensureOpen();
            return reader.peek();
        }

        @Override
        public synchronized DecodedChunk nextChunk() throws IOException {
            ensureOpen();
            long startNs = System.nanoTime();
            DecodeLayout layout = computeLayout();
            if (layout == null) {
                return null;
            }
            List<DecodeTask> decodeTasks = layout.tasks;
            HostMemoryBuffer pinned = null;
            boolean pageable = false;
            boolean ok = false;
            DecodeStats decodeStats = null;
            try {
                // NOT guaranteed pinned. HostMemoryBuffer.allocate(bytes) prefers pinned but
                // silently returns PAGEABLE memory when PinnedMemoryPool.tryAllocate fails
                // (HostMemoryBuffer.java:137-145). A pageable source makes the downstream
                // cudaMemcpy H2D return before the DMA lands -- see the delivery barrier in
                // RessFetchHandler.doAcceptInto and spec 008 research R8. Allocate explicitly so
                // the fallback is reported instead of being invisible (Constitution IV).
                pinned = PinnedMemoryPool.tryAllocate(layout.actualBytes);
                if (pinned == null) {
                    pinned = HostMemoryBuffer.allocate(layout.actualBytes, false);
                    pageable = true;
                    long n = PAGEABLE_FALLBACKS.incrementAndGet();
                    // TODO: PinnedMemoryPool.getAllocatedSize is not in cudf; -1 until it is.
                    if (n == 1L || n % 100L == 0L) {
                        LOG.warning(String.format(
                            "[RESS_HANDOFF] pinned pool exhausted, decode buffer fell back to "
                                + "PAGEABLE bytes=%d count=%d pinnedUsedMiB=%d/%d -- delivery now "
                                + "pays a stream sync per accept",
                            layout.actualBytes, n,
                            -1L, // PinnedMemoryPool.getAllocatedSize() >> 20,
                            PinnedMemoryPool.getTotalPoolSizeBytes() >> 20));
                    }
                }
                decodeStats = decodeTasks(pinned, decodeTasks);
                zeroBlockPadding(pinned, decodeTasks, layout.offsets, layout.blockIdx);
                writeOffsets(pinned, layout.actualOffsetsBase, layout.offsets, layout.blockIdx);
                ok = true;
                chunksProduced++;
                long elapsedMs = (System.nanoTime() - startNs) / 1_000_000L;
                if (LOG.isLoggable(Level.FINE) || elapsedMs >= 100L || layout.blockIdx >= 10_000) {
                    long parallelNs = decodeStats == null ? 0L : decodeStats.parallelNs;
                    String codecLine = String.format(
                        "[RESS_HANDOFF_CODEC] decoder=direct-wire app=%s shuffle=%d "
                            + "chunk=%d algo=%s blocks=%d noneBytes=%d codecRawBytes=%d "
                            + "codecCompBytes=%d actualBytes=%d pinnedCap=%d wireReadMs=%d "
                            + "codecMs=%d parallelMs=%d taskMaxMs=%d parallel=%d elapsedMs=%d",
                        req.appId, req.shuffleId, chunksProduced - 1, codecAlgoLabel(layout.algoMask),
                        layout.blockIdx, layout.noneBytes, layout.codecRawBytes, layout.codecCompBytes,
                        layout.actualBytes, layout.actualBytes, layout.wireReadNs / 1_000_000L,
                        (decodeStats == null ? 0L : decodeStats.taskNsSum) / 1_000_000L,
                        parallelNs / 1_000_000L,
                        (decodeStats == null ? 0L : decodeStats.taskNsMax) / 1_000_000L,
                        decodeStats == null ? 0 : decodeStats.maxParallel, elapsedMs);
                    if (LOG.isLoggable(Level.FINE)) {
                        LOG.fine(codecLine);
                    }
                    if (elapsedMs >= 100L || layout.blockIdx >= 10_000) {
                        LOG.info(codecLine);
                    }
                }
                return new DecodedChunk(pinned, layout.actualBytes, layout.actualOffsetsBase,
                    layout.actualOffsetsLen, layout.blockIdx, pageable);
            } finally {
                releaseDecodeTasks(decodeTasks);
                if (!ok && pinned != null) {
                    pinned.close();
                }
            }
        }

        private DecodeLayout computeLayout() throws IOException {
            if (!reader.peek()) {
                return null;
            }
            long firstRawLen = reader.rawLen();
            long rawCap;
            if (targetBatchBytes == Long.MAX_VALUE) {
                rawCap = Math.max(firstRawLen,
                    remainingRawHint > 0L ? remainingRawHint : firstRawLen);
            } else {
                rawCap = Math.max(firstRawLen, targetBatchBytes);
            }
            long chunkOffsetBytesCap = offsetBytesCap(maxBlocks, rawCap);
            long dataCursor = 0L;
            long rawCursor = 0L;
            long[] offsets = new long[64];
            int blockIdx = 0;
            List<DecodeTask> decodeTasks = new ArrayList<>();
            long noneBytes = 0L;
            long codecRawBytes = 0L;
            long codecCompBytes = 0L;
            int algoMask = 0;
            long wireReadNs = 0L;
            while (reader.peek()) {
                byte algo = reader.algo();
                long rawLen = reader.rawLen();
                long compLen = reader.compLen();
                validateWireHeader(algo, rawLen, compLen);
                reader.ensureAvailable();
                if (blockIdx > 0 && targetBatchBytes != Long.MAX_VALUE
                        && rawCursor + rawLen > rawCap) {
                    break;  // seal; leave the peeked (un-consumed) block for the next call
                }
                if (8L * ((long) blockIdx + 2L) > chunkOffsetBytesCap) {
                    throw new IOException(String.format(
                        "[RESS_HANDOFF] stream offsets overflow blockIdx=%d capBytes=%d",
                        blockIdx, chunkOffsetBytesCap));
                }
                if (blockIdx >= offsets.length - 1) {
                    offsets = Arrays.copyOf(offsets, offsets.length * 2);
                }
                offsets[blockIdx] = dataCursor;

                long readStartNs = System.nanoTime();
                // readCompressed returns the block's compressed payload [0,compLen) and CONSUMES
                // it, retaining its source until the decode task releases it.
                Blk __blk = reader.readCompressed();
                Runnable __blkRelease = __blk.release;
                wireReadNs += System.nanoTime() - readStartNs;
                // Pass the wire slice straight to the decode task -- NO serial copy here.
                // decodeOne promotes a heap slice to a thread-local direct buffer for zstd on
                // the parallel decode threads; direct slices and LZ4/NONE decode zero-copy.

                if (algo == RessCompressor.ALGO_NONE) {
                    if (compLen != rawLen) {
                        throw new IOException(String.format(
                            "[RESS_HANDOFF] algo=NONE but compLen=%d != rawLen=%d",
                            compLen, rawLen));
                    }
                    noneBytes += rawLen;
                } else {
                    codecRawBytes += rawLen;
                    codecCompBytes += compLen;
                }
                algoMask |= algoBit(algo);
                DecodeTask __t;
                if (__blk.compBuf != null) {
                    // Composite source: carry the block's compressed LOGICAL slice; decode streams.
                    __t = new DecodeTask(dataCursor, (int) rawLen, (int) compLen, algo,
                        __blk.compBuf, __blk.compBufOffset);
                } else {
                    __t = new DecodeTask(
                        __blk.view, dataCursor, (int) rawLen, (int) compLen, algo);
                }
                __t.onRelease = __blkRelease;
                decodeTasks.add(__t);

                rawCursor += rawLen;
                long rawEnd = dataCursor + rawLen;
                dataCursor = alignUp(rawEnd, KUDO_PARTITION_ALIGNMENT);
                blockIdx++;
                if (targetBatchBytes != Long.MAX_VALUE && rawCursor >= targetBatchBytes) {
                    break;
                }
            }
            if (blockIdx == 0) {
                return null;
            }
            offsets[blockIdx] = dataCursor;
            long actualOffsetsBase = alignUp(dataCursor, 8L);
            long actualOffsetsLen = 8L * ((long) blockIdx + 1L);
            long actualBytes = actualOffsetsBase + actualOffsetsLen;
            if (remainingRawHint > 0L) {
                remainingRawHint = Math.max(0L, remainingRawHint - rawCursor);
            }
            return new DecodeLayout(decodeTasks, offsets, blockIdx, actualBytes, actualOffsetsBase,
                actualOffsetsLen, noneBytes, codecRawBytes, codecCompBytes, algoMask, wireReadNs);
        }

        /** An ordered wire source: a network wire (CompositeByteBuf) or a LOCAL
         *  MultiTierManagedBuffer whose blocks are read lazily from its in-memory chunk
         *  metadata + payloads (the whole source is never materialized). */
        static final class Source {
            final MultiTierManagedBuffer local;  // non-null => local chunk source
            final ByteBuf composite;              // non-null => network wire, read per block
            private Source(MultiTierManagedBuffer local, ByteBuf composite) {
                this.local = local; this.composite = composite;
            }
            static Source local(MultiTierManagedBuffer h) {
                return new Source(h, null);
            }
            // Network wire (a CompositeByteBuf of receive fragments): the decoder reads each
            // block's compressed bytes from the composite's logical slice -- no consolidation.
            static Source composite(ByteBuf b) {
                return new Source(null, b);
            }
        }

        /** Peek/consume block cursor over ONE wire source. {@link #peek()} positions at the next
         *  non-empty (rawLen!=0) block WITHOUT consuming; the header accessors describe the peeked
         *  block; {@link #readCompressed} returns its compressed payload and CONSUMES it. */
        /** A zero-copy compressed-payload view plus the release for its retained source ref. */
        private static final class Blk {
            final ByteBuffer view;      // non-composite: zero-copy compressed view
            final ByteBuf compBuf;      // composite: the whole composite (block at logical offset)
            final int compBufOffset;    // logical offset of this block's compressed payload
            final Runnable release;
            Blk(ByteBuffer view, Runnable release) {
                this.view = view; this.compBuf = null; this.compBufOffset = 0; this.release = release;
            }
            Blk(ByteBuf compBuf, int compBufOffset, Runnable release) {
                this.view = null; this.compBuf = compBuf; this.compBufOffset = compBufOffset;
                this.release = release;
            }
        }
        private static final Runnable NO_RELEASE = () -> { };

        private interface BlockReader {
            boolean peek() throws IOException;
            byte algo() throws IOException;
            long rawLen() throws IOException;
            long compLen() throws IOException;
            /** Throw if the peeked block's compressed payload is not fully present. */
            void ensureAvailable() throws IOException;
            /** Return the peeked block's compressed payload [0,compLen) and CONSUME it. */
            Blk readCompressed() throws IOException;
        }

        /** BlockReader over a fragmented network wire (CompositeByteBuf). Walks the composite via
         *  its LOGICAL index -- {@code getByte(pos)}, {@code getLong(pos+1)}, {@code getLong(pos+9)}
         *  read big-endian ACROSS component boundaries, so a block header/payload that spans wire
         *  fragments is still addressable. readCompressed does NOT copy: it returns the composite +
         *  the block's logical compressed offset and retains the composite for the streaming decode. */
        private static final class CompositeByteBufBlockReader implements BlockReader {
            private final ByteBuf b;
            private int pos;
            CompositeByteBufBlockReader(ByteBuf composite) {
                this.b = composite; this.pos = composite.readerIndex();
            }
            @Override public boolean peek() {
                while (pos + 17 <= b.writerIndex()) {
                    long rawLen = b.getLong(pos + 1);
                    if (rawLen == 0L) {
                        long compLen = b.getLong(pos + 9);
                        pos += 17 + (int) compLen;
                        continue;
                    }
                    return true;
                }
                return false;
            }
            @Override public byte algo() { return b.getByte(pos); }
            @Override public long rawLen() { return b.getLong(pos + 1); }
            @Override public long compLen() { return b.getLong(pos + 9); }
            @Override public void ensureAvailable() throws IOException {
                long compLen = b.getLong(pos + 9);
                if (pos + 17L + compLen > b.writerIndex()) {
                    throw new IOException(String.format(
                        "[RESS_HANDOFF] composite wire truncated payload pos=%d compLen=%d limit=%d",
                        pos, compLen, b.writerIndex()));
                }
            }
            @Override public Blk readCompressed() {
                int compLen = (int) b.getLong(pos + 9);
                int off = pos + 17;
                // Retain the composite so its logical slice survives curDwd.close(); the task
                // releases it after decode. slice() is a zero-copy logical view (no getBytes).
                b.retain();
                final ByteBuf held = b;
                pos += 17 + compLen;   // consume this block
                return new Blk(held, off, held::release);
            }
        }

        /** BlockReader over a LOCAL MultiTierManagedBuffer's chunks: the header (algo/rawLen/
         *  compLen) is ALWAYS in memory; the compressed payload is read per block into a bounded
         *  allocateDirect(compLen) (disk chunks read from their FileChannel HERE, lazily). The whole
         *  source is never materialized and no HostAlloc is used. */
        private static final class ChunkBlockReader implements BlockReader {
            private final MultiTierManagedBuffer hpmb;
            private final int count;
            private int idx;
            ChunkBlockReader(MultiTierManagedBuffer hpmb) {
                this.hpmb = hpmb;
                this.count = hpmb.handoffChunkCount();
            }
            @Override public boolean peek() {
                while (idx < count) {
                    if (longBE(hpmb.handoffChunkHeader(idx), 1) == 0L) { idx++; continue; }
                    return true;
                }
                return false;
            }
            @Override public byte algo() { return hpmb.handoffChunkHeader(idx)[0]; }
            @Override public long rawLen() { return longBE(hpmb.handoffChunkHeader(idx), 1); }
            @Override public long compLen() { return longBE(hpmb.handoffChunkHeader(idx), 9); }
            @Override public void ensureAvailable() throws IOException {
                long compLen = compLen();
                long payloadLen = hpmb.handoffChunkPayloadLen(idx);
                if (compLen > payloadLen) {
                    throw new IOException(String.format(
                        "[RESS_HANDOFF] local chunk truncated idx=%d compLen=%d payloadLen=%d",
                        idx, compLen, payloadLen));
                }
            }
            @Override public Blk readCompressed() throws IOException {
                int compLen = (int) compLen();
                ByteBuf mem = hpmb.handoffChunkMemBody(idx);
                ByteBuffer view;
                Runnable release;
                if (mem != null) {
                    // MemChunk: ZERO-COPY view of the pooled direct body; retain to hold it to decode.
                    mem.retain();
                    final ByteBuf held = mem;
                    view = held.nioBuffer(held.readerIndex(), compLen);
                    release = held::release;
                } else {
                    // DiskChunk: mmap the payload region -- ZERO-COPY view of on-disk bytes.
                    // Unmap after this block's decode (DecodeTask.release runs once, after the
                    // task's last read of the view); otherwise each mapping lives until GC and
                    // accumulates against vm.max_map_count.
                    final MappedByteBuffer mapped = hpmb.handoffChunkMmap(idx);
                    view = mapped;
                    release = () -> MmapUnmapper.unmap(mapped);
                }
                idx++;   // consume this block
                return new Blk(view, release);
            }
        }

        /** Traverses an ordered list of sources, advancing across them; each source is decoded by
         *  its own BlockReader. peek() crosses source boundaries; the seal/resume cursor is
         *  preserved inside the per-source reader (the un-consumed block stays for the next call). */
        private static final class CompositeBlockReader {
            private final Source[] srcs;
            private int si = -1;
            private BlockReader cur;
            CompositeBlockReader(List<Source> sources) {
                this.srcs = sources.toArray(new Source[0]);
            }
            boolean peek() throws IOException {
                while (true) {
                    if (cur != null && cur.peek()) {
                        return true;
                    }
                    si++;
                    if (si >= srcs.length) {
                        return false;
                    }
                    Source s = srcs[si];
                    cur = s.local != null
                        ? new ChunkBlockReader(s.local)
                        : new CompositeByteBufBlockReader(s.composite);
                }
            }
            byte algo() throws IOException { return cur.algo(); }
            long rawLen() throws IOException { return cur.rawLen(); }
            long compLen() throws IOException { return cur.compLen(); }
            void ensureAvailable() throws IOException { cur.ensureAvailable(); }
            Blk readCompressed() throws IOException {
                return cur.readCompressed();
            }
        }

        /** Big-endian long from a 17-byte block header byte[]. */
        private static long longBE(byte[] h, int off) {
            return ((long) (h[off]     & 0xff) << 56)
                 | ((long) (h[off + 1] & 0xff) << 48)
                 | ((long) (h[off + 2] & 0xff) << 40)
                 | ((long) (h[off + 3] & 0xff) << 32)
                 | ((long) (h[off + 4] & 0xff) << 24)
                 | ((long) (h[off + 5] & 0xff) << 16)
                 | ((long) (h[off + 6] & 0xff) << 8)
                 | ((long) (h[off + 7] & 0xff));
        }

        @Override
        public void close() {
            if (!closed.compareAndSet(false, true)) {
                return;
            }
            for (ManagedBuffer w : wires) {
                try { w.release(); } catch (Throwable ignored) {}
            }
        }

    private static void zeroBlockPadding(
            HostMemoryBuffer pinned, List<DecodeTask> tasks, long[] offsets, int blockCount) {
        // Wrap the pinned buffer ONCE (1 JNI) and write the tiny (<=3 byte) inter-block padding
        // via plain Java direct-buffer writes (Unsafe.putByte, no JNI per block). Was 256
        // setMemory/asByteBuffer JNI calls/chunk (showed up as Unsafe.setMemory0, ~17% of
        // busy-thread CPU in the reduce profile) for a few hundred bytes total.
        ByteBuffer whole = pinned.asByteBuffer(0, (int) pinned.getLength());
        for (int i = 0; i < blockCount; i++) {
            DecodeTask task = tasks.get(i);
            long rawEnd = task.destOffset + task.rawLen;
            long nextOffset = offsets[i + 1];
            if (nextOffset < rawEnd) {
                throw new IllegalStateException(String.format(
                    "[RESS_HANDOFF] invalid aligned offset block=%d rawEnd=%d nextOffset=%d",
                    i, rawEnd, nextOffset));
            }
            int pad = (int) (nextOffset - rawEnd);
            int base = (int) rawEnd;
            for (int j = 0; j < pad; j++) {
                whole.put(base + j, (byte) 0);
            }
        }
    }
    private static DecodeStats decodeTasks(HostMemoryBuffer pinned, List<DecodeTask> tasks)
            throws IOException {
        DecodeStats stats = new DecodeStats();
        if (tasks.isEmpty()) {
            return stats;
        }
        long rawBytes = 0L;
        for (DecodeTask task : tasks) {
            rawBytes += task.rawLen;
        }
        long avgRawBytes = rawBytes / Math.max(1, tasks.size());
        // -Dress.forceSerialDecode=true: decode all blocks of a chunk in a tight loop on the
        // calling thread (parallelism = concurrent chunks/streams, like the bench), instead of
        // submitting 256 per-block tasks to a shared pool (whose queue/scheduling overhead
        // dominated: codecMs ~7.8ms/block incl queue wait vs <1ms actual zstd).
        if (FORCE_SERIAL_DECODE || DECOMPRESS_THREADS <= 1 || tasks.size() == 1
                || rawBytes < MIN_PARALLEL_RAW_BYTES
                || avgRawBytes < MIN_PARALLEL_AVG_RAW_BYTES) {
            return decodeTasksSerial(pinned, tasks);
        }

        // Wrap the pinned dest ONCE (one JNI call) instead of once-per-block in decodeOne.
        final ByteBuffer pinnedWholeShared = pinned.asByteBuffer(0, (int) pinned.getLength());
        CountDownLatch latch = new CountDownLatch(tasks.size());
        AtomicReference<Throwable> firstFailure = new AtomicReference<>();
        AtomicLong taskNsSum = new AtomicLong();
        AtomicLong taskNsMax = new AtomicLong();
        AtomicInteger active = new AtomicInteger();
        AtomicInteger maxActive = new AtomicInteger();
        long parallelStartNs = System.nanoTime();
        for (DecodeTask task : tasks) {
            DECOMPRESS_POOL.execute(() -> {
                long taskStartNs = System.nanoTime();
                int now = active.incrementAndGet();
                accumulateMax(maxActive, now);
                try {
                    decodeOne(pinnedWholeShared, task);
                } catch (Throwable t) {
                    firstFailure.compareAndSet(null, t);
                } finally {
                    long elapsedNs = System.nanoTime() - taskStartNs;
                    taskNsSum.addAndGet(elapsedNs);
                    accumulateMax(taskNsMax, elapsedNs);
                    task.release();
                    active.decrementAndGet();
                    latch.countDown();
                }
            });
        }
        try {
            latch.await();
        } catch (InterruptedException ie) {
            Thread.currentThread().interrupt();
            throw new IOException("[RESS_HANDOFF] interrupted waiting for parallel decode", ie);
        }
        Throwable failure = firstFailure.get();
        if (failure != null) {
            throw new IOException("[RESS_HANDOFF] parallel chunk decode failed", failure);
        }
        stats.taskNsSum = taskNsSum.get();
        stats.taskNsMax = taskNsMax.get();
        stats.parallelNs = System.nanoTime() - parallelStartNs;
        stats.maxParallel = maxActive.get();
        return stats;
    }

    private static DecodeStats decodeTasksSerial(HostMemoryBuffer pinned, List<DecodeTask> tasks)
            throws IOException {
        DecodeStats stats = new DecodeStats();
        long startNs = System.nanoTime();
        long taskNsSum = 0L;
        long taskNsMax = 0L;
        IOException failure = null;
        final ByteBuffer pinnedWholeShared = pinned.asByteBuffer(0, (int) pinned.getLength());
        for (DecodeTask task : tasks) {
            long taskStartNs = System.nanoTime();
            try {
                decodeOne(pinnedWholeShared, task);
            } catch (IOException ioe) {
                failure = ioe;
                break;
            } finally {
                long elapsedNs = System.nanoTime() - taskStartNs;
                taskNsSum += elapsedNs;
                taskNsMax = Math.max(taskNsMax, elapsedNs);
                task.release();
            }
        }
        if (failure != null) {
            throw failure;
        }
        stats.taskNsSum = taskNsSum;
        stats.taskNsMax = taskNsMax;
        stats.parallelNs = System.nanoTime() - startNs;
        stats.maxParallel = tasks.isEmpty() ? 0 : 1;
        return stats;
    }

    private static void decodeOne(ByteBuffer pinnedWhole, DecodeTask task) throws IOException {
        // Slice the ONCE-wrapped whole pinned ByteBuffer with pure-java duplicate/position/limit
        // instead of a JNI HostMemoryBuffer.asByteBuffer(range) PER BLOCK. asByteBuffer ->
        // wrapRangeInBuffer was the dominant decode cost (jstack: 13/30 decode threads in it,
        // 256 calls/batch) and is exactly the per-block overhead the raw bench never pays.
        // duplicate() is a cheap heap object sharing the native memory; concurrent decode
        // threads slice disjoint [destOffset,destOffset+rawLen) regions -> no data race.
        ByteBuffer pinnedSlice = pinnedWhole.duplicate();
        pinnedSlice.limit((int) (task.destOffset + task.rawLen));
        pinnedSlice.position((int) task.destOffset);
        pinnedSlice = pinnedSlice.slice();
        pinnedSlice.clear();
        pinnedSlice.limit(task.rawLen);
        decodeBlockInto(pinnedSlice, task);
    }

    /** Decompress one block's payload into {@code dst}, a DIRECT buffer positioned at 0
     *  with limit == task.rawLen. */
    private static void decodeBlockInto(ByteBuffer dst, DecodeTask task) throws IOException {
        long codecStartNs = System.nanoTime();
        if (task.compBuf != null) {
            decodeBlockFromByteBuf(dst, task.compBuf, task.compBufOffset, task.compLen,
                task.rawLen, task.algo);
        } else {
            ByteBuffer src = task.input.duplicate();
            src.clear();
            decodeOneShot(dst, src, task.compLen, task.rawLen, task.algo);
        }
        RessGauges.addDecompressCodec(task.rawLen, System.nanoTime() - codecStartNs);
        RessGauges.addDecompress(task.rawLen, task.compLen);
    }

    /** Largest fragmented compressed block copied into the per-thread scratch for a one-shot
     *  decode; larger ones stream ({@code spark.rapids.ress.handoff.oneShotScratchMaxBytes}).
     *  At 64 decode threads on ~3 MB blocks (64 KiB fragments) one-shot decodes
     *  63.2 GB/s vs 47.2 for the stream (RessDecodePathBench). */
    private static final int ONE_SHOT_SCRATCH_MAX =
        RessShuffleService.getConf().handoffOneShotScratchMaxBytes();
    private static final ThreadLocal<ByteBuffer[]> TL_COMP_SCRATCH =
        ThreadLocal.withInitial(() -> new ByteBuffer[1]);

    /** Decode the block at {@code comp[off, off+compLen)} into {@code dst} (direct, position 0,
     *  limit rawLen). One-shot when the bytes sit in one direct fragment or fit the per-thread
     *  scratch; a streaming decompressor otherwise. */
    static void decodeBlockFromByteBuf(ByteBuffer dst, ByteBuf comp, int off, int compLen,
                                       int rawLen, byte algo) throws IOException {
        decodeBlockFromByteBuf(dst, comp, off, compLen, rawLen, algo, ONE_SHOT_SCRATCH_MAX);
    }

    /** As above with an explicit one-shot scratch cap. */
    static void decodeBlockFromByteBuf(ByteBuffer dst, ByteBuf comp, int off, int compLen,
                                       int rawLen, byte algo, int oneShotMax) throws IOException {
        ByteBuf block = comp.slice(off, compLen);
        ByteBuffer src = null;
        if (block.nioBufferCount() == 1) {
            ByteBuffer b = block.nioBuffer();
            if (b.isDirect()) {
                src = b.slice();
            }
        }
        if (src == null && compLen <= oneShotMax) {
            ByteBuffer[] holder = TL_COMP_SCRATCH.get();
            if (holder[0] == null || holder[0].capacity() < compLen) {
                holder[0] = ByteBuffer.allocateDirect(Math.max(compLen, 64 << 10));
            }
            ByteBuffer scratch = holder[0];
            scratch.clear();
            scratch.limit(compLen);
            block.getBytes(0, scratch);
            scratch.flip();
            src = scratch.slice();
        }
        if (src == null) {
            decodeCompositeBlockInto(dst, block, rawLen, algo);
            return;
        }
        decodeOneShot(dst, src, compLen, rawLen, algo);
    }

    /** One-shot decode of a contiguous block: {@code src} holds the payload from position 0. */
    private static void decodeOneShot(ByteBuffer dst, ByteBuffer src, int compLen, int rawLen,
                                      byte algo) throws IOException {
        if (algo == RessCompressor.ALGO_NONE) {
            src.limit(rawLen);
            dst.put(src);
        } else if (algo == RessCompressor.ALGO_LZ4) {
            // Blocks are LZ4Block streams (RessLz4Codec), not single raw lz4 blocks.
            RessLz4Codec.decodeStream(src, 0, compLen, dst, 0, rawLen);
        } else if (algo == RessCompressor.ALGO_ZSTD) {
            src.limit(compLen);
            int produced = TL_ZSTD_D.get().decompressDirectByteBuffer(
                dst, 0, rawLen, src, 0, compLen);
            if (produced != rawLen) {
                throw new IOException(String.format(
                    "[RESS_HANDOFF] zstd decompress size mismatch produced=%d expected=%d",
                    produced, rawLen));
            }
        } else {
            throw new IOException("[RESS_HANDOFF] wire unknown algo=" + algo);
        }
    }

    /** Per-decode-thread reusable window for a composite block decoded through a stream, so it
     *  adds no per-block heap allocation. */
    private static final int STREAM_WINDOW_BYTES = Math.max(1 << 20,
        RessShuffleService.getConf().handoffBounceBytes());
    private static final ThreadLocal<byte[]> TL_STREAM_WINDOW =
        ThreadLocal.withInitial(() -> new byte[STREAM_WINDOW_BYTES]);

    /** Stream a composite block's compressed bytes (logical slice of the composite ByteBuf) into a
     *  DIRECT dst buffer (position 0, limit == rawLen). ZSTD via streaming decompressor, LZ4 frame by frame, NONE raw.
     *  Zero copy of the compressed bytes: ByteBufInputStream reads them across fragments on demand. */
    private static void decodeCompositeBlockInto(ByteBuffer dst, ByteBuf block, int rawLen,
                                                 byte algo) throws IOException {
        if (algo == RessCompressor.ALGO_NONE) {
            try (InputStream in = new ByteBufInputStream(block)) {
                fillDirectFromStream(dst, in, rawLen);
            }
        } else if (algo == RessCompressor.ALGO_ZSTD) {
            try (InputStream zin = new ZstdInputStreamNoFinalizer(new ByteBufInputStream(block))) {
                fillDirectFromStream(dst, zin, rawLen);
            }
        } else if (algo == RessCompressor.ALGO_LZ4) {
            // Frame by frame from the fragments: no heap byte[] through lz4-java's JNI.
            RessLz4Codec.decodeStream(block, block.readerIndex(), block.readableBytes(), dst, rawLen);
        } else {
            throw new IOException("[RESS_HANDOFF] composite block algo=" + algo
                + " not supported by streaming decode (set compressAlgo=zstd)");
        }
    }

    /** Fully fill {@code dst} (rawLen bytes) from {@code in}, windowing through the thread-local
     *  byte[] so no per-block heap buffer is allocated. */
    private static void fillDirectFromStream(ByteBuffer dst, InputStream in, int rawLen)
            throws IOException {
        byte[] window = TL_STREAM_WINDOW.get();
        int produced = 0;
        while (produced < rawLen) {
            int want = Math.min(window.length, rawLen - produced);
            int got = 0;
            while (got < want) {
                int r = in.read(window, got, want - got);
                if (r < 0) {
                    throw new IOException(String.format(
                        "[RESS_HANDOFF] composite stream truncated produced=%d rawLen=%d",
                        produced + got, rawLen));
                }
                got += r;
            }
            dst.put(window, 0, want);
            produced += want;
        }
    }

    private static void releaseDecodeTasks(List<DecodeTask> tasks) {
        if (tasks == null) return;
        for (DecodeTask task : tasks) {
            if (task != null) {
                task.release();
            }
        }
    }

    private static void accumulateMax(AtomicInteger target, int value) {
        int prev;
        do {
            prev = target.get();
            if (value <= prev) {
                return;
            }
        } while (!target.compareAndSet(prev, value));
    }

    private static void accumulateMax(AtomicLong target, long value) {
        long prev;
        do {
            prev = target.get();
            if (value <= prev) {
                return;
            }
        } while (!target.compareAndSet(prev, value));
    }

    private static long alignUp(long value, long alignment) {
        return ((value + alignment - 1L) / alignment) * alignment;
    }

    private static void validateWireHeader(byte algo, long rawLen, long compLen)
            throws IOException {
        if (algo != RessCompressor.ALGO_NONE
                && algo != RessCompressor.ALGO_LZ4
                && algo != RessCompressor.ALGO_ZSTD) {
            throw new IOException(String.format(
                "[RESS_HANDOFF] wire unknown algo=%d", algo));
        }
        if (rawLen < 0 || compLen < 0) {
            throw new IOException(String.format(
                "[RESS_HANDOFF] bad header algo=%d rawLen=%d compLen=%d",
                algo, rawLen, compLen));
        }
        if (compLen > Integer.MAX_VALUE || rawLen > Integer.MAX_VALUE) {
            throw new IOException(String.format(
                "[RESS_HANDOFF] block too large rawLen=%d compLen=%d",
                rawLen, compLen));
        }
    }

    private static int algoBit(byte algo) {
        if (algo == RessCompressor.ALGO_NONE) return 1;
        if (algo == RessCompressor.ALGO_LZ4) return 2;
        if (algo == RessCompressor.ALGO_ZSTD) return 4;
        return 8;
    }

    private static String codecAlgoLabel(int mask) {
        if (mask == 1) return "none";
        if (mask == 2) return "lz4";
        if (mask == 4) return "zstd";
        if (mask == 0) return "empty";
        return "mixed";
    }

    private static void writeOffsets(
            HostMemoryBuffer pinned, long offsetsBase, long[] offsets, int blockCount) {
        long len = 8L * (blockCount + 1L);
        if (len > Integer.MAX_VALUE) {
            throw new IllegalArgumentException("[RESS_HANDOFF] offsets too large: " + len);
        }
        ByteBuffer out = pinned.asByteBuffer(offsetsBase, (int) len);
        out.order(ByteOrder.nativeOrder());
        for (int i = 0; i <= blockCount; i++) {
            out.putLong(offsets[i]);
        }
    }

    private static int maxDecodeBlocks(FetchAndDecodeRequest req) {
        int maxBlocks = 0;
        if (req.mapIds != null && req.reduceIds != null) {
            for (int i = 0; i < req.mapIds.length; i++) {
                int[] r = req.reduceIds[i];
                if (r == null) continue;
                if (req.batchFetchEnabled) {
                    if (r.length >= 2 && r[1] > r[0]) {
                        maxBlocks += r[1] - r[0];
                    } else {
                        maxBlocks++;
                    }
                } else {
                    maxBlocks += r.length;
                }
            }
        }
        return maxBlocks;
    }

    private static long offsetBytesCap(int maxBlocks, long targetBatchBytes) {
        long requestCap = 8L * ((long) Math.max(1, maxBlocks) + 1L);
        if (targetBatchBytes == Long.MAX_VALUE) {
            return requestCap;
        }
        // FetchAndDecodeRequest's reduce-id shape is not a reliable upper bound for
        // the number of wire blocks in batch-fetch mode. Reserve a small bounded
        // offset slack based on the raw chunk target so tiny partitions do not fail
        // after the data region has already been allocated.
        long targetSlack = Math.max(MIN_STREAM_OFFSET_BYTES, targetBatchBytes / 8L);
        targetSlack = Math.min(MAX_STREAM_OFFSET_BYTES, targetSlack);
        return Math.max(requestCap, targetSlack);
    }
}
