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
import com.nvidia.spark.rapids.ress.memory.MultiTierManagedBuffer;
import com.nvidia.spark.rapids.ress.metrics.RessGauges;
import com.nvidia.spark.rapids.ress.rpc.*;
import ai.rapids.cudf.NvtxColor;
import ai.rapids.cudf.NvtxRange;
import io.netty.buffer.ByteBuf;
import org.apache.spark.network.buffer.ManagedBuffer;
import java.io.InputStream;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.LinkedBlockingQueue;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.logging.Logger;
import com.nvidia.spark.rapids.ress.handoff.ChunkDecoder.DecodedChunk;
import com.nvidia.spark.rapids.ress.RessPools;
import com.nvidia.spark.rapids.ress.RessTaskAdmission;
import com.nvidia.spark.rapids.ress.rpc.FetchAndDecodeRequest;
import io.netty.util.ReferenceCounted;
import java.nio.ByteOrder;
import java.util.concurrent.LinkedBlockingDeque;

    /**
     * Decodes source wires as they arrive instead of waiting for every peer.
     *
     * <p>This keeps one logical stream on the reducer side, but each source
     * ManagedBuffer is opened independently. The first BatchReady can be emitted
     * after the first source fetch completes; slow peer fetches no longer gate
     * the first chunk of the stream.
     */
final class MultiSourceStreamDecoder implements ChunkDecoder {

    /** Open a multi-source handoff decoder over the given per-source buffer
     *  futures. The pump multiplexes all sources and delegates per-source
     *  decode to a {@link DirectWireDecoder}. */
    static ChunkDecoder open(
            List<CompletableFuture<
                ManagedBuffer>> sources,
            FetchAndDecodeRequest req) {
        return new MultiSourceStreamDecoder(sources, null, req);
    }

    /** As {@link #open}, but with a per-source host:port label (aligned 1:1 with {@code sources})
     *  so a per-source fetch failure names the dead peer, letting the reducer raise a
     *  FetchFailedException against it instead of a plain (non-failover) RuntimeException. */
    static ChunkDecoder open(
            List<CompletableFuture<
                ManagedBuffer>> sources,
            List<String> sourceLabels,
            FetchAndDecodeRequest req) {
        return new MultiSourceStreamDecoder(sources, sourceLabels, req);
    }

    private static void releaseBuffers(
            List<ManagedBuffer> buffers) {
        if (buffers == null) return;
        for (ManagedBuffer buffer : buffers) {
            if (buffer != null) {
                try { buffer.release(); } catch (Throwable ignored) {}
            }
        }
        buffers.clear();
    }

    private static final Logger LOG = Logger.getLogger(MultiSourceStreamDecoder.class.getName());

    /** Minimal ManagedBuffer over a network-fetch Netty ByteBuf: references the received
     *  wire ZERO-COPY (no host gather) and releases the retained ByteBuf on decoder close. */
    private static final class ByteBufManagedBuffer extends ManagedBuffer {
        private final ByteBuf buf;
        ByteBufManagedBuffer(ByteBuf buf) { this.buf = buf; }
        @Override public long size() { return buf.readableBytes(); }
        @Override public ByteBuffer nioByteBuffer() { return buf.nioBuffer(); }
        @Override public InputStream createInputStream() {
            throw new UnsupportedOperationException("[RESS_HANDOFF] network wire buf");
        }
        @Override public ManagedBuffer retain() { buf.retain(); return this; }
        @Override public ManagedBuffer release() { buf.release(); return this; }
        @Override public Object convertToNetty() {
            throw new UnsupportedOperationException("[RESS_HANDOFF] network wire buf");
        }

        // Spark 4.0 ManagedBuffer API (no @Override: absent in Spark 3.5). Called only with
        // spark.ssl.rpc.enabled; RESS does not support SSL RPC.
        public Object convertToNettyForSsl() {
            throw new UnsupportedOperationException("[RESS] SSL RPC (spark.ssl.rpc.enabled) is not supported");
        }
    }

        private static final int PUMP_DECODE_AHEAD = Math.max(1, RessShuffleService.getConf().decodeAhead());
        // Bounded (was newCachedThreadPool -> one thread per concurrent stream, unbounded).
        // Pump threads mostly BLOCK on fetch/backpressure, so a small fixed pool is fine; if there
        // are more concurrent streams than threads, extra streams' pumps queue briefly.
        private static final int PUMP_THREADS = Math.max(2, RessShuffleService.getConf().decodePumpThreads());
        private static final ExecutorService PUMP_POOL =
            RessPools.newFixed("decodePump", PUMP_THREADS, "ress-decode-pump");

        static {
            
        }
        /** spark.rapids.ress.handoff.decodeAfterAdmission: hold fetched compressed bytes and do
         *  not decode them into pinned memory until this stream's reduce task is admitted. */
        private static final boolean DECODE_AFTER_ADMISSION =
            RessShuffleService.getConf().handoffDecodeAfterAdmission();
        private final FetchAndDecodeRequest req;
        /** Task whose admission gates decode, or -1 when decode is not gated. */
        private final long gateTaskId;
        private final List<CompletableFuture<ManagedBuffer>> sources;
        private final List<String> sourceLabels;   // host:port per source, aligned to sources; may be null
        private final LinkedBlockingQueue<SourceResult> readySources =
            new LinkedBlockingQueue<>();
        private final AtomicBoolean closed = new AtomicBoolean(false);
        private int completedSources;   // touched ONLY by the pump thread
        // (b) continuous decode pipeline. A background pump drains readySources, coalesces each
        // peer-stream's per-map pieces to target, decodes them (parallel) into pinned Results, and
        // pushes sealed chunks to readyChunks (bounded = decode-ahead backpressure). nextChunk()
        // just POPS -> server decode runs AHEAD of the reducer's pull instead of inside it.
        private final LinkedBlockingDeque<DecodedChunk> readyChunks =
            new LinkedBlockingDeque<>(PUMP_DECODE_AHEAD);
        private final Object pumpLock = new Object();
        private final AtomicBoolean pumpStarted = new AtomicBoolean(false);
        private volatile boolean pumpDone = false;
        private volatile Throwable pumpError;

        // Cooperative-pump state. Single-threaded: only the running pumpOnce mutates curDwd /
        // pendingChunk / completedSources (single-runner guaranteed by the pumpScheduled CAS).
        private DirectWireDecoder curDwd;
        private DecodedChunk pendingChunk;
        private final AtomicBoolean pumpScheduled = new AtomicBoolean(false);

        MultiSourceStreamDecoder(
                List<CompletableFuture<ManagedBuffer>> sources,
                List<String> sourceLabels,
                FetchAndDecodeRequest req) {
            this(sources, sourceLabels, req, DECODE_AFTER_ADMISSION ? req.taskAttemptId : -1L);
        }

        /** {@code gateTaskId} >= 0 holds decode until that task is admitted (tests pass it). */
        MultiSourceStreamDecoder(
                List<CompletableFuture<ManagedBuffer>> sources,
                List<String> sourceLabels,
                FetchAndDecodeRequest req,
                long gateTaskId) {
            this.req = req;
            this.gateTaskId = gateTaskId;
            this.sources = new ArrayList<>(sources);
            this.sourceLabels = sourceLabels == null ? null : new ArrayList<>(sourceLabels);
            for (int i = 0; i < this.sources.size(); i++) {
                final int idx = i;
                this.sources.get(i).whenComplete((wire, err) -> {
                    if (closed.get()) {
                        if (wire != null) {
                            try { wire.release(); } catch (Throwable ignored) {}
                        }
                        return;
                    }
                    readySources.offer(new SourceResult(idx, wire, err));
                    resumePump();   // a source arrived -> kick a parked pump
                });
            }
            if (gateTaskId >= 0L && !RessTaskAdmission.isAdmitted(gateTaskId)) {
                final long heldSinceNs = System.nanoTime();
                RessTaskAdmission.runWhenAdmitted(gateTaskId, () -> {
                    LOG.info(String.format(
                        "[RESS_DEFER] decode released task=%d sources=%d arrived=%d heldMs=%d",
                        gateTaskId, this.sources.size(), readySources.size(),
                        (System.nanoTime() - heldSinceNs) / 1_000_000L));
                    resumePump();
                });
            }
        }

        /** True when this stream may decode: not gated, or its task is admitted. */
        private boolean decodeAllowed() {
            return gateTaskId < 0L || RessTaskAdmission.isAdmitted(gateTaskId);
        }

        private void startPump() {
            resumePump();
        }

        // Ensure a pump task is queued. Idempotent: at most ONE pumpOnce runs at a time (CAS), so
        // pumpOnce is the SOLE writer of curDwd/pendingChunk/completedSources. Every state change
        // that could unblock the pump (a chunk drained, a source arrived, close) calls this AFTER
        // the change; pumpOnce.park() re-checks after clearing the flag -> no lost wakeup.
        private void resumePump() {
            if (pumpDone) {
                return;
            }
            if (pumpScheduled.compareAndSet(false, true)) {
                pumpStarted.set(true);
                try {
                    PUMP_POOL.execute(this::pumpOnce);
                } catch (Throwable t) {
                    pumpScheduled.set(false);
                    if (pumpError == null) {
                        pumpError = t;
                    }
                    pumpDone = true;
                    synchronized (pumpLock) { pumpLock.notifyAll(); }
                }
            }
        }

        // COOPERATIVE pump: does as much NON-BLOCKING work as it can, then either finishes or
        // PARKS (yields its pool thread). It NEVER blocks on a full readyChunks or a missing
        // source, so a fixed PUMP_POOL multiplexes any number of streams with no head-of-line
        // stall and no emit<->pump cross-pool deadlock. Runs on PUMP_POOL (not DECOMPRESS_POOL,
        // which the parallel block-decode needs).
        private void pumpOnce() {
            try {
                for (;;) {
                    if (closed.get()) {
                        finishPump(null);
                        return;
                    }
                    // (0) decodeAfterAdmission: fetched sources stay compressed in readySources
                    // until the task is admitted; the admission callback resumes the pump.
                    if (!decodeAllowed()) {
                        park();
                        return;
                    }
                    // (1) flush a decoded chunk that didn't fit last time
                    if (pendingChunk != null) {
                        if (readyChunks.offerLast(pendingChunk)) {
                            pendingChunk = null;
                            synchronized (pumpLock) { pumpLock.notifyAll(); }
                        } else {
                            park();   // readyChunks full -> resume on nextChunk drain
                            return;
                        }
                    }
                    // (2) drive the current decoder into readyChunks (yield when full)
                    if (curDwd != null) {
                        boolean full = false;
                        try (NvtxRange nvtx = new NvtxRange("RESS:serve:decode", NvtxColor.ORANGE)) {
                            while (curDwd.hasNext()) {
                                DecodedChunk r = curDwd.nextChunk();
                                if (r == null) {
                                    break;
                                }
                                if (readyChunks.offerLast(r)) {
                                    synchronized (pumpLock) { pumpLock.notifyAll(); }
                                } else {
                                    pendingChunk = r;
                                    full = true;
                                    break;
                                }
                            }
                        }
                        if (full) {
                            park();   // readyChunks full -> resume on nextChunk drain
                            return;
                        }
                        try { curDwd.close(); } catch (Throwable ignored) {}
                        curDwd = null;
                    }
                    // (3) all sources consumed and nothing pending -> done
                    if (completedSources >= sources.size()) {
                        finishPump(null);
                        return;
                    }
                    // (4) start the next decoder from AVAILABLE sources (non-blocking)
                    SourceResult first = readySources.poll();
                    if (first == null) {
                        park();   // no source yet -> resume on source arrival (whenComplete)
                        return;
                    }
                    completedSources++;
                    ArrayList<DirectWireDecoder.Source> wireSources = new ArrayList<>();
                    ArrayList<ManagedBuffer> wireRefs = new ArrayList<>();
                    long coalescedRaw;
                    try (NvtxRange nvtx = new NvtxRange("RESS:serve:coalesceFetch", NvtxColor.CYAN)) {
                        coalescedRaw = coalesceDrain(first, wireSources, wireRefs);
                    }
                    if (wireSources.isEmpty()) {
                        continue;
                    }
                    curDwd = new DirectWireDecoder(wireSources, wireRefs, req, coalescedRaw);
                    // loop -> step (2) drives it
                }
            } catch (Throwable t) {
                finishPump(t);
            }
        }

        // Yield the pool thread. MUST be the last action before pumpOnce returns. Clears the
        // scheduled flag THEN re-arms if progress became possible in the meantime (a producer that
        // changed state after our clear will itself re-arm via resumePump -> no lost wakeup).
        private void park() {
            pumpScheduled.set(false);
            if (canProgress()) {
                resumePump();
            }
        }

        private boolean canProgress() {
            if (closed.get()) {
                return true;
            }
            if (!decodeAllowed()) {
                return false;                                 // resumed by the admission callback
            }
            if (pendingChunk != null) {
                return readyChunks.remainingCapacity() > 0;   // waiting for a drain
            }
            if (completedSources >= sources.size()) {
                return true;                                  // done -> let pumpOnce finish
            }
            return !readySources.isEmpty();                   // waiting for a source
        }

        private void finishPump(Throwable t) {
            if (t != null) {
                if (t instanceof InterruptedException) {
                    Thread.currentThread().interrupt();
                    if (pumpError == null) {
                        pumpError = new IOException("[RESS_HANDOFF] decode pump interrupted", t);
                    }
                } else if (pumpError == null) {
                    pumpError = t;
                }
            }
            if (pendingChunk != null) {
                if (pendingChunk.pinned != null) {
                    try { pendingChunk.pinned.close(); } catch (Throwable ignored) {}
                }
                pendingChunk = null;
            }
            if (curDwd != null) {
                try { curDwd.close(); } catch (Throwable ignored) {}
                curDwd = null;
            }
            pumpDone = true;   // pumpScheduled left true on purpose: no further pumpOnce scheduled
            synchronized (pumpLock) { pumpLock.notifyAll(); }
        }

        @Override
        public boolean hasNext() throws IOException {
            startPump();
            synchronized (pumpLock) {
                while (!closed.get() && readyChunks.isEmpty() && !pumpDone) {
                    try {
                        pumpLock.wait(200);
                    } catch (InterruptedException ie) {
                        Thread.currentThread().interrupt();
                        throw new IOException("[RESS_HANDOFF] interrupted waiting for chunk", ie);
                    }
                }
            }
            if (!readyChunks.isEmpty()) {
                return true;
            }
            if (pumpError != null) {
                throw pumpError instanceof IOException
                    ? (IOException) pumpError : new IOException(pumpError);
            }
            return false;
        }

        @Override
        public DecodedChunk nextChunk() throws IOException {
            if (!hasNext()) {
                return null;
            }
            DecodedChunk r = readyChunks.pollFirst();   // single consumer; hasNext saw non-empty
            resumePump();   // freed a readyChunks slot -> kick a parked pump
            return r;
        }

        // Drain this peer-stream's fetched pieces (starting with `first`) until one target's
        // worth of RAW bytes has arrived, then gather them into ONE HostMemoryBuffer. Previously
        // every piece got its own HostMemoryBuffer.allocate/close (+ MemoryCleaner registration)
        // -- ~117 native alloc/free + cleaner registrations per 64 MiB chunk, the Unsafe-free
        // churn seen under coalesceFetch. Coalescing keeps the exact same byte copies but
        // collapses that to a single alloc/free/cleaner per drained batch.
        // host:port of the source whose piece failed; "unknown" when labels were not supplied.
        private String labelFor(int idx) {
            if (sourceLabels != null && idx >= 0 && idx < sourceLabels.size()) {
                return sourceLabels.get(idx);
            }
            return "unknown";
        }

        private long coalesceDrain(SourceResult first,
                ArrayList<DirectWireDecoder.Source> wireSources, ArrayList<ManagedBuffer> wireRefs)
                throws IOException {
            long target = req.targetBatchBytes > 0L ? req.targetBatchBytes : Long.MAX_VALUE;
            long coalescedRaw = 0L;
            SourceResult result = first;
            boolean gathered = false;
            try {
                while (true) {
                    if (result.error != null) {
                        throw new IOException(String.format(
                            "[RESS_HANDOFF] multi-source fetch failed sourceIdx=%d source=%s",
                            result.index, labelFor(result.index)), result.error);
                    }
                    ManagedBuffer wire = result.wire;
                    boolean deferHpmbRelease = false;
                    if (wire != null && wire.size() > 0L) {
                        long sizeL = wire.size();
                        if (wire instanceof MultiTierManagedBuffer) {
                            MultiTierManagedBuffer hpmb = (MultiTierManagedBuffer) wire;
                            // LOCAL serve wire (mem/disk bodyChunks). Record it as a LAZY decoder
                            // source: the decoder reads each block's compressed payload on demand
                            // from the in-memory chunk metadata (per-block disk reads for DiskChunks)
                            // -- NO whole-source host gather, NO allocateHostWithReclaim (that
                            // unbounded host alloc was the CpuRetryOOM / host wedge under skew, and
                            // also handles the former >2GiB split for free since each block is read
                            // individually). The hpmb is owned by wireRefs and released on decoder
                            // close (freeing MemChunk bufs / closing DiskChunk FDs); so DON'T
                            // release it now.
                            wireSources.add(DirectWireDecoder.Source.local(hpmb));
                            wireRefs.add(hpmb);
                            coalescedRaw += sumRawBytesFromChunks(hpmb);
                            deferHpmbRelease = true;
                        } else {
                            if (sizeL > Integer.MAX_VALUE) {
                                throw new IOException(
                                    "[RESS_HANDOFF] non-local wire too large to coalesce: " + sizeL);
                            }
                            // Network-fetch wire (NettyManagedBuffer): reference the received
                            // bytes ZERO-COPY. The compressed wire is already resident in host
                            // (direct) memory and the decoder slices each block direct (the
                            // streaming path owns per-block compressed at layout time), so we
                            // never copy the wire into a HostAlloc buffer here -- that gather was
                            // the CpuRetryOOM under skew. The retained convertToNetty ByteBuf is
                            // owned by wireRefs and released on decoder close.
                            Object nb = null;
                            try { nb = wire.convertToNetty(); } catch (Throwable ignored) { nb = null; }
                            if (nb instanceof ByteBuf) {
                                ByteBuf src = (ByteBuf) nb;
                                wireRefs.add(new ByteBufManagedBuffer(src));  // close -> src.release()
                                // ProxyAggregate is a CompositeByteBuf and the received wire is
                                // FRAGMENTED across Netty socket-receive buffers (2-64KiB); kudo
                                // blocks SPAN those fragments, so no per-fragment view can decode a
                                // spanning block. We must NOT consolidate: allocateDirect(readable)+
                                // getBytes blew up direct memory (11GB) and killed nodes. Instead
                                // pass the composite ByteBuf ITSELF as a decoder source -- the decoder
                                // streams each block's compressed bytes out of the composite's LOGICAL
                                // slice (a contiguous logical index that reads across component
                                // boundaries) into zstd's streaming decompressor. ZERO copy, ZERO new
                                // buffer. The ByteBufManagedBuffer in wireRefs releases src on decoder
                                // close; each decode task additionally retains it until its block
                                // decodes, so the composite stays alive through AcceptInto decode.
                                coalescedRaw += sumRawBytesFromComposite(src);
                                wireSources.add(DirectWireDecoder.Source.composite(src));
                            } else {
                                // A network wire that does not convert to a ByteBuf is unexpected.
                                // The old fallback read the WHOLE wire into an unbounded HostAlloc
                                // buffer (gatherFromStream) -- the exact CpuRetryOOM / host-wedge
                                // path. Fail loudly (recoverable) rather than balloon host memory.
                                if (nb instanceof ReferenceCounted) {
                                    ((ReferenceCounted) nb).release();
                                }
                                throw new IOException(
                                    "[RESS_HANDOFF] network wire did not convert to ByteBuf; "
                                        + "refusing unbounded host gather (type="
                                        + (nb == null ? "null" : nb.getClass().getName())
                                        + " size=" + sizeL + ")");
                            }
                        }
                        // LOCAL hpmb release is DEFERRED to decoder close (it is in wireRefs) so
                        // the decoder can read its blocks lazily; releasing here would free the
                        // chunks / close the disk FDs before the layout-time reads.
                        if (!deferHpmbRelease) {
                            try { wire.release(); } catch (Throwable ignored) {}
                        }
                        RessGauges.addFetch(sizeL);  // handoff compressed bytes fetched
                    } else if (wire != null) {
                        try { wire.release(); } catch (Throwable ignored) {}
                    }
                    if (completedSources >= sources.size() || coalescedRaw >= target) {
                        break;
                    }
                    SourceResult nextSrc = readySources.poll();   // NON-blocking: pump never waits
                    if (nextSrc == null) {
                        break;   // remaining pieces arrive later as their own decode batch
                    }
                    result = nextSrc;
                    completedSources++;
                }
                gathered = true;
                return coalescedRaw;
            } finally {
                if (!gathered) {
                    releaseBuffers(wireRefs);
                }
            }
        }



        // Sum RAW bytes by walking 17-byte block headers via the composite's LOGICAL index (Netty
        // ByteBuf.getLong is big-endian and reads across component boundaries). Headers only -- NO
        // payload touch, NO copy. Guard a bad/short header (compLen<0 or overrun) by stopping.
        private static long sumRawBytesFromComposite(ByteBuf b) {
            long total = 0L;
            int pos = b.readerIndex();
            int end = b.writerIndex();
            while (pos + 17 <= end) {
                long rawLen = b.getLong(pos + 1);
                long compLen = b.getLong(pos + 9);
                if (compLen < 0L || (long) pos + 17L + compLen > (long) end) {
                    LOG.warning(String.format(
                        "[RESS_HANDOFF] composite raw-sum bad header pos=%d end=%d rawLen=%d compLen=%d",
                        pos, end, rawLen, compLen));
                    break;
                }
                total += rawLen;
                pos += 17 + (int) compLen;
            }
            return total;
        }

        // Fallback gather for a rare composite/unsupported wire (no ByteBuf): copy via InputStream
        // into ONE native host buffer -- never heap, never ByteBuffer.allocateDirect.

        /** Random-access view of the wire. DIRECT and zero-copy for a single-component
         *  Netty buffer (the common network-fetch case). Falls back to one contiguous
         *  copy for the rare composite/unsupported buffer -- still no per-64KB InputStream
         *  bounce; DirectWireDecoder copies per-block into direct scratch only for zstd. */

        @Override
        public void close() {
            if (!closed.compareAndSet(false, true)) {
                return;
            }
            synchronized (pumpLock) { pumpLock.notifyAll(); }   // wake hasNext waiters; let pump exit
            resumePump();   // kick a parked pump so it sees closed and sets pumpDone
            // Drain decoded-but-unconsumed chunks (release pinned) until the pump has fully stopped,
            // so a chunk the pump pushes after close() cannot leak.
            try {
                while (!pumpDone && pumpStarted.get()) {
                    DecodedChunk r = readyChunks.pollFirst(50, TimeUnit.MILLISECONDS);
                    if (r != null) {
                        if (r.pinned != null) {
                            try { r.pinned.close(); } catch (Throwable ignored) {}
                        }
                    }
                }
            } catch (InterruptedException ie) {
                Thread.currentThread().interrupt();
            }
            DecodedChunk leftover;
            while ((leftover = readyChunks.pollFirst()) != null) {
                if (leftover.pinned != null) {
                    try { leftover.pinned.close(); } catch (Throwable ignored) {}
                }
            }
            SourceResult result;
            while ((result = readySources.poll()) != null) {
                if (result.wire != null) {
                    try { result.wire.release(); } catch (Throwable ignored) {}
                }
            }
        }

    private static final class SourceResult {
        final int index;
        final ManagedBuffer wire;
        final Throwable error;

        SourceResult(int index, ManagedBuffer wire, Throwable error) {
            this.index = index;
            this.wire = wire;
            this.error = error;
        }
    }

    /** Sum raw (decompressed) bytes of a LOCAL wire from its in-memory per-block kudo headers
     *  (rawLen @1, BE) -- never touches / materializes the payload; disk chunks stay on disk. */
    static long sumRawBytesFromChunks(MultiTierManagedBuffer hpmb) {
        long total = 0L;
        int n = hpmb.handoffChunkCount();
        for (int i = 0; i < n; i++) {
            total += longBE(hpmb.handoffChunkHeader(i), 1);
        }
        return total;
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
}
