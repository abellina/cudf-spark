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

package com.nvidia.spark.rapids.ress.codec;

import ai.rapids.cudf.HostMemoryBuffer;

import java.nio.ByteBuffer;

/**
 * Compresses one partition with a {@link RessCodec} into a per-thread cuDF
 * {@link HostMemoryBuffer} scratch (outside MaxDirectMemorySize, so no System.gc() via
 * java.nio.Bits). The scratch is reused per thread and grown up to {@code scratchRetainCap}.
 * Larger inputs get a transient buffer so one oversized partition cannot pin a huge scratch.
 */
public final class RessCompressor {

    private final RessCodec codec;
    private final int scratchRetainCap;
    private final ThreadLocal<HostMemoryBuffer> threadScratch = new ThreadLocal<>();

    /**
     * @param codec the codec Spark's reader expects ({@link RessCodec#fromConf})
     * @param ipcCompressFrameBytes the retained scratch holds the compressed bound of this size
     */
    public RessCompressor(RessCodec codec, long ipcCompressFrameBytes) {
        this.codec = codec;
        long f = Math.max(1L, ipcCompressFrameBytes);
        this.scratchRetainCap = (int) Math.min((long) Integer.MAX_VALUE - 64, f + f / 64L + 1024L);
    }

    @Override
    public String toString() {
        return codec + " scratchRetainCap=" + scratchRetainCap;
    }

    /**
     * Compresses {@code src[srcOff, srcOff+srcLen)} and returns a view of {@code [0, written)}.
     * The view aliases the thread scratch: valid until the next call on this thread (retained) or
     * {@link Scratch#close()} (transient). Callers copy the bytes out before compressing again.
     */
    public Scratch compressToScratch(ByteBuffer src, int srcOff, int srcLen) {
        if (srcLen == 0) {
            return new Scratch(ByteBuffer.allocate(0), null);
        }
        int maxComp = codec.maxCompressedLength(srcLen);
        HostMemoryBuffer transientBuf = null;
        HostMemoryBuffer scratchBuf;
        if (maxComp <= scratchRetainCap) {
            scratchBuf = threadScratch.get();
            if (scratchBuf == null || scratchBuf.getLength() < maxComp) {
                if (scratchBuf != null) {
                    try { scratchBuf.close(); } catch (Throwable ignored) {}
                }
                scratchBuf = HostMemoryBuffer.allocate(Math.max(maxComp, 64 * 1024), false);
                threadScratch.set(scratchBuf);
            }
        } else {
            scratchBuf = HostMemoryBuffer.allocate(maxComp, false);
            transientBuf = scratchBuf;
        }
        ByteBuffer scratch = scratchBuf.asByteBuffer();
        int written = codec.compress(src, srcOff, srcLen, scratch, 0, maxComp);
        ByteBuffer view = scratch.duplicate();
        view.position(0);
        view.limit(written);
        return new Scratch(view, transientBuf);
    }

    /** Compressed-bytes view plus the optional transient buffer that {@link #close()} frees. */
    public static final class Scratch implements AutoCloseable {
        public final ByteBuffer view;
        private final HostMemoryBuffer transientBuf;

        Scratch(ByteBuffer view, HostMemoryBuffer transientBuf) {
            this.view = view;
            this.transientBuf = transientBuf;
        }

        @Override
        public void close() {
            if (transientBuf != null) {
                try { transientBuf.close(); } catch (Throwable ignored) {}
            }
        }
    }

    public RessCodec codec() {
        return codec;
    }

    // ---- Handoff block header ----

    /** Wire algo byte of the 17-byte block header read by the handoff reader. */
    public static final byte ALGO_NONE = 0;
    public static final byte ALGO_LZ4  = 1;
    public static final byte ALGO_ZSTD = 2;

    /** Header algo byte for a {@link RessCodec#name()}. */
    public static byte algoOf(String codecName) {
        switch (codecName) {
            case "none": return ALGO_NONE;
            case "lz4":  return ALGO_LZ4;
            case "zstd": return ALGO_ZSTD;
            default: throw new IllegalArgumentException("Unsupported codec: " + codecName);
        }
    }

    /** 17-byte per-block header for the handoff reader, big-endian:
     *  [algo:1B][rawLen:8B][compLen:8B]. compLen is the payload length on the wire. */
    public static byte[] buildHeaderBytes(byte algo, long rawLen, long compLen) {
        byte[] h = new byte[17];
        h[0] = algo;
        for (int j = 0; j < 8; j++) {
            h[1 + j] = (byte) (rawLen >>> (56 - 8 * j));
            h[9 + j] = (byte) (compLen >>> (56 - 8 * j));
        }
        return h;
    }

    public static int headerSize() {
        return 17;
    }
}
