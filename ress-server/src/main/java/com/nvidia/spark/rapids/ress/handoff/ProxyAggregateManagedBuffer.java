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
import com.nvidia.spark.rapids.ress.memory.MultiTierManagedBuffer;

import org.apache.spark.network.buffer.ManagedBuffer;
import io.netty.buffer.ByteBuf;
import io.netty.buffer.Unpooled;
import java.nio.ByteBuffer;
import java.io.IOException;
import java.util.ArrayList;
import java.io.InputStream;
import java.io.SequenceInputStream;
import java.util.Collections;
import java.util.List;
/**
 * Aggregate proxy response that preserves fetched pieces instead of staging
 * them into one direct ByteBuffer. Remote peer pieces arrive as
 * NettyManagedBuffers; convertToNetty() turns those into retained duplicate
 * ByteBufs and immediately drops this buffer's ownership retain.
 */
final class ProxyAggregateManagedBuffer extends ManagedBuffer {
    private final ArrayList<ManagedBuffer> pieces;
    private final long size;
    private boolean released;

    ProxyAggregateManagedBuffer(ArrayList<ManagedBuffer> pieces) {
        this.pieces = new ArrayList<>(pieces);
        long total = 0;
        for (ManagedBuffer piece : pieces) {
            total += piece.size();
        }
        this.size = total;
    }

    @Override
    public long size() {
        return size;
    }

    @Override
    public ByteBuffer nioByteBuffer() throws IOException {
        synchronized (this) {
            if (released) {
                throw new IOException("proxy aggregate buffer already released");
            }
            // Single-piece proxy fetch (the common case): return the
            // piece's OWN buffer -- DIRECT for a Netty network receive buffer -- with NO
            // heap allocation and NO copy, so the handoff decoder reads straight from
            // direct memory (zero-copy zstd). Only the (rare) multi-piece case copies.
            if (pieces.size() == 1) {
                return pieces.get(0).nioByteBuffer();
            }
            int total = boundedSize();
            ByteBuffer out = ByteBuffer.allocate(total);
            for (ManagedBuffer piece : pieces) {
                out.put(piece.nioByteBuffer());
            }
            out.flip();
            return out;
        }
    }

    @Override
    public InputStream createInputStream() throws IOException {
        // Chain each piece's own InputStream. Avoids the heap allocation
        // + 2x copy the legacy implementation did (allocate `total` bytes,
        // nioByteBuffer-copy each piece in, then byte[]-copy out).
        // Hot path: handoff decode streams hundreds of MB through here.
        List<InputStream> streams =
            new ArrayList<>(pieces.size());
        synchronized (this) {
            if (released) {
                throw new IOException("proxy aggregate buffer already released");
            }
            for (ManagedBuffer piece : pieces) {
                streams.add(piece.createInputStream());
            }
        }
        return new SequenceInputStream(
            Collections.enumeration(streams));
    }

    @Override
    public ManagedBuffer retain() {
        return this;
    }

    @Override
    public ManagedBuffer release() {
        releasePieces();
        return this;
    }

    @Override
    public Object convertToNetty() throws IOException {
        ArrayList<ManagedBuffer> owned = claimPieces();
        ArrayList<ByteBuf> bufs = new ArrayList<>(owned.size());
        boolean success = false;
        try {
            for (ManagedBuffer piece : owned) {
                if (piece instanceof MultiTierManagedBuffer) {
                    bufs.add(Unpooled.wrappedBuffer(piece.nioByteBuffer()));
                } else {
                    Object netty = piece.convertToNetty();
                    if (!(netty instanceof ByteBuf)) {
                        throw new IOException(
                            "proxy aggregate piece did not convert to ByteBuf: "
                                + netty.getClass().getName());
                    }
                    bufs.add((ByteBuf) netty);
                }
            }
            ByteBuf out = bufs.isEmpty()
                ? Unpooled.EMPTY_BUFFER
                : Unpooled.wrappedBuffer(bufs.size(), bufs.toArray(new ByteBuf[0]));
            success = true;
            return out;
        } finally {
            for (ManagedBuffer piece : owned) {
                try { piece.release(); } catch (Throwable ignored) {}
            }
            if (!success) {
                for (ByteBuf buf : bufs) {
                    try { buf.release(); } catch (Throwable ignored) {}
                }
            }
        }
    }

    // Spark 4.0 ManagedBuffer API (no @Override: absent in Spark 3.5). Called only with
    // spark.ssl.rpc.enabled; RESS does not support SSL RPC.
    public Object convertToNettyForSsl() {
        throw new UnsupportedOperationException("[RESS] SSL RPC (spark.ssl.rpc.enabled) is not supported");
    }

    private int boundedSize() throws IOException {
        if (size > Integer.MAX_VALUE) {
            throw new IOException("proxy aggregate too large to materialize: " + size);
        }
        return (int) size;
    }

    private synchronized ArrayList<ManagedBuffer> claimPieces() throws IOException {
        if (released) {
            throw new IOException("proxy aggregate buffer already released");
        }
        released = true;
        return new ArrayList<>(pieces);
    }

    private void releasePieces() {
        ArrayList<ManagedBuffer> owned;
        synchronized (this) {
            if (released) {
                return;
            }
            released = true;
            owned = new ArrayList<>(pieces);
        }
        for (ManagedBuffer piece : owned) {
            try { piece.release(); } catch (Throwable ignored) {}
        }
    }
}
