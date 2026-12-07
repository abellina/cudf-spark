/*
 * Copyright (c) 2026, NVIDIA CORPORATION.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 */

package com.nvidia.spark.rapids.ress.memory;

import ai.rapids.cudf.HostMemoryBuffer;
import com.nvidia.spark.rapids.ress.metrics.RessGauges;
import io.netty.buffer.AbstractReferenceCountedByteBuf;
import io.netty.buffer.ByteBuf;
import io.netty.buffer.ByteBufAllocator;

import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.channels.FileChannel;
import java.nio.channels.GatheringByteChannel;
import java.nio.channels.ScatteringByteChannel;
import java.nio.channels.ClosedChannelException;
import java.util.concurrent.ConcurrentLinkedQueue;
import java.util.concurrent.atomic.AtomicInteger;

/**
 * Zero-copy {@link ByteBuf} wrapping a slice of a cuDF
 * {@link HostMemoryBuffer}. The wrapper holds the slice's ref-count
 * (cuDF) for the lifetime of the ByteBuf; when Netty's refcount hits 0
 * (deallocate), we close the slice and let cuDF reclaim the memory
 * back to the pinned pool when the parent's last retainer releases.
 *
 * <p>Read-only. Capacity is fixed at construction. Avoids the per-
 * fetch memcpy that the prior raw-mem path paid (slab → pooled direct
 * ByteBuf via {@code writeBytes}).
 *
 * <p>NOTE: callers must ensure the slice they pass already holds the
 * cuDF retain (typically via {@code parent.slice(off, len)} which
 * incRefs the parent). On deallocate we call {@code slice.close()} to
 * decrement the cuDF refcount; at refcnt=0 cuDF returns the underlying
 * memory to the pool.
 */
public final class HostMemoryByteBuf extends AbstractReferenceCountedByteBuf {

    private final HostMemoryBuffer parent;
    /** Direct ByteBuffer view onto the parent sub-region [offset,offset+length). Aliases the
     *  parent's memory; readers create their own duplicates as needed. */
    private final ByteBuffer view;
    private final int length;
    private final ByteBufAllocator allocator;
    /** Byte offset of this view within {@link #parent}. */
    private final long offset;
    /** Receive-pool size class of {@link #parent}, or -1 when it is not recyclable. */
    private final int poolClass;

    // Receive-buffer free lists, one per power-of-two size class from 4 KiB to 1 MiB (the proxy
    // fetch client reads up to 1 MiB per socket read; see RessBlockHandler). Each socket read
    // allocates one of these; recycling them avoids a tracked host allocation and free
    // (HostAlloc -> RmmSpark.cpuAllocate/cpuDeallocate) per read.
    private static final int MIN_CLASS_SHIFT = 12;
    private static final int MAX_CLASS_SHIFT = 20;
    private static final int NUM_CLASSES = MAX_CLASS_SHIFT - MIN_CLASS_SHIFT + 1;
    // Free-list capacity per size class, in bytes: 256 buffers of 1 MiB up to 65536 of 4 KiB.
    // Received buffers stay referenced until their batch is decoded. sparkh NDS-H with 64 KiB reads:
    // at 512 buffers per class (f83) 22.5-24.7% of allocations missed, each 106-134 us in HostAlloc
    // (its monitor), and pool-full frees equalled misses within 0.2%; at 256 MiB per class (f84)
    // 9.3-11.7% missed.
    private static final long POOL_BYTES_PER_CLASS = 256L << 20;
    @SuppressWarnings("unchecked")
    private static final ConcurrentLinkedQueue<HostMemoryBuffer>[] FREE =
        new ConcurrentLinkedQueue[NUM_CLASSES];
    private static final AtomicInteger[] FREE_COUNT = new AtomicInteger[NUM_CLASSES];
    static {
        for (int i = 0; i < NUM_CLASSES; i++) {
            FREE[i] = new ConcurrentLinkedQueue<>();
            FREE_COUNT[i] = new AtomicInteger();
        }
    }

    /** Buffers kept on the free list of size class {@code cls}. */
    static int maxPooled(int cls) {
        return (int) (POOL_BYTES_PER_CLASS >>> (cls + MIN_CLASS_SHIFT));
    }

    /** Size class for a request of {@code capacity} bytes, or -1 above the largest class. */
    private static int sizeClass(int capacity) {
        if (capacity > (1 << MAX_CLASS_SHIFT)) return -1;
        int shift = 32 - Integer.numberOfLeadingZeros(Math.max(1, capacity) - 1);
        return Math.max(shift, MIN_CLASS_SHIFT) - MIN_CLASS_SHIFT;
    }

    /** Close every pooled receive buffer. */
    public static void clearReceivePool() {
        for (int i = 0; i < NUM_CLASSES; i++) {
            HostMemoryBuffer b;
            while ((b = FREE[i].poll()) != null) {
                FREE_COUNT[i].decrementAndGet();
                try { b.close(); } catch (Throwable ignored) { }
            }
        }
    }

    /** Number of pooled receive buffers across all classes. */
    static int receivePoolSize() {
        int n = 0;
        for (AtomicInteger c : FREE_COUNT) n += c.get();
        return n;
    }

    private HostMemoryByteBuf(HostMemoryBuffer parent, long offset, int length) {
        this(parent, offset, length, false);
    }

    /** @param writable when true the buffer starts EMPTY (writerIndex=0) so Netty can use it as a
     *  socket-read / frame-decode target that lands bytes DIRECTLY in the HostMemoryBuffer; when
     *  false it starts FULL (writerIndex=length) as a read view over already-present bytes. */
    private HostMemoryByteBuf(HostMemoryBuffer parent, long offset, int length, boolean writable) {
        this(parent, offset, length, writable, -1);
    }

    private HostMemoryByteBuf(HostMemoryBuffer parent, long offset, int length, boolean writable,
                              int poolClass) {
        super(writable ? length : Integer.MAX_VALUE);
        this.poolClass = poolClass;
        this.offset = offset;
        if (parent == null) throw new NullPointerException("parent");
        this.parent = parent;
        this.length = length;
        ByteBuffer bb = parent.asByteBuffer(offset, length);
        bb.order(ByteOrder.BIG_ENDIAN);
        this.view = bb;
        this.allocator = HostMemoryByteBufAllocator.INSTANCE;
        setIndex(0, writable ? 0 : length);
    }

    /** Allocate a FRESH writable buffer backed by a new pageable {@code HostMemoryBuffer} of
     *  {@code capacity} bytes. Used by {@link HostMemoryByteBufAllocator} so Netty's per-read recv
     *  buffer (and frame-decode target) is off-heap host memory, never Netty's DIRECT arena. */
    public static HostMemoryByteBuf allocate(int capacity) {
        int cap = Math.max(1, capacity);
        int cls = sizeClass(cap);
        HostMemoryBuffer hmb = null;
        if (cls >= 0) {
            cap = 1 << (cls + MIN_CLASS_SHIFT);
            hmb = FREE[cls].poll();
            if (hmb != null) {
                FREE_COUNT[cls].decrementAndGet();
            }
        }
        if (hmb == null) {
            long allocStartNs = System.nanoTime();
            hmb = HostMemoryBuffer.allocate(cap, false);
            RessGauges.addReadBufMiss(System.nanoTime() - allocStartNs);
        } else {
            RessGauges.incReadBufHit();
        }
        try {
            return new HostMemoryByteBuf(hmb, 0, cap, true, cls);
        } catch (RuntimeException re) {
            try { hmb.close(); } catch (Throwable ignored) { }
            throw re;
        }
    }

    /** Wrap a sub-region of {@code parent} WITHOUT slicing: incRefCount the parent and address it
     *  by (offset,length). Avoids the per-block HostMemoryBuffer slice + MemoryCleaner registration
     *  that parent.slice() would create. On deallocate we decRef the parent. */
    public static HostMemoryByteBuf wrap(HostMemoryBuffer parent, long offset, long length) {
        if (length > Integer.MAX_VALUE) {
            throw new IllegalArgumentException(
                "HostMemoryByteBuf only supports lengths <= 2GiB, got " + length);
        }
        parent.incRefCount();
        try {
            return new HostMemoryByteBuf(parent, offset, (int) length);
        } catch (RuntimeException re) {
            try { parent.close(); } catch (Throwable ignored) {}
            throw re;
        }
    }

    /** Wrap a FRESH buffer whose ownership transfers to this ByteBuf (no incRefCount):
     *  deallocate closes the caller's ref. */
    public static HostMemoryByteBuf wrapOwned(HostMemoryBuffer owned) {
        long len = owned.getLength();
        if (len > Integer.MAX_VALUE) {
            try { owned.close(); } catch (Throwable ignored) {}
            throw new IllegalArgumentException("HostMemoryByteBuf <= 2GiB, got " + len);
        }
        try {
            return new HostMemoryByteBuf(owned, 0, (int) len);
        } catch (RuntimeException re) {
            try { owned.close(); } catch (Throwable ignored) {}
            throw re;
        }
    }

    /** Address of this buffer's first byte. */
    long address() {
        return parent.getAddress() + offset;
    }

    /** The backing HostMemoryBuffer. */
    HostMemoryBuffer hostBuffer() {
        return parent;
    }

    @Override
    protected void deallocate() {
        // Recycle a receive buffer only when this view holds the sole reference to its memory.
        if (poolClass >= 0 && parent.getRefCount() == 1) {
            if (FREE_COUNT[poolClass].incrementAndGet() <= maxPooled(poolClass)) {
                FREE[poolClass].offer(parent);
                return;
            }
            FREE_COUNT[poolClass].decrementAndGet();
            RessGauges.incReadBufPoolFull();
        }
        try { parent.close(); } catch (Throwable ignored) {
            // refcnt may already be 0 under teardown races; benign.
        }
    }

    public int cudfRefCount() {
        try {
            return parent.getRefCount();
        } catch (Throwable ignored) {
            return -1;
        }
    }

    // -------- core capacity / metadata --------

    @Override public int capacity() { return length; }
    @Override public ByteBuf capacity(int newCapacity) {
        // Fixed-size wrapper.
        if (newCapacity != length) {
            throw new UnsupportedOperationException(
                "HostMemoryByteBuf is fixed-capacity (" + length + ")");
        }
        return this;
    }
    @Override public int maxCapacity() { return length; }
    @Override public ByteBufAllocator alloc() { return allocator; }
    @Override public ByteOrder order() { return ByteOrder.BIG_ENDIAN; }
    @Override public ByteBuf unwrap() { return null; }
    @Override public boolean isDirect() { return view.isDirect(); }
    @Override public boolean hasArray() { return false; }
    @Override public byte[] array() { throw new UnsupportedOperationException(); }
    @Override public int arrayOffset() { throw new UnsupportedOperationException(); }
    @Override public boolean hasMemoryAddress() { return false; }
    @Override public long memoryAddress() { throw new UnsupportedOperationException(); }

    // -------- single-byte/word getters (relative; index against view) --------

    @Override
    protected byte _getByte(int index) { return view.get(index); }
    @Override
    protected short _getShort(int index) { return view.getShort(index); }
    @Override
    protected short _getShortLE(int index) {
        short v = view.getShort(index);
        return Short.reverseBytes(v);
    }
    @Override
    protected int _getUnsignedMedium(int index) {
        return ((view.get(index)     & 0xff) << 16)
             | ((view.get(index + 1) & 0xff) <<  8)
             |  (view.get(index + 2) & 0xff);
    }
    @Override
    protected int _getUnsignedMediumLE(int index) {
        return  (view.get(index)         & 0xff)
             | ((view.get(index + 1) & 0xff) <<  8)
             | ((view.get(index + 2) & 0xff) << 16);
    }
    @Override
    protected int _getInt(int index) { return view.getInt(index); }
    @Override
    protected int _getIntLE(int index) { return Integer.reverseBytes(view.getInt(index)); }
    @Override
    protected long _getLong(int index) { return view.getLong(index); }
    @Override
    protected long _getLongLE(int index) { return Long.reverseBytes(view.getLong(index)); }

    // -------- absolute getBytes (the calls Netty's transferTo / writers use) --------

    @Override
    public ByteBuf getBytes(int index, ByteBuf dst, int dstIndex, int length) {
        checkDstIndex(index, length, dstIndex, dst.capacity());
        if (dst.hasArray()) {
            ByteBuffer slice = view.duplicate();
            slice.position(index).limit(index + length);
            // copy into dst's array
            dst.setBytes(dstIndex, slice);
        } else {
            ByteBuffer slice = view.duplicate();
            slice.position(index).limit(index + length);
            dst.setBytes(dstIndex, slice);
        }
        return this;
    }

    @Override
    public ByteBuf getBytes(int index, byte[] dst, int dstIndex, int length) {
        ByteBuffer slice = view.duplicate();
        slice.position(index).limit(index + length);
        slice.get(dst, dstIndex, length);
        return this;
    }

    @Override
    public ByteBuf getBytes(int index, ByteBuffer dst) {
        ByteBuffer slice = view.duplicate();
        int n = dst.remaining();
        slice.position(index).limit(index + n);
        dst.put(slice);
        return this;
    }

    @Override
    public ByteBuf getBytes(int index, OutputStream out, int length) throws IOException {
        ByteBuffer slice = view.duplicate();
        slice.position(index).limit(index + length);
        if (slice.hasArray()) {
            out.write(slice.array(), slice.arrayOffset() + slice.position(), length);
        } else {
            byte[] tmp = new byte[Math.min(length, 8 * 1024)];
            int rem = length;
            int off = index;
            while (rem > 0) {
                int n = Math.min(rem, tmp.length);
                slice.position(off).limit(off + n);
                slice.get(tmp, 0, n);
                out.write(tmp, 0, n);
                off += n; rem -= n;
            }
        }
        return this;
    }

    @Override
    public int getBytes(int index, GatheringByteChannel out, int length) throws IOException {
        ByteBuffer slice = view.duplicate();
        slice.position(index).limit(index + length);
        return out.write(slice);
    }

    @Override
    public int getBytes(int index, FileChannel out, long position, int length) throws IOException {
        ByteBuffer slice = view.duplicate();
        slice.position(index).limit(index + length);
        return out.write(slice, position);
    }

    // -------- setters / writes: land bytes straight into the off-heap HostMemoryBuffer --------
    // Every write targets `view`, a DIRECT ByteBuffer aliasing the HostMemoryBuffer's native
    // memory. The channel variants do `channel.read(directView)` so socket/file bytes go DIRECTLY
    // into off-heap host memory with NO heap byte[] bounce -- this is what makes the peer-fetch
    // recv path allocate zero Netty DIRECT and copy nothing through the JVM heap.

    /** A fresh DIRECT slice view [index, index+length) for writing; still off-heap. */
    private ByteBuffer writeSlice(int index, int length) {
        ByteBuffer dst = view.duplicate();   // duplicate of a direct buffer is still direct
        dst.limit(index + length).position(index);
        return dst;
    }

    @Override protected void _setByte(int index, int value)   { view.put(index, (byte) value); }
    @Override protected void _setShort(int index, int value)  { view.putShort(index, (short) value); }
    @Override protected void _setShortLE(int index, int value) {
        view.putShort(index, Short.reverseBytes((short) value));
    }
    @Override protected void _setMedium(int index, int value) {
        view.put(index,     (byte) (value >>> 16));
        view.put(index + 1, (byte) (value >>> 8));
        view.put(index + 2, (byte)  value);
    }
    @Override protected void _setMediumLE(int index, int value) {
        view.put(index,     (byte)  value);
        view.put(index + 1, (byte) (value >>> 8));
        view.put(index + 2, (byte) (value >>> 16));
    }
    @Override protected void _setInt(int index, int value)    { view.putInt(index, value); }
    @Override protected void _setIntLE(int index, int value)  { view.putInt(index, Integer.reverseBytes(value)); }
    @Override protected void _setLong(int index, long value)  { view.putLong(index, value); }
    @Override protected void _setLongLE(int index, long value) { view.putLong(index, Long.reverseBytes(value)); }

    @Override public ByteBuf setBytes(int index, ByteBuf src, int srcIndex, int length) {
        if (length == 0) return this;
        if (src.nioBufferCount() > 0) {
            ByteBuffer dst = writeSlice(index, length);
            for (ByteBuffer b : src.nioBuffers(srcIndex, length)) { dst.put(b); }
        } else if (src.hasArray()) {
            writeSlice(index, length).put(src.array(), src.arrayOffset() + srcIndex, length);
        } else {
            for (int i = 0; i < length; i++) { view.put(index + i, src.getByte(srcIndex + i)); }
        }
        return this;
    }

    @Override public ByteBuf setBytes(int index, byte[] src, int srcIndex, int length) {
        writeSlice(index, length).put(src, srcIndex, length);
        return this;
    }

    @Override public ByteBuf setBytes(int index, ByteBuffer src) {
        writeSlice(index, src.remaining()).put(src);
        return this;
    }

    @Override public int setBytes(int index, InputStream in, int length) throws IOException {
        // NOT the socket path (that is the ScatteringByteChannel overload below). InputStream has
        // no direct-buffer read, so a small transient heap staging is unavoidable here; this path
        // is cold (not used for peer-fetch receive).
        if (length == 0) { return 0; }
        byte[] tmp = new byte[length];
        int total = 0;
        while (total < length) {
            int n = in.read(tmp, total, length - total);
            if (n < 0) { break; }
            total += n;
        }
        if (total > 0) { writeSlice(index, total).put(tmp, 0, total); }
        return total == 0 ? -1 : total;
    }

    @Override public int setBytes(int index, ScatteringByteChannel in, int length) throws IOException {
        // THE socket-read path: single channel.read into the DIRECT off-heap view -> kernel writes
        // socket bytes straight into host memory. No heap. Netty's outer read loop handles partials.
        ByteBuffer dst = writeSlice(index, length);
        try {
            return in.read(dst);
        } catch (ClosedChannelException ignored) {
            return -1;
        }
    }

    @Override public int setBytes(int index, FileChannel in, long position, int length) throws IOException {
        ByteBuffer dst = writeSlice(index, length);
        try {
            return in.read(dst, position);
        } catch (ClosedChannelException ignored) {
            return -1;
        }
    }

    // -------- copy / nioBuffer / view exports --------

    @Override
    public ByteBuf copy(int index, int length) {
        // Caller wants an independent owned buffer — fall back to a
        // pooled direct ByteBuf and copy into it. Caller pays the cost
        // explicitly here.
        ByteBuf dst = alloc().directBuffer(length, length);
        ByteBuffer slice = view.duplicate();
        slice.position(index).limit(index + length);
        dst.writeBytes(slice);
        return dst;
    }

    @Override public int nioBufferCount() { return 1; }
    @Override
    public ByteBuffer nioBuffer(int index, int length) {
        ByteBuffer slice = view.duplicate();
        slice.position(index).limit(index + length);
        return slice;
    }

    ByteBuffer writableNioBuffer(int index, int length) {
        return nioBuffer(index, length);
    }
    @Override
    public ByteBuffer internalNioBuffer(int index, int length) {
        return nioBuffer(index, length);
    }
    @Override
    public ByteBuffer[] nioBuffers(int index, int length) {
        return new ByteBuffer[] { nioBuffer(index, length) };
    }
}
