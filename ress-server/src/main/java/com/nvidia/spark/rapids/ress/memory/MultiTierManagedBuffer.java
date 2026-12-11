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

package com.nvidia.spark.rapids.ress.memory;

import com.nvidia.spark.rapids.ress.metrics.RessGauges;
import com.nvidia.spark.rapids.ress.metrics.RessStall;

import java.io.ByteArrayInputStream;
import java.io.File;
import java.io.EOFException;
import java.io.IOException;
import java.io.InputStream;
import java.io.SequenceInputStream;
import java.nio.ByteBuffer;
import java.nio.MappedByteBuffer;
import java.nio.channels.FileChannel;
import java.nio.channels.WritableByteChannel;

import io.netty.buffer.ByteBuf;
import io.netty.buffer.ByteBufInputStream;
import org.apache.spark.network.buffer.ManagedBuffer;
import org.apache.spark.network.util.AbstractFileRegion;
import java.nio.channels.GatheringByteChannel;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicReference;
import java.util.logging.Logger;

/**
 * A {@link ManagedBuffer} over one served range of a map output: per-(partition, batch) chunks,
 * each a {@link MemChunk} (pageable host memory) or {@link DiskChunk} (.cdata region), sent
 * back to back by {@link #convertToNetty} without copying into Java heap. Each chunk may carry a
 * block header written before its body (the handoff reader's 17-byte header); chunks for the
 * stock reader have none.
 */
public final class MultiTierManagedBuffer extends ManagedBuffer {

  private static final Logger LOG =
      Logger.getLogger(MultiTierManagedBuffer.class.getName());

  /** Slow-disk-read log threshold in ms for one transferTo() call. */
  private static final long SLOW_DISK_READ_MS = 50L;

  private static final byte[] NO_HEADER = new byte[0];

  /** Release hook fired exactly once (region deallocate() or release()); BypassMapState uses it
   *  to drop the serve's reference so map files are unlinked after the last serve. */
  private final AtomicReference<Runnable> onRelease;
  /** Log a [RESS] body-sent line per buffer when Netty finishes sending. See RessConf.sendLog. */
  private final boolean sendLog;

  /** Chunks served back to back; not modified after construction. */
  private final List<BodyChunk> chunks;
  /** Sum of the chunk wire lengths (header + body). */
  private final long size;
  /** Set when convertToNetty() runs; the sendLog body-sent line measures wire time from it. */
  private volatile long convertedAtNs = -1L;
  /** Chunk resource ownership (MemChunk bodies, DiskChunk fds): the CAS winner of release()
   *  or convertToNetty() owns cleanup, so an unserved stream still frees its pool slots. */
  private final AtomicBoolean ownsBodyChunks =
      new AtomicBoolean(true);
  private final AtomicBoolean nettyClaim = new AtomicBoolean(false);

  /** Per-response send timeline for the sendLog body-sent line (null-safe; written by the
   *  serving threads, read once in fireOnRelease after Netty finishes). */
  static final class SendStats {
    volatile long writeCalledNs = -1L;     // RessChunkFetchHandler.writeSuccess
    volatile long pendingAtWrite = -1L;    // channel outbound bytes pending at that moment
    volatile int pendingMsgsAtWrite = -1;  // channel outbound entries (FileRegions count 0 bytes)
    volatile String channelId = "-";
    long firstCallNs = -1L;                // first MultiSegmentRegion.transferTo
    long lastCallEndNs = -1L;
    long calls, zeroCalls, inCallNs, maxGapNs;
  }
  private final SendStats sendStats = new SendStats();

  /** Record when the serve handed this buffer to writeAndFlush and how many bytes were already
   *  pending on the channel (sendLog only). */
  public void noteWriteCalled(long pendingOutboundBytes) {
    noteWriteCalled(pendingOutboundBytes, -1, "-");
  }

  public void noteWriteCalled(long pendingOutboundBytes, int pendingMsgs, String channelId) {
    if (!sendLog) return;
    sendStats.pendingMsgsAtWrite = pendingMsgs;
    sendStats.channelId = channelId;
    sendStats.pendingAtWrite = pendingOutboundBytes;
    sendStats.writeCalledNs = System.nanoTime();
  }

  /**
   * One-shot claim arbitrating the serve write (called before ctx.writeAndFlush) against the
   * release path (sweep / channelClosed); the loser must not touch the buffer. False means the
   * buffer was already released and the write must be aborted.
   */
  public boolean claimForNettyWrite() { return nettyClaim.compareAndSet(false, true); }

  /** Release-path claim; false means a serve write owns the buffer and Netty frees it. */
  public boolean claimForReleaseBySweep() { return nettyClaim.compareAndSet(false, true); }

  private MultiTierManagedBuffer(List<BodyChunk> bodyChunks,
                                 Runnable onRelease,
                                 boolean sendLog) {
    this.sendLog = sendLog;
    this.chunks = bodyChunks;
    long n = 0;
    for (BodyChunk c : bodyChunks) n += c.wireLength();
    this.size = n;
    this.onRelease = new AtomicReference<>(onRelease);
  }

  /** One per-(partition,batch) block: a .cdata region ({@link DiskChunk}) or pageable-memory
   *  view ({@link MemChunk}), so the serve never waits on the disk drain. The header (empty if
   *  none) is always in memory and is written before the body. */
  public abstract static class BodyChunk {
    final byte[] header;
    BodyChunk(byte[] header) { this.header = header == null ? NO_HEADER : header; }
    /** Body bytes, excluding the header. */
    abstract long bodyLength();
    long wireLength() { return header.length + bodyLength(); }
    /** Free what the chunk holds: its pool slot (MemChunk) or its fd (DiskChunk). */
    abstract void release();
    /** Append the body bytes (no header) to {@code buf}. */
    abstract void readBodyInto(ByteBuffer buf) throws IOException;
    /** A stream over the body bytes (no header). */
    abstract InputStream openBodyStream() throws IOException;

    /** Append header + body to {@code buf}. */
    void readInto(ByteBuffer buf) throws IOException {
      buf.put(header);
      readBodyInto(buf);
    }
    /** A stream over header + body. */
    InputStream openStream() throws IOException {
      InputStream body = openBodyStream();
      return header.length == 0
          ? body
          : new SequenceInputStream(new ByteArrayInputStream(header), body);
    }
  }

  /** Disk block: {@code length} bytes of {@code file} at {@code offset}, sent with sendfile. */
  public static final class DiskChunk extends BodyChunk {
    final File file;
    final long offset;
    final long length;
    // Lazily opened + fd-budgeted; shared per-file across DiskChunks via ServeFileChannels.
    private final ServeFileChannels fileChannels;
    private FileChannel channel;
    private boolean acquired;
    public DiskChunk(File file, long offset, long length, ServeFileChannels fileChannels) {
      this(NO_HEADER, file, offset, length, fileChannels);
    }
    public DiskChunk(byte[] header, File file, long offset, long length,
                     ServeFileChannels fileChannels) {
      super(header);
      this.file = file;
      this.offset = offset;
      this.length = length;
      this.fileChannels = fileChannels;
    }
    /** Lazily acquire the shared fd-budgeted channel on first read, so building a chunk list
     *  holds no fds; blocks while the open-file budget is exhausted. */
    synchronized FileChannel channel() throws IOException {
      if (!acquired) {
        channel = fileChannels.acquire(file);
        acquired = true;
      }
      return channel;
    }
    @Override long bodyLength() { return length; }
    @Override void release() { close(); }
    @Override void readBodyInto(ByteBuffer buf) throws IOException {
      long pos = offset;
      long remaining = length;
      while (remaining > 0) {
        int target = (int) Math.min(remaining, buf.remaining());
        int oldLimit = buf.limit();
        buf.limit(buf.position() + target);
        int n = channel().read(buf, pos);
        buf.limit(oldLimit);
        if (n < 0) {
          throw new EOFException(String.format(
              "[RESS] disk block truncated file=%s offset=%d length=%d at=%d",
              file, offset, length, pos));
        }
        pos += n; remaining -= n;
      }
    }
    @Override InputStream openBodyStream() { return new DiskChunkInputStream(this); }
    synchronized void close() {
      if (acquired) {
        acquired = false;
        channel = null;
        fileChannels.release(file);
      }
    }
  }

  /** In-memory block: a view of the compressed bytes in the pageable pool. The chunk owns the
   *  already-retained ByteBuf passed in; it is released by the region's deallocate() or by
   *  {@link #releaseUnservedChunks}. */
  public static final class MemChunk extends BodyChunk {
    final ByteBuf body;
    final int length;
    public MemChunk(ByteBuf body) {
      this(body, body == null ? 0 : body.readableBytes());
    }
    public MemChunk(ByteBuf body, int requestedLength) {
      this(NO_HEADER, body, requestedLength);
    }
    /** Throws if {@code body} is shorter than {@code requestedLength} (truncated block). */
    public MemChunk(byte[] header, ByteBuf body, int requestedLength) {
      super(header);
      int readable = boundedReadableBytes(body, requestedLength);
      if (requestedLength < 0 || readable < requestedLength) {
        throw new IllegalArgumentException(String.format(
            "[RESS] in-memory block shorter than its length: requested=%d readable=%d",
            requestedLength, readable));
      }
      this.body = body;
      this.length = requestedLength;
    }
    @Override long bodyLength() { return length; }
    @Override void release() {
      try { body.release(); } catch (Throwable ignored) {}
    }
    @Override void readBodyInto(ByteBuffer buf) {
      if (length > 0) {
        buf.put(body.nioBuffer(body.readerIndex(), length));
      }
    }
    /** Zero-copy stream; duplicate() gives an independent reader index, capped at length. */
    @Override InputStream openBodyStream() {
      ByteBuf dup = body.duplicate();
      dup.writerIndex(dup.readerIndex() + length);
      return new ByteBufInputStream(dup);
    }
  }

  private static int boundedReadableBytes(ByteBuf body, int requestedLength) {
    if (body == null || requestedLength <= 0) {
      return 0;
    }
    int maxFromCapacity = Math.max(0, body.capacity() - body.readerIndex());
    return Math.min(requestedLength, Math.min(body.readableBytes(), maxFromCapacity));
  }

  /** Fire the release hook once (from release() or deallocate()); logs body-sent if sendLog. */
  private void fireOnRelease() {
    Runnable r = onRelease.getAndSet(null);
    if (r != null) {
      try { r.run(); } catch (Throwable ignored) { /* never propagate from release path */ }
    }
    // Fires per fetch, so the whole log block is gated on sendLog.
    long t = convertedAtNs;
    if (t > 0 && sendLog) {
      long now = System.nanoTime();
      long wireUs = (now - t) / 1000L;
      String kind = logKind();
      SendStats s = sendStats;
      long w = s.writeCalledNs;
      // queueUs: writeAndFlush -> encoder (convertToNetty); firstUs: encoder -> first transferTo;
      // spanUs: first transferTo -> last transferTo end; tailUs: last transferTo end -> done.
      LOG.info(String.format("[RESS] body-sent kind=%s wireUs=%d size=%d sendGBs=%.2f"
          + " pendKB=%d queueUs=%d firstUs=%d spanUs=%d tailUs=%d calls=%d zero=%d inCallUs=%d"
          + " maxGapUs=%d pendN=%d ch=%s",
          kind, wireUs, size(), wireUs>0 ? (size()/(wireUs/1e6))/1e9 : 0.0,
          s.pendingAtWrite < 0 ? -1L : s.pendingAtWrite / 1024L,
          w > 0 ? (t - w) / 1000L : -1L,
          s.firstCallNs > 0 ? (s.firstCallNs - t) / 1000L : -1L,
          s.firstCallNs > 0 ? (s.lastCallEndNs - s.firstCallNs) / 1000L : -1L,
          s.lastCallEndNs > 0 ? (now - s.lastCallEndNs) / 1000L : -1L,
          s.calls, s.zeroCalls, s.inCallNs / 1000L, s.maxGapNs / 1000L,
          s.pendingMsgsAtWrite, s.channelId));
    }
  }

  /** Tier summary "mem=&lt;n&gt; disk=&lt;n&gt; bytes=&lt;n&gt;" for [RESS_LIFE] SERVED. */
  public static String serveSummary(List<BodyChunk> chunks) {
    int mem = 0, disk = 0;
    long bytes = 0L;
    if (chunks != null) {
      for (BodyChunk c : chunks) {
        bytes += c.wireLength();
        if (c instanceof MemChunk) mem++;
        else if (c instanceof DiskChunk) disk++;
      }
    }
    return "mem=" + mem + " disk=" + disk + " bytes=" + bytes;
  }

  /** Release a chunk list that was never served (DiskChunk fds, MemChunk pool slots). Callers
   *  that fail before {@link #ofBodyChunks} must call this or leak an fd/slot per chunk. */
  public static void releaseUnservedChunks(List<BodyChunk> chunks) {
    if (chunks == null) return;
    for (BodyChunk c : chunks) {
      c.release();
    }
  }

  /** Build the buffer for one served range; it takes ownership of the chunks. */
  public static MultiTierManagedBuffer ofBodyChunks(List<BodyChunk> chunks,
                                                    Runnable onRelease, boolean sendLog) {
    return new MultiTierManagedBuffer(chunks, onRelease, sendLog);
  }

  /** Number of chunks; the local handoff decoder reads each block through the accessors below
   *  instead of the wire. */
  public int handoffChunkCount() {
    return chunks.size();
  }

  /** Block header of chunk i (byte algo @0, BE long rawLen @1, BE long compLen @9). Always in
   *  memory, including for a DiskChunk. */
  public byte[] handoffChunkHeader(int i) {
    return chunks.get(i).header;
  }

  /** Body (compressed payload) length of chunk i, excluding the header. */
  public int handoffChunkPayloadLen(int i) {
    return (int) chunks.get(i).bodyLength();
  }

  /** The MemChunk body of chunk i, or null for a DiskChunk. Not copied; a caller that holds it
   *  past this buffer's release() must retain() it. */
  public ByteBuf handoffChunkMemBody(int i) {
    BodyChunk c = chunks.get(i);
    return (c instanceof MemChunk) ? ((MemChunk) c).body : null;
  }

  /** Read-only mmap of the DiskChunk body of chunk i. The mapping outlives the chunk's
   *  FileChannel, so releasing this buffer does not invalidate it. */
  public MappedByteBuffer handoffChunkMmap(int i) throws IOException {
    DiskChunk dc = (DiskChunk) chunks.get(i);
    return dc.channel().map(FileChannel.MapMode.READ_ONLY, dc.offset, dc.length);
  }

  @Override
  public long size() {
    return size;
  }

  @Override
  public ByteBuffer nioByteBuffer() throws IOException {
    // Copies all chunks into one direct buffer; the serve hot path is convertToNetty().
    long totalL = size;
    if (totalL > Integer.MAX_VALUE) {
      // A single contiguous ByteBuffer caps at 2GiB; truncating here would drop bytes.
      throw new IOException("[RESS] nioByteBuffer materialized size " + totalL
          + " exceeds 2GiB");
    }
    int total = (int) totalL;
    ByteBuffer buf = ByteBuffer.allocateDirect(total);
    materializeInto(buf);
    buf.flip();
    return buf;
  }

  @Override
  public InputStream createInputStream() throws IOException {
    List<InputStream> streams = new ArrayList<>(chunks.size());
    for (BodyChunk c : chunks) {
      streams.add(c.openStream());
    }
    return new SequenceInputStream(Collections.enumeration(streams));
  }

  /**
   * Not supported: the buffer has one owner at a time and release() is idempotent (Spark
   * releases a served buffer twice), so a retain could not keep it alive.
   */
  @Override
  public ManagedBuffer retain() {
    throw new UnsupportedOperationException(
        "[RESS] MultiTierManagedBuffer is not reference counted; retain() is not supported");
  }

  @Override
  public ManagedBuffer release() {
    // Never converted: no Netty region will release the chunks, so release them here.
    if (ownsBodyChunks.compareAndSet(true, false)) {
      releaseUnservedChunks(chunks);
    }
    // Also fired by the region's deallocate(); the first caller wins.
    fireOnRelease();
    return this;
  }

  @Override
  public Object convertToNetty() throws IOException {
    convertedAtNs = System.nanoTime();
    if (!ownsBodyChunks.compareAndSet(true, false)) {
      throw new IOException("MultiTierManagedBuffer already released");
    }
    return new MultiSegmentRegion(chunks, this::fireOnRelease, sendLog ? sendStats : null);
  }

  // Spark 4.0 ManagedBuffer API (no @Override: absent in Spark 3.5). Called only with
  // spark.ssl.rpc.enabled; RESS does not support SSL RPC.
  public Object convertToNettyForSsl() {
    throw new UnsupportedOperationException("[RESS] SSL RPC (spark.ssl.rpc.enabled) is not supported");
  }

  private void materializeInto(ByteBuffer buf) throws IOException {
    for (BodyChunk c : chunks) {
      c.readInto(buf);
    }
  }

  private String logKind() {
    // Per-tier byte split for the body-sent log.
    long memBytes = 0, diskBytes = 0;
    for (BodyChunk c : chunks) {
      if (c instanceof MemChunk) memBytes += c.bodyLength();
      else if (c instanceof DiskChunk) diskBytes += c.bodyLength();
    }
    long memMB  = (memBytes  + (1L << 20) - 1) >>> 20;
    long diskMB = (diskBytes + (1L << 20) - 1) >>> 20;
    return String.format("mem%dMB-disk%dMB", memMB, diskMB);
  }

  /** Netty region emitting each chunk's header then body, in order: DiskChunk bodies via
   *  transferTo (fd closed when done), runs of in-memory segments (headers and MemChunk bodies)
   *  via one gathering write. */
  static final class MultiSegmentRegion extends AbstractFileRegion {
    /** iovec cap per gathering write; well under Linux IOV_MAX (1024). */
    private static final int MAX_GATHER_SEGMENTS = 512;

    private final List<BodyChunk> chunks;
    /** Segments in wire order. An in-memory segment (header or MemChunk body) is a nio view
     *  whose position advances on write; a DiskChunk body is null here and set in disks. */
    private final ByteBuffer[] memBufs;
    private final DiskChunk[] disks;
    private final long totalCount;
    private final Runnable onDeallocate;
    private long transferred;
    private int segIdx;
    private long diskWritten;    // bytes of the current DiskChunk already sent
    private final SendStats stats;   // null unless sendLog

    MultiSegmentRegion(List<BodyChunk> chunks, Runnable onDeallocate) {
      this(chunks, onDeallocate, null);
    }

    MultiSegmentRegion(List<BodyChunk> chunks, Runnable onDeallocate, SendStats stats) {
      this.stats = stats;
      this.chunks = chunks;
      this.onDeallocate = onDeallocate;
      int headerBytes = 0;
      int segs = 0;
      for (BodyChunk c : chunks) {
        if (c.header.length > 0) {
          headerBytes += c.header.length;
          segs++;
        }
        if (c.bodyLength() > 0) segs++;
      }
      // All headers in one direct buffer: a gathering write copies heap components into a
      // temporary direct buffer first.
      ByteBuffer headers = ByteBuffer.allocateDirect(headerBytes);
      this.memBufs = new ByteBuffer[segs];
      this.disks = new DiskChunk[segs];
      long total = 0;
      int s = 0;
      for (BodyChunk c : chunks) {
        if (c.header.length > 0) {
          int at = headers.position();
          headers.put(c.header);
          ByteBuffer h = headers.duplicate();
          h.position(at);
          h.limit(at + c.header.length);
          memBufs[s++] = h.slice();
        }
        if (c.bodyLength() > 0) {
          if (c instanceof MemChunk) {
            MemChunk mc = (MemChunk) c;
            memBufs[s] = mc.body.nioBuffer(mc.body.readerIndex(), mc.length);
          } else {
            disks[s] = (DiskChunk) c;
          }
          s++;
        }
        total += c.wireLength();
      }
      this.totalCount = total;
    }

    @Override public long position() { return 0; }
    @Override public long count() { return totalCount; }
    @Override public long transferred() { return transferred; }

    @Override
    public long transferTo(WritableByteChannel target, long position) throws IOException {
      if (stats == null) return transferTo0(target);
      long t0 = System.nanoTime();
      if (stats.firstCallNs < 0) stats.firstCallNs = t0;
      else stats.maxGapNs = Math.max(stats.maxGapNs, t0 - stats.lastCallEndNs);
      long n = 0;
      try {
        n = transferTo0(target);
        return n;
      } finally {
        long t1 = System.nanoTime();
        stats.calls++;
        if (n <= 0) stats.zeroCalls++;
        stats.inCallNs += t1 - t0;
        stats.lastCallEndNs = t1;
      }
    }

    private long transferTo0(WritableByteChannel target) throws IOException {
      long writtenThisCall = 0;
      while (segIdx < memBufs.length) {
        DiskChunk dc = disks[segIdx];
        if (dc != null) {
          long remaining = dc.length - diskWritten;
          if (remaining > 0) {
            long t0 = System.nanoTime();
            long n = dc.channel().transferTo(dc.offset + diskWritten, remaining, target);
            long callNs = System.nanoTime() - t0;
            RessGauges.addServeDiskSend(n, callNs);
            long callMs = callNs / 1_000_000L;
            if (callMs >= SLOW_DISK_READ_MS) {
              RessStall.report("serve-disk-read", callMs, -1L, -1L, -1,
                  "wrote=" + n + " remain=" + remaining);
            }
            if (n <= 0) {
              // transferTo also returns 0 at EOF, which Netty would retry forever.
              long pos = dc.offset + diskWritten;
              long size = dc.channel().size();
              if (pos >= size) {
                throw new EOFException(String.format(
                    "[RESS] disk block truncated file=%s offset=%d length=%d fileSize=%d",
                    dc.file, dc.offset, dc.length, size));
              }
              return writtenThisCall;  // socket full
            }
            writtenThisCall += n;
            transferred += n;
            diskWritten += n;
            if (diskWritten < dc.length) return writtenThisCall;  // socket full
          }
          // Close each finished DiskChunk fd so a region holds at most one disk fd.
          dc.close();
          segIdx += 1;
          diskWritten = 0;
          continue;
        }
        if (!memBufs[segIdx].hasRemaining()) {  // already written
          segIdx += 1;
          continue;
        }
        // One gathering write over the run of consecutive in-memory segments; 0 = socket full.
        int end = segIdx;
        while (end < memBufs.length && disks[end] == null
            && end - segIdx < MAX_GATHER_SEGMENTS) {
          end++;
        }
        long n = target instanceof GatheringByteChannel
            ? ((GatheringByteChannel) target).write(memBufs, segIdx, end - segIdx)
            : target.write(memBufs[segIdx]);
        if (n <= 0) return writtenThisCall;  // socket full
        writtenThisCall += n;
        transferred += n;
        while (segIdx < end && !memBufs[segIdx].hasRemaining()) {
          segIdx += 1;
        }
        if (segIdx < end) return writtenThisCall;  // socket full mid-run
      }
      return writtenThisCall;
    }

    @Override
    protected void deallocate() {
      // The chunks were retained at construction; Netty calls deallocate exactly once.
      releaseUnservedChunks(chunks);
      if (onDeallocate != null) {
        try { onDeallocate.run(); } catch (Throwable ignored) {}
      }
    }
  }
  /** Positional-read InputStream over a DiskChunk region, for createInputStream. */
  private static final class DiskChunkInputStream extends InputStream {
    private final DiskChunk chunk;
    private long pos;
    private long remaining;
    private final ByteBuffer one = ByteBuffer.allocate(1);

    DiskChunkInputStream(DiskChunk chunk) {
      this.chunk = chunk;
      this.pos = chunk.offset;
      this.remaining = chunk.length;
    }

    @Override
    public int read() throws IOException {
      one.clear();
      int n = read(one);
      if (n <= 0) return -1;
      one.flip();
      return one.get() & 0xff;
    }

    @Override
    public int read(byte[] dst, int off, int len) throws IOException {
      if (remaining <= 0) return -1;
      int n = (int) Math.min(len, remaining);
      ByteBuffer bb = ByteBuffer.wrap(dst, off, n);
      return read(bb);
    }

    private int read(ByteBuffer dst) throws IOException {
      if (remaining <= 0) return -1;
      int oldLimit = dst.limit();
      int n = (int) Math.min(dst.remaining(), remaining);
      dst.limit(dst.position() + n);
      try {
        int got = chunk.channel().read(dst, pos);
        if (got < 0) {
          throw new EOFException(String.format(
              "[RESS] disk block truncated file=%s offset=%d length=%d at=%d",
              chunk.file, chunk.offset, chunk.length, pos));
        }
        pos += got;
        remaining -= got;
        return got;
      } finally {
        dst.limit(oldLimit);
      }
    }
  }
}
