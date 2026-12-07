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

package com.nvidia.spark.rapids.ress.memory

import java.io.{ByteArrayOutputStream, File, FileOutputStream}
import java.nio.ByteBuffer
import java.nio.channels.{GatheringByteChannel, WritableByteChannel}

import scala.collection.JavaConverters._

import com.nvidia.spark.rapids.ress.memory.MultiTierManagedBuffer.{BodyChunk, DiskChunk,
  MemChunk, MultiSegmentRegion}
import io.netty.buffer.Unpooled
import org.scalatest.funsuite.AnyFunSuite

/**
 * Chunks carrying a per-block header (the handoff reader's 17-byte block header): every read
 * path of MultiTierManagedBuffer emits header then body for each chunk, in order, for mem and
 * disk chunks, under any socket backpressure.
 */
class MultiTierHeaderChunkSuite extends AnyFunSuite {

  private class ThrottledChannel(limit: Int) extends WritableByteChannel {
    val sink = new ByteArrayOutputStream()
    override def write(src: ByteBuffer): Int = {
      val n = math.min(limit, src.remaining())
      val buf = new Array[Byte](n)
      src.get(buf)
      sink.write(buf)
      n
    }
    override def isOpen: Boolean = true
    override def close(): Unit = ()
  }

  private class ThrottledGatheringChannel(limit: Int) extends ThrottledChannel(limit)
      with GatheringByteChannel {
    override def write(srcs: Array[ByteBuffer], offset: Int, length: Int): Long = {
      var budget = limit
      var total = 0L
      var i = offset
      while (i < offset + length && budget > 0) {
        val n = math.min(budget, srcs(i).remaining())
        if (n > 0) {
          val buf = new Array[Byte](n)
          srcs(i).get(buf)
          sink.write(buf)
          total += n
          budget -= n
        }
        i += 1
      }
      total
    }
    override def write(srcs: Array[ByteBuffer]): Long = write(srcs, 0, srcs.length)
  }

  private def bytes(tag: Int, len: Int): Array[Byte] =
    Array.tabulate(len)(i => (tag * 7 + i * 3).toByte)

  /** Spec entry: (header length, body length, on disk). */
  private case class Spec(hdr: Int, body: Int, disk: Boolean)

  private val fileChannels = new ServeFileChannels(16)

  /** Chunks, the expected wire stream, and the per-chunk (header, payload). */
  private def build(specs: Seq[Spec]): (java.util.List[BodyChunk], Array[Byte],
      Seq[(Array[Byte], Array[Byte])]) = {
    val file = File.createTempFile("mtmb-hdr", ".cdata")
    file.deleteOnExit()
    val out = new FileOutputStream(file)
    var fileOff = 0L
    val expected = new ByteArrayOutputStream()
    val parts = specs.zipWithIndex.map { case (s, i) =>
      val h = bytes(100 + i, s.hdr)
      val b = bytes(i + 1, s.body)
      expected.write(h)
      expected.write(b)
      val chunk: BodyChunk = if (s.disk) {
        out.write(b)
        val c = new DiskChunk(h, file, fileOff, s.body.toLong, fileChannels)
        fileOff += s.body
        c
      } else {
        new MemChunk(h, Unpooled.directBuffer(math.max(s.body, 1)).writeBytes(b), s.body)
      }
      (chunk, (h, b))
    }
    out.close()
    (new java.util.ArrayList[BodyChunk](parts.map(_._1).asJava), expected.toByteArray,
      parts.map(_._2))
  }

  private def drain(region: MultiSegmentRegion, ch: WritableByteChannel): Long = {
    var total = 0L
    var guard = 0
    while (total < region.count() && guard < 100000) {
      val n = region.transferTo(ch, total)
      total += n
      guard += 1
      if (n == 0) guard += 1000
    }
    total
  }

  private val shapes = Seq(
    "mem only"           -> Seq(Spec(17, 40, false), Spec(17, 0, false), Spec(17, 300, false)),
    "disk only"          -> Seq(Spec(17, 64, true), Spec(17, 5, true)),
    "mixed"              -> Seq(Spec(17, 33, false), Spec(17, 70, true), Spec(17, 9, false),
                                Spec(17, 128, true)),
    "mixed headerless"   -> Seq(Spec(0, 33, false), Spec(0, 70, true), Spec(0, 9, false)))

  for ((name, spec) <- shapes) {
    test(s"'$name': region emits header+body per chunk under any backpressure") {
      for (gather <- Seq(false, true); limit <- Seq(1, 7, 17, 18, 64, Int.MaxValue)) {
        val (chunks, expected, _) = build(spec)
        val region = new MultiSegmentRegion(chunks, new Runnable { def run(): Unit = () })
        assert(region.count() == expected.length.toLong)
        val ch = if (gather) new ThrottledGatheringChannel(limit) else new ThrottledChannel(limit)
        assert(drain(region, ch) == expected.length.toLong, s"gather=$gather limit=$limit")
        assert(ch.sink.toByteArray.sameElements(expected), s"gather=$gather limit=$limit")
        region.release()
      }
    }

    test(s"'$name': size, nioByteBuffer and createInputStream carry the headers") {
      val (chunks, expected, _) = build(spec)
      val buf = MultiTierManagedBuffer.ofBodyChunks(chunks, null, false)
      assert(buf.size() == expected.length.toLong)
      val nio = buf.nioByteBuffer()
      val a = new Array[Byte](nio.remaining())
      nio.get(a)
      assert(a.sameElements(expected))
      val in = buf.createInputStream()
      val b = new ByteArrayOutputStream()
      var r = in.read()
      while (r >= 0) { b.write(r); r = in.read() }
      assert(b.toByteArray.sameElements(expected))
      buf.release()
    }

    test(s"'$name': handoff accessors expose each chunk's header and payload") {
      val (chunks, _, parts) = build(spec)
      val buf = MultiTierManagedBuffer.ofBodyChunks(chunks, null, false)
      assert(buf.handoffChunkCount() == parts.size)
      for (((h, b), i) <- parts.zipWithIndex) {
        assert(buf.handoffChunkHeader(i).sameElements(h))
        assert(buf.handoffChunkPayloadLen(i) == b.length)
        val mem = buf.handoffChunkMemBody(i)
        val view = if (spec(i).disk) {
          assert(mem == null)
          buf.handoffChunkMmap(i)
        } else {
          mem.nioBuffer(mem.readerIndex(), b.length)
        }
        val got = new Array[Byte](view.remaining())
        view.get(got)
        assert(got.sameElements(b), s"chunk $i payload")
      }
      buf.release()
    }
  }

  test("a mem chunk shorter than its requested length is rejected") {
    intercept[IllegalArgumentException] {
      new MemChunk(new Array[Byte](17), Unpooled.wrappedBuffer(new Array[Byte](4)), 8)
    }
  }
}
