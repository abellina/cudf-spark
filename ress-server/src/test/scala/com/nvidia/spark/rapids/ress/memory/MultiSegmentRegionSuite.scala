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

import java.io.ByteArrayOutputStream
import java.nio.ByteBuffer
import java.nio.channels.{GatheringByteChannel, WritableByteChannel}

import scala.collection.JavaConverters._

import com.nvidia.spark.rapids.ress.memory.MultiTierManagedBuffer.{BodyChunk, MemChunk,
  MultiSegmentRegion}
import io.netty.buffer.Unpooled
import org.scalatest.BeforeAndAfterAll
import org.scalatest.funsuite.AnyFunSuite

/**
 * Feature 004 US1 (T029/T035) — characterisation tests for `MultiSegmentRegion.transferTo`.
 *
 * This method is a RESUMABLE partial-write state machine. `chunkIdx`, `curBodyWritten` and
 * `transferred` are mutated across helper boundaries (transferGatherMem updates them itself) and
 * there are two socket-full early returns. Netty calls `transferTo` repeatedly, and whatever the
 * socket did not accept must be picked up exactly where it stopped.
 *
 * A bug here does not fail fast. It emits a byte stream that is subtly wrong -- a duplicated or
 * dropped block, a body resumed at the wrong offset -- and only under socket backpressure on
 * large transfers. It is invisible to every other test in this module and shows up as a corrupt
 * shuffle read at cluster scale.
 *
 * These tests exist so that method can be refactored. They assert the ONE property that matters:
 * for ANY pattern of partial acceptance by the sink, the concatenated output is byte-for-byte the
 * same stream as a single unobstructed write. They deliberately do not assert how many calls it
 * takes or how the internal counters move -- that would pin the implementation rather than the
 * behaviour, and the point is to leave the implementation free to change.
 *
 * No GPU and no service: these cannot be canceled and cannot disturb global state.
 */
class MultiSegmentRegionSuite extends AnyFunSuite with BeforeAndAfterAll {

  /** A sink that accepts at most `limit` bytes per write call, simulating a full socket. */
  private class ThrottledChannel(limit: Int) extends WritableByteChannel {
    val sink = new ByteArrayOutputStream()
    var open = true
    var writeCalls = 0
    override def write(src: ByteBuffer): Int = {
      writeCalls += 1
      val n = math.min(limit, src.remaining())
      val buf = new Array[Byte](n)
      src.get(buf)
      sink.write(buf)
      n
    }
    override def isOpen: Boolean = open
    override def close(): Unit = open = false
  }

  /** Same, but also implements GatheringByteChannel, which selects the transferGatherMem branch. */
  private class ThrottledGatheringChannel(limit: Int) extends ThrottledChannel(limit)
      with GatheringByteChannel {
    override def write(srcs: Array[ByteBuffer], offset: Int, length: Int): Long = {
      var budget = limit
      var total = 0L
      var i = offset
      while (i < offset + length && budget > 0) {
        val src = srcs(i)
        val n = math.min(budget, src.remaining())
        if (n > 0) {
          val buf = new Array[Byte](n)
          src.get(buf)
          sink.write(buf)
          total += n
          budget -= n
        }
        i += 1
      }
      writeCalls += 1
      total
    }
    override def write(srcs: Array[ByteBuffer]): Long = write(srcs, 0, srcs.length)
  }

  private def body(tag: Byte, len: Int): Array[Byte] =
    Array.tabulate(len)(i => (tag * 7 + i * 3).toByte)

  /** chunks + the exact byte stream a correct transferTo must produce. */
  private def buildRegion(specs: Seq[Int]): (MultiSegmentRegion, Array[Byte]) = {
    val expected = new ByteArrayOutputStream()
    val chunks = specs.zipWithIndex.map { case (bLen, idx) =>
      val b = body((idx + 1).toByte, bLen)
      expected.write(b)
      new MemChunk(Unpooled.wrappedBuffer(b)).asInstanceOf[BodyChunk]
    }
    val region = new MultiSegmentRegion(chunks.asJava, new Runnable { def run(): Unit = () })
    (region, expected.toByteArray)
  }

  /** Drive transferTo to completion, however many calls that takes. */
  private def drain(region: MultiSegmentRegion, ch: ThrottledChannel): Long = {
    var total = 0L
    var guard = 0
    while (total < region.count() && guard < 100000) {
      val n = region.transferTo(ch, total)
      total += n
      guard += 1
      if (n == 0) guard += 1000   // no progress: bail rather than spin
    }
    total
  }

  private val shapes = Seq(
    "single chunk"        -> Seq(64),
    "several equal"       -> Seq(100, 100, 100),
    "ragged sizes"        -> Seq(1, 999, 33, 256),
    "empty bodies"        -> Seq(0, 50, 0),
    "large body"          -> Seq(65536, 7))

  for ((name, spec) <- shapes) {
    test(s"T029: '$name' transfers identically whatever the socket accepts") {
      val (_, expected) = buildRegion(spec)
      // Unobstructed reference write.
      val (refRegion, _) = buildRegion(spec)
      val refCh = new ThrottledChannel(Int.MaxValue)
      drain(refRegion, refCh)
      assert(refCh.sink.toByteArray.sameElements(expected),
        "the unobstructed write itself must equal the expected stream")

      // Every backpressure granularity must produce the SAME bytes.
      for (limit <- Seq(1, 2, 7, 16, 17, 18, 64, 1024)) {
        val (region, exp) = buildRegion(spec)
        val ch = new ThrottledChannel(limit)
        val moved = drain(region, ch)
        assert(moved == region.count(),
          s"limit=$limit: transferred $moved of ${region.count()}")
        assert(ch.sink.toByteArray.sameElements(exp),
          s"limit=$limit: byte stream differs from the unobstructed write -- a resumed " +
            s"body picked up at the wrong offset")
        assert(region.transferred() == region.count(),
          s"limit=$limit: transferred() must equal count() once complete")
      }
    }
  }

  test("T029: a limit of 1 byte per write still produces the exact stream") {
    // The most adversarial resume pattern: every single body byte is a separate partial
    // write, so every early-return path is exercised.
    val spec = Seq(40, 3, 120)
    val (region, expected) = buildRegion(spec)
    val ch = new ThrottledChannel(1)
    val moved = drain(region, ch)
    assert(moved == region.count())
    assert(ch.sink.toByteArray.sameElements(expected))
    assert(ch.writeCalls >= expected.length,
      s"expected at least one write call per byte, got ${ch.writeCalls}")
  }

  test("T029: the GatheringByteChannel path produces the same stream as the plain path") {
    // transferTo branches on `target instanceof GatheringByteChannel` into transferGatherMem,
    // which advances chunkIdx/curBodyWritten itself. It must be indistinguishable from the
    // plain path on output.
    val spec = Seq(128, 64, 300)
    for (limit <- Seq(1, 13, 64, 4096, Int.MaxValue)) {
      val (region, expected) = buildRegion(spec)
      val ch = new ThrottledGatheringChannel(limit)
      val moved = drain(region, ch)
      assert(moved == region.count(), s"gather limit=$limit: moved $moved of ${region.count()}")
      assert(ch.sink.toByteArray.sameElements(expected),
        s"gather limit=$limit: byte stream differs from the plain-channel result")
    }
  }

  test("T029: count() is the sum of every body") {
    val spec = Seq(10, 20, 30)
    val (region, expected) = buildRegion(spec)
    assert(region.count() == expected.length.toLong)
    assert(region.transferred() == 0L, "nothing transferred before the first call")
  }
}
