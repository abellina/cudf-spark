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
import java.nio.channels.WritableByteChannel
import java.nio.file.Files

import scala.collection.JavaConverters._

import com.codahale.metrics.{Counter, Meter}
import com.nvidia.spark.rapids.ress.memory.MultiTierManagedBuffer.{BodyChunk, DiskChunk,
  MultiSegmentRegion}
import com.nvidia.spark.rapids.ress.metrics.RessThroughputMetrics
import org.scalatest.funsuite.AnyFunSuite

/** Disk-tier serve time is counted: every transferTo of a DiskChunk body adds its bytes and
 *  nanos to serveDiskSendBytes / serveDiskSendNanos. */
class DiskServeCountersSuite extends AnyFunSuite {

  private def count(name: String): Long = RessThroughputMetrics.registry().getMetrics.get(name) match {
    case m: Meter => m.getCount
    case c: Counter => c.getCount
    case other => fail(s"$name not registered ($other)")
  }

  private class Sink extends WritableByteChannel {
    val out = new ByteArrayOutputStream()
    override def write(src: ByteBuffer): Int = {
      val n = src.remaining(); val b = new Array[Byte](n); src.get(b); out.write(b); n
    }
    override def isOpen: Boolean = true
    override def close(): Unit = ()
  }

  test("a disk-tier body sent through the region is counted in serveDiskSendBytes/Nanos") {
    val dir = Files.createTempDirectory("ress-disk-serve").toFile
    val f = new File(dir, "b.cdata")
    val data = Array.tabulate(300000)(i => (i * 13).toByte)
    val os = new FileOutputStream(f); os.write(data); os.close()
    val fc = new ServeFileChannels(4)
    val b0 = count("serveDiskSendBytes"); val n0 = count("serveDiskSendNanos")
    val chunk: BodyChunk = new DiskChunk(f, 1000L, 200000L, fc)
    val region = new MultiSegmentRegion(Seq(chunk).asJava, new Runnable { def run(): Unit = () })
    val sink = new Sink
    var sent = 0L
    while (sent < region.count()) sent += region.transferTo(sink, sent)
    assert(sink.out.toByteArray.sameElements(data.slice(1000, 201000)))
    assert(count("serveDiskSendBytes") - b0 === 200000L)
    assert(count("serveDiskSendNanos") > n0)
    region.release()
    f.delete(); dir.delete()
  }
}
