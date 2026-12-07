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

import com.codahale.metrics.Counter
import com.nvidia.spark.rapids.ress.metrics.RessThroughputMetrics
import org.scalatest.funsuite.AnyFunSuite

/** Receive buffers (HostMemoryByteBufAllocator -> HostMemoryByteBuf.allocate) are recycled
 *  through per-size-class free lists so each socket read does not pay a tracked host
 *  allocation and free. */
class HostMemoryByteBufPoolSuite extends AnyFunSuite {

  test("a released receive buffer is reused by the next allocation of its size class") {
    HostMemoryByteBuf.clearReceivePool()
    val a = HostMemoryByteBuf.allocate(5000)
    assert(a.capacity() == 8192)
    val addr = a.address()
    assert(a.release())
    val b = HostMemoryByteBuf.allocate(6000)
    try assert(b.address() == addr) finally b.release()
    HostMemoryByteBuf.clearReceivePool()
  }

  test("a buffer whose memory is still referenced elsewhere is not recycled") {
    HostMemoryByteBuf.clearReceivePool()
    val a = HostMemoryByteBuf.allocate(5000)
    val addr = a.address()
    val other = HostMemoryByteBuf.wrap(a.hostBuffer(), 0, 16)   // takes its own reference
    assert(a.release())
    val b = HostMemoryByteBuf.allocate(5000)
    try assert(b.address() != addr) finally { b.release(); other.release() }
    HostMemoryByteBuf.clearReceivePool()
  }

  private def counter(name: String): Long =
    RessThroughputMetrics.registry().getMetrics.get(name).asInstanceOf[Counter].getCount

  test("free-list hits, misses, allocation time and pool-full frees are counted") {
    HostMemoryByteBuf.clearReceivePool()
    val h0 = counter("readBufPoolHits"); val m0 = counter("readBufPoolMisses")
    val n0 = counter("readBufAllocNanos")
    val a = HostMemoryByteBuf.allocate(5000)          // empty pool: miss
    assert(counter("readBufPoolMisses") - m0 === 1L)
    assert(counter("readBufAllocNanos") > n0)
    assert(a.release())
    val b = HostMemoryByteBuf.allocate(5000)          // recycled: hit
    assert(counter("readBufPoolHits") - h0 === 1L)
    assert(counter("readBufPoolMisses") - m0 === 1L)
    assert(b.release())
    val big = HostMemoryByteBuf.allocate(2000000)     // above the largest class: miss
    assert(counter("readBufPoolMisses") - m0 === 2L)
    assert(big.release())
    HostMemoryByteBuf.clearReceivePool()
  }

  test("each size class keeps 256 MiB of buffers") {
    assert(HostMemoryByteBuf.maxPooled(0) === 65536)   // 4 KiB
    assert(HostMemoryByteBuf.maxPooled(4) === 4096)    // 64 KiB
    assert(HostMemoryByteBuf.maxPooled(8) === 256)     // 1 MiB
  }

  test("a buffer released into a full size class is freed and counted") {
    HostMemoryByteBuf.clearReceivePool()
    val f0 = counter("readBufPoolFull")
    val n = HostMemoryByteBuf.maxPooled(4)
    val bufs = (0 to n).map(_ => HostMemoryByteBuf.allocate(65536))
    bufs.foreach(b => assert(b.release()))            // n pooled, the (n+1)th freed
    assert(counter("readBufPoolFull") - f0 === 1L)
    assert(HostMemoryByteBuf.receivePoolSize() == n)
    HostMemoryByteBuf.clearReceivePool()
  }

  test("a burst release larger than the old 512-buffer cap is kept for reuse") {
    HostMemoryByteBuf.clearReceivePool()
    val bufs = (0 until 2048).map(_ => HostMemoryByteBuf.allocate(65536))
    bufs.foreach(b => assert(b.release()))
    val m0 = counter("readBufPoolMisses")
    val again = (0 until 2048).map(_ => HostMemoryByteBuf.allocate(65536))
    assert(counter("readBufPoolMisses") === m0)        // all 2048 served from the free list
    again.foreach(_.release())
    HostMemoryByteBuf.clearReceivePool()
  }

  test("a 1 MiB read buffer is pooled") {
    HostMemoryByteBuf.clearReceivePool()
    val a = HostMemoryByteBuf.allocate(1 << 20)
    val addr = a.address()
    assert(a.release())
    val b = HostMemoryByteBuf.allocate((1 << 20) - 100)
    try assert(b.address() == addr) finally b.release()
    HostMemoryByteBuf.clearReceivePool()
  }

  test("requests above the largest size class are not pooled") {
    HostMemoryByteBuf.clearReceivePool()
    val a = HostMemoryByteBuf.allocate(2000000)
    assert(a.capacity() == 2000000)
    assert(a.release())
    assert(HostMemoryByteBuf.receivePoolSize() == 0)
  }
}
