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

package com.nvidia.spark.rapids.ress

import com.nvidia.spark.rapids.ress.memory.HostMemoryByteBufAllocator
import io.netty.channel.AdaptiveRecvByteBufAllocator
import io.netty.channel.embedded.EmbeddedChannel
import org.scalatest.funsuite.AnyFunSuite

/** Proxy-fetch client channels read into host-pool buffers and may grow socket reads to 1 MiB. */
class RessProxyChannelSuite extends AnyFunSuite {

  test("proxy-fetch channel uses the host allocator and an adaptive receive allocator up to 1 MiB") {
    val ch = new EmbeddedChannel()
    try {
      RessBlockHandler.configureProxyClientChannel(ch)
      assert(ch.config().getAllocator eq HostMemoryByteBufAllocator.INSTANCE)
      val rba = ch.config().getRecvByteBufAllocator[AdaptiveRecvByteBufAllocator]
      assert(rba.isInstanceOf[AdaptiveRecvByteBufAllocator])
      val h = rba.newHandle()
      assert(h.guess() === 65536)                       // starts at Netty's 64 KiB
      // Reads that fill the buffer grow the next guess, up to 1 MiB.
      var i = 0
      while (i < 64) {
        h.reset(ch.config())
        h.attemptedBytesRead(h.guess())
        h.lastBytesRead(h.guess())
        h.readComplete()
        i += 1
      }
      assert(h.guess() === RessBlockHandler.PROXY_RECV_MAX_BYTES)
      assert(RessBlockHandler.PROXY_RECV_MAX_BYTES === (1 << 20))
    } finally {
      ch.finishAndReleaseAll()
    }
  }
}
