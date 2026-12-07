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

import io.netty.buffer.AbstractByteBufAllocator;
import io.netty.buffer.ByteBuf;

/**
 * A Netty {@link io.netty.buffer.ByteBufAllocator} that hands out {@link HostMemoryByteBuf}s
 * backed by RMM {@code HostMemoryBuffer}s instead of Netty pooled/unpooled DIRECT memory.
 *
 * <p>Installed on the RESS proxy-fetch client channels (via the channel {@code ByteBufAllocator})
 * so Netty's socket read and frame decode land peer shuffle bytes STRAIGHT into host memory --
 * never Netty's global direct arena (whose exhaustion was the {@code OutOfDirectMemoryError} that
 * failed job 202). Both {@code newHeapBuffer} and {@code newDirectBuffer} return the same
 * host-backed buffer; {@code ioBuffer()}/{@code directBuffer()} route through {@code newDirectBuffer}.
 *
 * <p>The buffers are fixed-capacity, which is exactly what Netty's per-read recv buffer needs (a
 * single read never grows its buffer); the frame decoder slices/retains them without writing.
 */
public final class HostMemoryByteBufAllocator extends AbstractByteBufAllocator {

    public static final HostMemoryByteBufAllocator INSTANCE = new HostMemoryByteBufAllocator();

    // preferDirect=true so ioBuffer()/buffer() route to newDirectBuffer (our host-backed buf,
    // which presents as direct via HostMemoryBuffer.asByteBuffer()).
    private HostMemoryByteBufAllocator() {
        super(true);
    }

    @Override
    protected ByteBuf newHeapBuffer(int initialCapacity, int maxCapacity) {
        return HostMemoryByteBuf.allocate(initialCapacity);
    }

    @Override
    protected ByteBuf newDirectBuffer(int initialCapacity, int maxCapacity) {
        return HostMemoryByteBuf.allocate(initialCapacity);
    }

    @Override
    public boolean isDirectBufferPooled() {
        return false;
    }
}
