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

package com.nvidia.spark.rapids.ress.rpc;

import java.nio.ByteBuffer;

/**
 * Payload-free ack for an {@link OpenIpcPoolRequest}: the executor may now send the pool fd via
 * SCM_RIGHTS. Wire format: TYPE_ID(1)=33
 */
public class OpenIpcPoolAck {

    public static final byte TYPE_ID = (byte) 33;

    public OpenIpcPoolAck() {
    }

    public ByteBuffer encode() {
        ByteBuffer buf = ByteBuffer.allocate(1);
        buf.put(TYPE_ID);
        buf.flip();
        return buf;
    }

    public static OpenIpcPoolAck decode(ByteBuffer buf) {
        RpcCodec.expectType(buf, TYPE_ID, "OpenIpcPoolAck");
        return new OpenIpcPoolAck();
    }

    @Override
    public String toString() {
        return "OpenIpcPoolAck()";
    }
}
