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
 * Reply to an {@link OpenIpcPoolRequest}: the executor sends its exported pool fd to
 * {@link #socketPath} with {@link #nonce} as the payload, and RESS imports it only for the
 * registration that issued the nonce. A local in-process client gets an empty nonce and path.
 * Wire format: TYPE_ID(1)=33 | nonce(2+N) | socketPath(2+N)
 */
public class OpenIpcPoolAck {

    public static final byte TYPE_ID = (byte) 33;

    /** One-time value RESS matches the received fd against. */
    public final byte[] nonce;
    /** Path of RESS's fd socket. */
    public final String socketPath;

    public OpenIpcPoolAck(byte[] nonce, String socketPath) {
        this.nonce = nonce;
        this.socketPath = socketPath;
    }

    public ByteBuffer encode() {
        byte[] pathBytes = RpcCodec.utf8(socketPath);
        ByteBuffer buf = ByteBuffer.allocate(
            1 + RpcCodec.sizeOf(nonce) + RpcCodec.sizeOf(pathBytes));
        buf.put(TYPE_ID);
        RpcCodec.putBytes(buf, nonce);
        RpcCodec.putBytes(buf, pathBytes);
        buf.flip();
        return buf;
    }

    public static OpenIpcPoolAck decode(ByteBuffer buf) {
        RpcCodec.expectType(buf, TYPE_ID, "OpenIpcPoolAck");
        byte[] nonce = RpcCodec.getBytes(buf);
        String socketPath = RpcCodec.getString(buf);
        return new OpenIpcPoolAck(nonce, socketPath);
    }

    @Override
    public String toString() {
        return "OpenIpcPoolAck(nonceBytes=" + nonce.length + ", socketPath=" + socketPath + ")";
    }
}
