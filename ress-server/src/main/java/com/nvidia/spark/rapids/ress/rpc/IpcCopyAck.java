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
 * Ack sent after RESS commits an {@link IpcCopyRequest} (device pointer imported, copied to host,
 * freed). Wire format (big-endian): TYPE_ID(1)=34 | shuffleId(4) | mapId(8)
 */
public class IpcCopyAck {

    public static final byte TYPE_ID = (byte) 34;

    public final int shuffleId;
    public final long mapId;

    public IpcCopyAck(int shuffleId, long mapId) {
        this.shuffleId = shuffleId;
        this.mapId = mapId;
    }

    public ByteBuffer encode() {
        ByteBuffer buf = ByteBuffer.allocate(1 + 4 + 8);
        buf.put(TYPE_ID);
        buf.putInt(shuffleId);
        buf.putLong(mapId);
        buf.flip();
        return buf;
    }

    public static IpcCopyAck decode(ByteBuffer buf) {
        RpcCodec.expectType(buf, TYPE_ID, "IpcCopyAck");
        return new IpcCopyAck(buf.getInt(), buf.getLong());
    }

    @Override
    public String toString() {
        return String.format("IpcCopyAck(shuffle=%d map=%d)", shuffleId, mapId);
    }
}
