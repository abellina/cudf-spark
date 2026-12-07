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
 * Reply to {@link IpcReleaseRequest}: no server thread will read that batch's exported device
 * pointer again, so the producer may close the source buffer. Holds for either value of
 * {@code cancelled}, which only records which way the race went.
 *
 * Wire format (big-endian): TYPE_ID (1 byte, 36), shuffleId (4), mapId (8), batchIndex (4),
 * cancelled (1 byte: 1 = ingest dropped before reading the pointer, 0 = ingest finished or
 * was never outstanding).
 */
public class IpcReleaseAck {

    public static final byte TYPE_ID = (byte) 36;

    public final int shuffleId;
    public final long mapId;
    public final int batchIndex;
    public final boolean cancelled;

    public IpcReleaseAck(int shuffleId, long mapId, int batchIndex, boolean cancelled) {
        this.shuffleId = shuffleId;
        this.mapId = mapId;
        this.batchIndex = batchIndex;
        this.cancelled = cancelled;
    }

    public ByteBuffer encode() {
        ByteBuffer buf = ByteBuffer.allocate(1 + 16 + 1);
        buf.put(TYPE_ID);
        buf.putInt(shuffleId);
        buf.putLong(mapId);
        buf.putInt(batchIndex);
        buf.put((byte) (cancelled ? 1 : 0));
        buf.flip();
        return buf;
    }

    public static IpcReleaseAck decode(ByteBuffer buf) {
        RpcCodec.expectType(buf, TYPE_ID, "IpcReleaseAck");
        return new IpcReleaseAck(buf.getInt(), buf.getLong(), buf.getInt(), buf.get() != 0);
    }

    @Override
    public String toString() {
        return String.format("IpcReleaseAck(shuffle=%d map=%d batch=%d cancelled=%s)",
            shuffleId, mapId, batchIndex, cancelled);
    }
}
