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
 * Seals one map: its output is batches 0..numBatches-1, and numBatches may be 0. Sent once after
 * the producer's last batch, unless a data batch already carried isFinalBatch. RESS replies
 * {@link IpcCopyAck}.
 *
 * Wire format (big-endian):
 *   1 byte  : TYPE_ID (27)
 *   2 bytes : appId  length, N bytes appId
 *   2 bytes : execId length, N bytes execId
 *   4 bytes : shuffleId
 *   8 bytes : mapId
 *   8 bytes : attemptId
 *   4 bytes : numBatches
 *   4 bytes : numPartitions
 */
public class SealMapRequest {

    public static final byte TYPE_ID = (byte) 27;

    public final String appId;
    public final String execId;
    public final int shuffleId;
    public final long mapId;
    public final long attemptId;
    public final int numBatches;
    public final int numPartitions;

    public SealMapRequest(String appId, String execId, int shuffleId, long mapId,
            long attemptId, int numBatches, int numPartitions) {
        this.appId = appId;
        this.execId = execId;
        this.shuffleId = shuffleId;
        this.mapId = mapId;
        this.attemptId = attemptId;
        this.numBatches = numBatches;
        this.numPartitions = numPartitions;
    }

    public ByteBuffer encode() {
        byte[] a = RpcCodec.utf8(appId);
        byte[] e = RpcCodec.utf8(execId);
        ByteBuffer buf = ByteBuffer.allocate(1 + RpcCodec.sizeOf(a) + RpcCodec.sizeOf(e) + 28);
        buf.put(TYPE_ID);
        RpcCodec.putBytes(buf, a);
        RpcCodec.putBytes(buf, e);
        buf.putInt(shuffleId);
        buf.putLong(mapId);
        buf.putLong(attemptId);
        buf.putInt(numBatches);
        buf.putInt(numPartitions);
        buf.flip();
        return buf;
    }

    public static SealMapRequest decode(ByteBuffer buf) {
        RpcCodec.expectType(buf, TYPE_ID, "SealMapRequest");
        return new SealMapRequest(RpcCodec.getString(buf), RpcCodec.getString(buf),
            buf.getInt(), buf.getLong(), buf.getLong(), buf.getInt(), buf.getInt());
    }

    @Override
    public String toString() {
        return String.format(
            "SealMapRequest(app=%s exec=%s shuffle=%d map=%d attempt=%d batches=%d partitions=%d)",
            appId, execId, shuffleId, mapId, attemptId, numBatches, numPartitions);
    }
}
