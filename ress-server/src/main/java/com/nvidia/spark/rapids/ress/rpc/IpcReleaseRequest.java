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
 * Asks RESS to stop using the device pointer exported for one batch and confirm it. The server
 * cancels the ingest if not started, or waits for it, then replies {@link IpcReleaseAck}; after
 * the ack no server thread touches the pointer, so the producer may close the
 * {@link ai.rapids.cudf.DeviceMemoryBuffer}. Used when the {@link IpcCopyAck} misses the
 * durable-commit deadline.
 *
 * Wire format (big-endian):
 *   1 byte  : TYPE_ID (26)
 *   2 bytes : appId  length, N bytes appId
 *   2 bytes : execId length, N bytes execId
 *   4 bytes : shuffleId
 *   8 bytes : mapId
 *   4 bytes : batchIndex
 *   8 bytes : attemptId
 */
public class IpcReleaseRequest {

    public static final byte TYPE_ID = (byte) 26;

    public final String appId;
    public final String execId;
    public final int shuffleId;
    public final long mapId;
    public final int batchIndex;
    public final long attemptId;

    public IpcReleaseRequest(String appId, String execId, int shuffleId, long mapId,
            int batchIndex, long attemptId) {
        this.appId = appId;
        this.execId = execId;
        this.shuffleId = shuffleId;
        this.mapId = mapId;
        this.batchIndex = batchIndex;
        this.attemptId = attemptId;
    }

    public ByteBuffer encode() {
        byte[] a = RpcCodec.utf8(appId);
        byte[] e = RpcCodec.utf8(execId);
        ByteBuffer buf = ByteBuffer.allocate(1 + RpcCodec.sizeOf(a) + RpcCodec.sizeOf(e) + 24);
        buf.put(TYPE_ID);
        RpcCodec.putBytes(buf, a);
        RpcCodec.putBytes(buf, e);
        buf.putInt(shuffleId);
        buf.putLong(mapId);
        buf.putInt(batchIndex);
        buf.putLong(attemptId);
        buf.flip();
        return buf;
    }

    public static IpcReleaseRequest decode(ByteBuffer buf) {
        RpcCodec.expectType(buf, TYPE_ID, "IpcReleaseRequest");
        return new IpcReleaseRequest(RpcCodec.getString(buf), RpcCodec.getString(buf),
            buf.getInt(), buf.getLong(), buf.getInt(), buf.getLong());
    }

    @Override
    public String toString() {
        return String.format(
            "IpcReleaseRequest(app=%s exec=%s shuffle=%d map=%d batch=%d attempt=%d)",
            appId, execId, shuffleId, mapId, batchIndex, attemptId);
    }
}
