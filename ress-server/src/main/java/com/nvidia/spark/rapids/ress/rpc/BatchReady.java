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
 * RESS → reducer: a handoff batch is ready for AcceptInto.
 *
 * <p>The pinned host buffer that RESS has prepared has the layout expected by
 * {@code KudoGpuSerializer.assembleFromDeviceRaw}:
 * <pre>
 *   bytes [0, dataLen)                  = kudo partitions concatenated,
 *                                         padded so the offset array is aligned
 *   bytes [dataLen, dataLen+offsetsLen) = (blockCount+1) longs, native-endian
 * </pre>
 * The reducer should allocate a single device buffer of
 * {@code actualBytes == dataLen + offsetsLen} bytes, send the exported
 * pointer via {@link AcceptIntoRequest}, and after {@link BatchDelivered} OK
 * slice that device buffer into {@code [0, dataLen)} and
 * {@code [dataLen, dataLen+offsetsLen)} as the two arguments to
 * {@code KudoGpuSerializer.assembleFromDeviceRaw}.
 */
public final class BatchReady {
    public static final byte TYPE_ID = (byte) 38;

    public final long streamId;
    public final long batchId;
    /** Total bytes in the pinned buffer = dataLen + offsetsLen. The reducer
     *  must allocate a device buffer at least this large. */
    public final long actualBytes;
    /** Offset of the offsets section. This includes any alignment padding after
     *  the kudo partition data. */
    public final long dataLen;
    /** Number of kudo partitions concatenated in the data section.
     *  offsetsLen is 8 * (blockCount + 1). */
    public final int blockCount;
    /** True on the last BatchReady for the originating FetchAndDecodeRequest. */
    public final boolean isLast;

    public BatchReady(long streamId, long batchId, long actualBytes, long dataLen,
               int blockCount, boolean isLast) {
        this.streamId = streamId;
        this.batchId = batchId;
        this.actualBytes = actualBytes;
        this.dataLen = dataLen;
        this.blockCount = blockCount;
        this.isLast = isLast;
    }

    /** Convenience: bytes of the offsets section. */
    public long offsetsLen() {
        return 8L * ((long) blockCount + 1L);
    }

    public ByteBuffer encode() {
        ByteBuffer buf = ByteBuffer.allocate(1 + 8 + 8 + 8 + 8 + 4 + 1);
        buf.put(TYPE_ID);
        buf.putLong(streamId);
        buf.putLong(batchId);
        buf.putLong(actualBytes);
        buf.putLong(dataLen);
        buf.putInt(blockCount);
        buf.put((byte) (isLast ? 1 : 0));
        buf.flip();
        return buf;
    }

    public static BatchReady decode(ByteBuffer buf) {
        buf.get(); // type
        long streamId = buf.getLong();
        long batchId = buf.getLong();
        long actualBytes = buf.getLong();
        long dataLen = buf.getLong();
        int blockCount = buf.getInt();
        boolean isLast = buf.get() != 0;
        return new BatchReady(streamId, batchId, actualBytes, dataLen, blockCount, isLast);
    }
}
