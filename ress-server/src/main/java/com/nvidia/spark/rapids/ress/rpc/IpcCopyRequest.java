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
 * Executor to RESS RPC, one per GPU batch: the {@code cudaMemPoolPtrExportData} of the exported
 * device buffer plus per-partition byte offsets. RESS imports the pointer, copies it to host,
 * frees the import and acks; the executor may then release its device buffer.
 *
 * Wire format (big-endian): TYPE_ID(1) | appId(2+N) | execId(2+N) | shuffleId(4) | mapId(8) |
 * attemptId(8) | batchIndex(4) | isFinalBatch(1) | totalBytes(8) | exportData(2+N, N =
 * sizeof(cudaMemPoolPtrExportData)) | numPartitions+1 (4) | partitionByteOffsets(8 each) |
 * hasRows count (4, 0 = no mask) | hasRows bitmap ((count+7)/8, bit p = partition p has rows)
 */
public class IpcCopyRequest {

    public static final byte TYPE_ID = (byte) 24;

    public final String  appId;
    public final String  execId;
    public final int     shuffleId;
    public final long    mapId;
    public final long    attemptId;
    public final int     batchIndex;
    public final boolean isFinalBatch;
    public final long    totalBytes;
    public final byte[]  exportData;
    public final long[]  partitionByteOffsets;
    /** Per-partition "has rows" mask, or null. An empty partition still has a non-zero byte
     *  range (the GPU split writes a header for every partition); this marks it empty. */
    public final boolean[] hasRows;

    public IpcCopyRequest(
            String appId, String execId,
            int shuffleId, long mapId, long attemptId, int batchIndex,
            boolean isFinalBatch, long totalBytes,
            byte[] exportData, long[] partitionByteOffsets, boolean[] hasRows) {
        this.appId = appId;
        this.execId = execId;
        this.shuffleId = shuffleId;
        this.mapId = mapId;
        this.attemptId = attemptId;
        this.batchIndex = batchIndex;
        this.isFinalBatch = isFinalBatch;
        this.totalBytes = totalBytes;
        this.exportData = exportData;
        this.partitionByteOffsets = partitionByteOffsets;
        this.hasRows = hasRows;
    }

    public ByteBuffer encode() {
        byte[] appBytes  = RpcCodec.utf8(appId);
        byte[] execBytes = RpcCodec.utf8(execId);
        int numOffsets = partitionByteOffsets.length;
        int numMask = hasRows == null ? 0 : hasRows.length;
        int size = 1 + RpcCodec.sizeOf(appBytes) + RpcCodec.sizeOf(execBytes)
            + 4 + 8 + 8 + 4 + 1 + 8
            + RpcCodec.sizeOf(exportData)
            + 4 + numOffsets * 8
            + 4 + (numMask + 7) / 8;
        ByteBuffer buf = ByteBuffer.allocate(size);
        buf.put(TYPE_ID);
        RpcCodec.putBytes(buf, appBytes);
        RpcCodec.putBytes(buf, execBytes);
        buf.putInt(shuffleId);
        buf.putLong(mapId);
        buf.putLong(attemptId);
        buf.putInt(batchIndex);
        buf.put((byte) (isFinalBatch ? 1 : 0));
        buf.putLong(totalBytes);
        RpcCodec.putBytes(buf, exportData);
        buf.putInt(numOffsets);
        for (long o : partitionByteOffsets) buf.putLong(o);
        buf.putInt(numMask);
        for (int i = 0; i < numMask; i += 8) {
            int bits = 0;
            for (int j = 0; j < 8 && i + j < numMask; j++) {
                if (hasRows[i + j]) bits |= 1 << j;
            }
            buf.put((byte) bits);
        }
        buf.flip();
        return buf;
    }

    public static IpcCopyRequest decode(ByteBuffer buf) {
        RpcCodec.expectType(buf, TYPE_ID, "IpcCopyRequest");
        String appId      = RpcCodec.getString(buf);
        String execId     = RpcCodec.getString(buf);
        int  shuffleId    = buf.getInt();
        long mapId        = buf.getLong();
        long attemptId    = buf.getLong();
        int  batchIndex   = buf.getInt();
        boolean isFinal   = buf.get() != 0;
        long totalBytes   = buf.getLong();
        byte[] exportData = RpcCodec.getBytes(buf);
        int numOffsets    = buf.getInt();
        long[] offsets    = new long[numOffsets];
        for (int i = 0; i < numOffsets; i++) offsets[i] = buf.getLong();
        int numMask       = buf.getInt();
        boolean[] hasRows = numMask == 0 ? null : new boolean[numMask];
        for (int i = 0; i < numMask; i += 8) {
            int bits = buf.get() & 0xff;
            for (int j = 0; j < 8 && i + j < numMask; j++) {
                hasRows[i + j] = (bits & (1 << j)) != 0;
            }
        }
        return new IpcCopyRequest(appId, execId, shuffleId, mapId, attemptId, batchIndex,
            isFinal, totalBytes, exportData, offsets, hasRows);
    }
}
