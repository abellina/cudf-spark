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
import java.nio.charset.StandardCharsets;

/**
 * Reducer → RESS: "I've allocated my GPU buffer and you may H2D into it now."
 *
 * <p>Carries the {@code cudaMemPoolPtrExportData} blob produced by
 * {@code cudaMemPoolExportPointer} on the reducer's device buffer. RESS imports
 * that blob via {@code Cuda.memPoolImportPointer}
 * using the previously-shared pool handle (set up at app start via OpenIpcPool),
 * runs an H2D from the batch's pinned host buffer into the imported pointer,
 * syncs, releases the import, and replies with {@link BatchDelivered}.
 *
 * <p>Why exportData (not a raw pointer): RESS NM and the reducer's executor live
 * in different processes. Raw device pointers are only valid in their owning
 * process's CUDA context. The pool-export/import pattern (cudaMemPoolExportPointer
 * / cudaMemPoolImportPointer) is the symmetric of the mapper-push IpcCopyRequest
 * path that already works in this codebase.
 *
 * <p>Why destOffset is separate from exportData: cudaMemPoolExportPointer only
 * accepts the BASE address of a pool allocation. The reducer stages several
 * batches into one corpus arena at a running offset, so the address it wants
 * written to is interior to the allocation and cannot be exported. The reducer
 * therefore exports the arena base and sends the offset alongside; the server
 * imports the base and writes at (imported + destOffset).
 *
 * <p>Wire format (big-endian):
 *   1 byte  : TYPE_ID (28)
 *   8 bytes : streamId
 *   8 bytes : batchId
 *   2 bytes : appId length, N bytes appId
 *   2 bytes : execId length, N bytes execId
 *   8 bytes : deviceCapacity (must be >= batch.actualBytes)
 *   8 bytes : destOffset (byte offset past the exported base to write at)
 *   2 bytes : exportData length
 *   N bytes : exportData (typically 64 bytes — cudaMemPoolPtrExportData)
 */
public final class AcceptIntoRequest {
    public static final byte TYPE_ID = (byte) 28;

    public final long streamId;
    public final long batchId;
    public final String appId;
    public final String execId;
    public final long deviceCapacity;
    /** Byte offset past the exported base address at which the server must write. */
    public final long destOffset;
    public final byte[] exportData;

    public AcceptIntoRequest(long streamId, long batchId, String appId, String execId,
                      long deviceCapacity, long destOffset, byte[] exportData) {
        this.streamId = streamId;
        this.batchId = batchId;
        this.appId = appId;
        this.execId = execId;
        this.deviceCapacity = deviceCapacity;
        this.destOffset = destOffset;
        this.exportData = exportData == null ? new byte[0] : exportData;
    }

    public ByteBuffer encode() {
        byte[] app = appId == null ? new byte[0] : appId.getBytes(StandardCharsets.UTF_8);
        byte[] exec = execId == null ? new byte[0] : execId.getBytes(StandardCharsets.UTF_8);
        int size = 1 + 8 + 8 + 2 + app.length + 2 + exec.length + 8 + 8 + 2 + exportData.length;
        ByteBuffer buf = ByteBuffer.allocate(size);
        buf.put(TYPE_ID);
        buf.putLong(streamId);
        buf.putLong(batchId);
        buf.putShort((short) app.length);
        buf.put(app);
        buf.putShort((short) exec.length);
        buf.put(exec);
        buf.putLong(deviceCapacity);
        buf.putLong(destOffset);
        buf.putShort((short) exportData.length);
        buf.put(exportData);
        buf.flip();
        return buf;
    }

    public static AcceptIntoRequest decode(ByteBuffer buf) {
        buf.get(); // type
        long streamId = buf.getLong();
        long batchId = buf.getLong();
        byte[] app = new byte[buf.getShort() & 0xffff];
        buf.get(app);
        byte[] exec = new byte[buf.getShort() & 0xffff];
        buf.get(exec);
        long deviceCapacity = buf.getLong();
        long destOffset = buf.getLong();
        byte[] exportData = new byte[buf.getShort() & 0xffff];
        buf.get(exportData);
        return new AcceptIntoRequest(
            streamId,
            batchId,
            new String(app, StandardCharsets.UTF_8),
            new String(exec, StandardCharsets.UTF_8),
            deviceCapacity,
            destOffset,
            exportData);
    }
}
