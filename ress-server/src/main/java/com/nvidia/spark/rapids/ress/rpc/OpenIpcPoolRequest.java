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
 * Executor to RESS RPC, once per (appId, execId): bootstrap of the GPU mempool IPC channel. RESS
 * binds an {@code AF_UNIX SOCK_DGRAM} receiver at the proposed socket path and acks; the executor
 * then sends the pool fd via {@code sendmsg(SCM_RIGHTS)} and RESS imports it.
 *
 * Wire format (big-endian):
 *   1 byte  : TYPE_ID (23)
 *   2 bytes : appId  length, N bytes appId
 *   2 bytes : execId length, N bytes execId
 *   2 bytes : socketPath length, N bytes socketPath
 *   4 bytes : cudaDeviceId (set before cudaMemPoolImportFromShareableHandle)
 *   2 bytes : containerId length, N bytes containerId (YARN CONTAINER_ID; empty outside YARN).
 *             Absent in requests from older executors; decoded as empty.
 */
public class OpenIpcPoolRequest {

    public static final byte TYPE_ID = (byte) 23;

    public final String appId;
    public final String execId;
    public final String socketPath;
    public final int    cudaDeviceId;
    /** The executor's YARN container id; the NM destroys the imported pool on its stopContainer. */
    public final String containerId;

    public OpenIpcPoolRequest(String appId, String execId, String socketPath, int cudaDeviceId,
                              String containerId) {
        this.appId = appId;
        this.execId = execId;
        this.socketPath = socketPath;
        this.cudaDeviceId = cudaDeviceId;
        this.containerId = containerId == null ? "" : containerId;
    }

    public ByteBuffer encode() {
        byte[] appBytes  = RpcCodec.utf8(appId);
        byte[] execBytes = RpcCodec.utf8(execId);
        byte[] pathBytes = RpcCodec.utf8(socketPath);
        byte[] containerBytes = RpcCodec.utf8(containerId);
        ByteBuffer buf = ByteBuffer.allocate(1 + RpcCodec.sizeOf(appBytes)
            + RpcCodec.sizeOf(execBytes) + RpcCodec.sizeOf(pathBytes) + 4
            + RpcCodec.sizeOf(containerBytes));
        buf.put(TYPE_ID);
        RpcCodec.putBytes(buf, appBytes);
        RpcCodec.putBytes(buf, execBytes);
        RpcCodec.putBytes(buf, pathBytes);
        buf.putInt(cudaDeviceId);
        RpcCodec.putBytes(buf, containerBytes);
        buf.flip();
        return buf;
    }

    public static OpenIpcPoolRequest decode(ByteBuffer buf) {
        RpcCodec.expectType(buf, TYPE_ID, "OpenIpcPoolRequest");
        String appId = RpcCodec.getString(buf);
        String execId = RpcCodec.getString(buf);
        String socketPath = RpcCodec.getString(buf);
        int cudaDeviceId = buf.getInt();
        String containerId = buf.hasRemaining() ? RpcCodec.getString(buf) : "";
        return new OpenIpcPoolRequest(appId, execId, socketPath, cudaDeviceId, containerId);
    }
}
