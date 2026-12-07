/*
 * Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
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
package com.nvidia.spark.rapids.ress;

import ai.rapids.cudf.Rmm;
import ai.rapids.cudf.RmmCudaAsyncMemoryResource;
import ai.rapids.cudf.RmmDeviceMemoryResource;
import ai.rapids.cudf.RmmWrappingDeviceMemoryResource;

/** The CUDA memory pool behind the current RMM device resource. */
public final class RessRmmPool {
    private RessRmmPool() {}

    /** The RmmCudaAsyncMemoryResource wrapped by the current RMM device resource, or null. */
    public static RmmCudaAsyncMemoryResource currentAsyncResource() {
        RmmDeviceMemoryResource resource = Rmm.getCurrentDeviceResource();
        while (resource instanceof RmmWrappingDeviceMemoryResource) {
            resource = ((RmmWrappingDeviceMemoryResource<?>) resource).getWrapped();
        }
        return resource instanceof RmmCudaAsyncMemoryResource
            ? (RmmCudaAsyncMemoryResource) resource : null;
    }

    /**
     * The cudaMemPool_t of the current RMM async resource when it was created with POSIX file
     * descriptor handles (RmmAllocationMode.CUDA_ASYNC_POSIX_FD), so it can be exported to the
     * NodeManager; 0 otherwise.
     */
    public static long exportablePoolHandle() {
        RmmCudaAsyncMemoryResource resource = currentAsyncResource();
        if (resource == null || resource.getHandleType()
                != RmmCudaAsyncMemoryResource.HandleType.POSIX_FILE_DESCRIPTOR) {
            return 0L;
        }
        return resource.getPoolHandle();
    }
}
