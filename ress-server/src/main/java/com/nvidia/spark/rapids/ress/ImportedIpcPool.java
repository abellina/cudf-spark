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

import ai.rapids.cudf.Cuda;
import com.nvidia.spark.rapids.jni.IpcMemUtils;

import java.util.concurrent.ScheduledExecutorService;
import java.util.concurrent.TimeUnit;
import java.util.logging.Level;
import java.util.logging.Logger;

/**
 * One executor mempool imported into the NodeManager, with a count of the pointers imported
 * from it that are not yet freed.
 *
 * cudaMemPoolDestroy on an imported pool returns cudaErrorInvalidValue while any pointer
 * imported from it is live, and that failed call releases nothing: the pool, and the dead
 * executor's GPU memory behind it, stay allocated until a later destroy succeeds or the
 * NodeManager exits. Freeing the last pointer alone does not release it. Lane 2 run af
 * (2026-11-13 22:45:06, 172.31.7.141): stopApplication destroyed app 6700's pool while ingest
 * threads still held imports, the destroy failed, and 18 GB stayed allocated to the end of the
 * run. Reproduced in a standalone program (ipc_destroy.cu).
 *
 * So: {@link #close} stops new imports, the destroy runs once the count reaches zero, and a
 * failed destroy is retried every {@link #DESTROY_RETRY_INTERVAL_MS} ms for up to
 * {@link #DESTROY_RETRY_TIMEOUT_MS} ms.
 *
 * Every step logs one {@code [RESS_POOL_DESTROY]} line with {@code event=}: close-deferred,
 * import-refused, retry, destroyed, gave-up. Times are milliseconds since {@link #close}
 * ({@code sinceCloseMs}) and since the first destroy attempt ({@code sinceFirstAttemptMs}).
 */
public final class ImportedIpcPool {
    private static final Logger LOG = Logger.getLogger(ImportedIpcPool.class.getName());

    static final long DESTROY_RETRY_TIMEOUT_MS = 30_000L;
    static final long DESTROY_RETRY_INTERVAL_MS = 100L;

    /** The CUDA calls this class makes; tests substitute their own. */
    public interface DriverOps {
        long importPointer(long pool, byte[] exportData);
        void freePointer(long devPtr);
        void destroyPool(long pool, int cudaDeviceId);
    }

    /** The NodeManager's driver calls. */
    public static final DriverOps CUDA = new DriverOps() {
        @Override public long importPointer(long pool, byte[] exportData) {
            return Cuda.memPoolImportPointer(pool, exportData);
        }
        /**
         * Waits for this thread's copies to finish, then frees the imported pointer with
         * cudaFreeAsync + cudaStreamSynchronize on this thread's per-thread default stream.
         *
         * An H2D cudaMemcpy from a PAGEABLE source returns before the DMA lands, and the decode
         * buffer falls back to pageable when the pinned pool is exhausted (DirectWireDecoder).
         * Freeing the import without the sync unmaps memory the copy is still writing.
         * cudaFree of an imported pointer crashed the NodeManager in cuMemFree_v2 (lane 2,
         * 2026-11-11..13); cudaFreeAsync did not crash in ipc_min.cu
         * (20 min, ~585k import/copy/free cycles).
         */
        @Override public void freePointer(long devPtr) {
            Cuda.DEFAULT_STREAM.sync();
            Cuda.freeAsync(devPtr, Cuda.DEFAULT_STREAM);
            Cuda.DEFAULT_STREAM.sync();
        }
        @Override public void destroyPool(long pool, int cudaDeviceId) {
            Cuda.setDevice(cudaDeviceId);
            Cuda.memPoolDestroy(pool);
        }
    };

    private final String key;
    private final long handle;
    private final int cudaDeviceId;
    private final DriverOps ops;
    private final ScheduledExecutorService destroyRetryExecutor;
    private final long retryTimeoutMs;
    private final long retryIntervalMs;

    // Guarded by this.
    private int liveImports = 0;
    private boolean closed = false;
    private boolean destroyStarted = false;
    private long closeMs = 0L;

    private volatile boolean destroyed = false;

    public ImportedIpcPool(String key, long handle, int cudaDeviceId, DriverOps ops,
                           ScheduledExecutorService destroyRetryExecutor) {
        this(key, handle, cudaDeviceId, ops, destroyRetryExecutor,
            DESTROY_RETRY_TIMEOUT_MS, DESTROY_RETRY_INTERVAL_MS);
    }

    ImportedIpcPool(String key, long handle, int cudaDeviceId, DriverOps ops,
                    ScheduledExecutorService destroyRetryExecutor,
                    long retryTimeoutMs, long retryIntervalMs) {
        this.key = key;
        this.handle = handle;
        this.cudaDeviceId = cudaDeviceId;
        this.ops = ops;
        this.destroyRetryExecutor = destroyRetryExecutor;
        this.retryTimeoutMs = retryTimeoutMs;
        this.retryIntervalMs = retryIntervalMs;
    }

    /** The imported cudaMemPool_t, for logging. */
    public long handle() {
        return handle;
    }

    public synchronized int liveImports() {
        return liveImports;
    }

    public boolean isDestroyed() {
        return destroyed;
    }

    /**
     * Imports a pointer from this pool. Pair with {@link #freePointer}.
     * @throws IllegalStateException after {@link #close}
     */
    public long importPointer(byte[] exportData) {
        synchronized (this) {
            if (closed) {
                LOG.warning(String.format(
                    "[RESS_POOL_DESTROY] event=import-refused key=%s pool=0x%x liveImports=%d "
                        + "sinceCloseMs=%d",
                    key, handle, liveImports, System.currentTimeMillis() - closeMs));
                throw new IllegalStateException(
                    "[RESS] imported IPC pool " + key + " is closed (application stopped)");
            }
            liveImports++;
        }
        try {
            return ops.importPointer(handle, exportData);
        } catch (Throwable t) {
            importReleased();
            throw t;
        }
    }

    /** Frees a pointer from {@link #importPointer}. The import is counted as released even if
     *  the free throws; a pointer the free left live makes the destroy fail and retry. */
    public void freePointer(long devPtr) {
        try {
            ops.freePointer(devPtr);
        } finally {
            importReleased();
        }
    }

    /** Stops new imports; the pool is destroyed now if no import is live, else on the last
     *  {@link #freePointer}. Idempotent. */
    public void close() {
        boolean destroyNow;
        synchronized (this) {
            if (!closed) {
                closed = true;
                closeMs = System.currentTimeMillis();
            }
            destroyNow = liveImports == 0 && !destroyStarted;
            if (destroyNow) {
                destroyStarted = true;
            } else if (!destroyStarted) {
                LOG.info(String.format(
                    "[RESS_POOL_DESTROY] event=close-deferred key=%s pool=0x%x liveImports=%d",
                    key, handle, liveImports));
            }
        }
        if (destroyNow) {
            destroyWithRetry(System.currentTimeMillis(), 1);
        }
    }

    private void importReleased() {
        boolean destroyNow;
        synchronized (this) {
            liveImports--;
            destroyNow = closed && liveImports == 0 && !destroyStarted;
            if (destroyNow) {
                destroyStarted = true;
            }
        }
        if (destroyNow) {
            destroyWithRetry(System.currentTimeMillis(), 1);
        }
    }

    private void destroyWithRetry(long firstAttemptMs, int attempt) {
        long sinceCloseMs;
        synchronized (this) {
            sinceCloseMs = System.currentTimeMillis() - closeMs;
        }
        try {
            ops.destroyPool(handle, cudaDeviceId);
            destroyed = true;
            LOG.info(String.format(
                "[RESS_POOL_DESTROY] event=destroyed key=%s pool=0x%x attempt=%d "
                    + "sinceCloseMs=%d sinceFirstAttemptMs=%d",
                key, handle, attempt, sinceCloseMs,
                System.currentTimeMillis() - firstAttemptMs));
            return;
        } catch (Throwable t) {
            long sinceFirstAttemptMs = System.currentTimeMillis() - firstAttemptMs;
            if (sinceFirstAttemptMs + retryIntervalMs > retryTimeoutMs) {
                LOG.log(Level.SEVERE, String.format(
                    "[RESS_POOL_DESTROY] event=gave-up key=%s pool=0x%x attempt=%d "
                        + "sinceCloseMs=%d sinceFirstAttemptMs=%d timeoutMs=%d liveImports=%d: "
                        + "the pool's GPU memory stays allocated until the NodeManager exits: %s",
                    key, handle, attempt, sinceCloseMs, sinceFirstAttemptMs, retryTimeoutMs,
                    liveImports(), t.getMessage()));
                return;
            }
            LOG.warning(String.format(
                "[RESS_POOL_DESTROY] event=retry key=%s pool=0x%x attempt=%d sinceCloseMs=%d "
                    + "sinceFirstAttemptMs=%d nextInMs=%d liveImports=%d: %s",
                key, handle, attempt, sinceCloseMs, sinceFirstAttemptMs, retryIntervalMs,
                liveImports(), t.getMessage()));
        }
        try {
            destroyRetryExecutor.schedule(() -> destroyWithRetry(firstAttemptMs, attempt + 1),
                retryIntervalMs, TimeUnit.MILLISECONDS);
        } catch (Throwable rejected) {
            LOG.severe(String.format(
                "[RESS_POOL_DESTROY] event=gave-up key=%s pool=0x%x attempt=%d: retry not "
                    + "scheduled: %s",
                key, handle, attempt, rejected.getMessage()));
        }
    }
}
