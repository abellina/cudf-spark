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

package com.nvidia.spark.rapids.ress;
import com.nvidia.spark.rapids.ress.store.MapOutputBatchWrite;
import com.nvidia.spark.rapids.ress.store.RessMapOutputStore;

import com.nvidia.spark.rapids.ress.metrics.RessGauges;
import com.nvidia.spark.rapids.ress.metrics.RessNvtx;

import com.nvidia.spark.rapids.ress.rpc.*;

import com.nvidia.spark.rapids.jni.IpcMemUtils;
import org.apache.spark.network.client.RpcResponseCallback;
import org.apache.spark.network.client.TransportClient;

import java.util.function.Supplier;
import java.util.ArrayList;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.ScheduledExecutorService;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.logging.Logger;
import ai.rapids.cudf.Cuda;
import ai.rapids.cudf.DeviceMemoryBuffer;
import ai.rapids.cudf.HostMemoryBuffer;
import java.io.IOException;
import java.net.SocketTimeoutException;
import java.nio.file.Files;
import java.nio.file.Paths;
import java.nio.file.attribute.PosixFilePermissions;
import java.security.SecureRandom;
import java.util.logging.Level;

/**
 * RESS ingest plane: the executor-facing IPC ingest RPC handlers. Map-output state goes
 * through {@link RessMapOutputStore}. Shared IPC-device state stays in {@link RessBlockHandler},
 * reached via {@link #owner}.
 */
public class RessIngestHandler {
    private final RessBlockHandler owner;
    private final RessMapOutputStore store;
    private static final Logger LOG =
        Logger.getLogger(RessIngestHandler.class.getName());

    private final ExecutorService ipcIngestExecutor;
    private final RessNvtx nvtx;
    /** Outstanding IPC ingests, so an {@link IpcReleaseRequest} can cancel or await one. */
    private final OutstandingIngests outstanding = new OutstandingIngests();

    // GPU mempool IPC plane. OpenIpcPool: register the pool, reply with a nonce; the pool fd
    // arrives on the fd socket with that nonce and is imported on a worker thread (see the fd
    // handoff section). IpcCopy: import pointer, D2H, submit, free pointer.

    /** appId/execId -> imported peer mempool future. IpcCopy blocks on it to absorb
     *  the race between the OpenIpcPool ack and the import finishing. */
    private final ConcurrentHashMap<String, CompletableFuture<ImportedIpcPool>> ipcPoolByExec =
        new ConcurrentHashMap<>();

    /** Apps stopApplication has run for. OpenIpcPool for these is refused, and an import that
     *  finishes after the stop closes its pool at once. One entry per app for the NM's life. */
    private final Set<String> stoppedApps = ConcurrentHashMap.newKeySet();

    /** YARN container id -> appId/execId, recorded at OpenIpcPool. */
    private final ConcurrentHashMap<String, String> execKeyByContainer = new ConcurrentHashMap<>();

    /** Containers stopContainer has run for -> their appId. OpenIpcPool from these is refused.
     *  Dropped at stopApplication. */
    private final ConcurrentHashMap<String, String> stoppedContainers = new ConcurrentHashMap<>();

    /** Runs the retries of a failed imported-pool destroy (ImportedIpcPool). */
    private final ScheduledExecutorService poolDestroyRetryExecutor =
        RessPools.newScheduled("ipcPoolDestroy", "ress-ipc-pool-destroy");

    /** appId/execId -> CUDA device id the executor uses. */
    private final ConcurrentHashMap<String, Integer> ipcDeviceByExec = new ConcurrentHashMap<>();

    /** IPC pool future registered for {@code appId/execId}, or null. */
    CompletableFuture<ImportedIpcPool> getIpcPoolFuture(String key) {
        return ipcPoolByExec.get(key);
    }

    /** CUDA device id registered for {@code appId/execId}, or null. */
    Integer getIpcDevice(String key) {
        return ipcDeviceByExec.get(key);
    }

    private static String execKey(String appId, String execId) {
        return appId + "/" + execId;
    }

    RessIngestHandler(RessBlockHandler owner,
                      RessMapOutputStore store,
                      ExecutorService ipcIngestExecutor,
                      RessNvtx nvtx) {
        this.owner = owner;
        this.nvtx = nvtx;
        this.store = store;
        this.ipcIngestExecutor = ipcIngestExecutor;
    }

    void close() {
        closeFdReceiver();
        ipcIngestExecutor.shutdownNow();
        poolDestroyRetryExecutor.shutdownNow();
    }

    /** Close every imported peer mempool of {@code appId}: no new imports, and each pool is
     *  destroyed once its last imported pointer is freed (ImportedIpcPool). Returns the number
     *  scheduled. */
    int destroyIpcPoolsForApp(String appId) {
        // Before the scan: an OpenIpcPool that lands after this sees the app as stopped.
        stoppedApps.add(appId);
        String prefix = appId + "/";
        execKeyByContainer.values().removeIf(k -> k.startsWith(prefix));
        stoppedContainers.values().removeIf(appId::equals);
        dropPending(p -> p.appId.equals(appId), "application stopped");
        int destroyed = 0;
        for (String key : new ArrayList<>(ipcPoolByExec.keySet())) {
            if (key.startsWith(prefix)) {
                CompletableFuture<ImportedIpcPool> ipcPoolEntry = ipcPoolByExec.remove(key);
                ipcDeviceByExec.remove(key);
                if (ipcPoolEntry != null) {
                    closeIpcPool(ipcPoolEntry);
                    destroyed++;
                }
            }
        }
        return destroyed;
    }

    /** Close the imported peer mempool of the executor in YARN container {@code containerId}
     *  (stopContainer): an executor removed before its app ends (dynamic allocation, a killed
     *  executor) otherwise keeps its GPU memory allocated until stopApplication. Returns true if
     *  a pool was scheduled for destroy. */
    boolean destroyIpcPoolForContainer(String appId, String containerId) {
        // Before the lookup: an OpenIpcPool from this container that lands after this is refused.
        stoppedContainers.put(containerId, appId);
        String key = execKeyByContainer.remove(containerId);
        if (key == null) {
            return false;
        }
        dropPending(p -> p.key.equals(key), "container stopped");
        CompletableFuture<ImportedIpcPool> ipcPoolEntry = ipcPoolByExec.remove(key);
        ipcDeviceByExec.remove(key);
        if (ipcPoolEntry == null) {
            return false;
        }
        LOG.info(String.format(
            "[RESS_POOL_DESTROY] event=container-stop key=%s container=%s", key, containerId));
        closeIpcPool(ipcPoolEntry);
        return true;
    }

    /** Closes the pool on the ingest pool, off the stopApplication/stopContainer thread. */
    private void closeIpcPool(CompletableFuture<ImportedIpcPool> ipcPoolEntry) {
        // thenAcceptAsync, not getNow: an import still in flight is closed when it finishes.
        // A failed import completes exceptionally and has no pool to destroy.
        ipcPoolEntry.thenAcceptAsync(ImportedIpcPool::close, ipcIngestExecutor);
    }

    // ---- GPU mempool fd handoff ----
    //
    // OpenIpcPool arrives over the RESS RPC, which Spark's authentication covers. It registers the
    // executor's pool and replies with a one-time nonce and the path of this service's fd socket.
    // The executor sends its exported pool fd there with the nonce. The socket itself is open to
    // any local process, so an fd is imported only when its nonce matches a registration.

    /** Nonce length in bytes. */
    private static final int NONCE_BYTES = 16;
    /** listen() backlog of the fd socket. */
    private static final int FD_BACKLOG = 128;
    /** How long one acceptFd waits before the accept loop rechecks for close. */
    private static final int FD_ACCEPT_TIMEOUT_MS = 1000;

    /** A registration whose fd has not arrived yet. */
    private static final class PendingPool {
        final String key;
        final String appId;
        final int cudaDeviceId;
        final CompletableFuture<ImportedIpcPool> future;

        PendingPool(String key, String appId, int cudaDeviceId,
                    CompletableFuture<ImportedIpcPool> future) {
            this.key = key;
            this.appId = appId;
            this.cudaDeviceId = cudaDeviceId;
            this.future = future;
        }
    }

    /** Hex nonce -> the registration it was issued for. Removed when its fd arrives. */
    private final ConcurrentHashMap<String, PendingPool> pendingByNonce = new ConcurrentHashMap<>();
    private final SecureRandom nonceRandom = new SecureRandom();

    /** The fd socket and its accept thread; unset until {@link #startFdReceiver}. */
    private volatile int fdListenFd = -1;
    private volatile String fdSocketPath;
    private volatile Thread fdAcceptThread;
    private volatile boolean fdReceiverClosed;

    /**
     * Listen for pool fds at {@code path}. Called once by the NodeManager service. Local mode
     * hands device pointers over in-process and does not listen.
     */
    synchronized void startFdReceiver(String path) throws IOException {
        if (fdListenFd >= 0) {
            throw new IllegalStateException(
                "[RESS] fd socket already listening at " + fdSocketPath);
        }
        int listenFd = IpcMemUtils.listenFdReceiver(path, FD_BACKLOG);
        try {
            // Executor containers may run as another user than the NodeManager. Any local process
            // may connect; only an fd sent with a nonce from an OpenIpcPool reply is imported.
            Files.setPosixFilePermissions(Paths.get(path),
                PosixFilePermissions.fromString("rw-rw-rw-"));
        } catch (IOException | RuntimeException e) {
            IpcMemUtils.closeFdReceiver(listenFd, path);
            throw e;
        }
        fdListenFd = listenFd;
        fdSocketPath = path;
        Thread t = new Thread(this::acceptFds, "ress-ipc-fd-accept");
        t.setDaemon(true);
        fdAcceptThread = t;
        t.start();
        LOG.info("[RESS] listening for pool fds at " + path);
    }

    private void closeFdReceiver() {
        fdReceiverClosed = true;
        Thread t = fdAcceptThread;
        if (t != null) {
            try {
                t.join(2L * FD_ACCEPT_TIMEOUT_MS);
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
            }
        }
        if (fdListenFd >= 0) {
            IpcMemUtils.closeFdReceiver(fdListenFd, fdSocketPath);
            fdListenFd = -1;
        }
    }

    private void acceptFds() {
        while (!fdReceiverClosed) {
            IpcMemUtils.ReceivedFd received;
            try {
                received = IpcMemUtils.acceptFd(fdListenFd, FD_ACCEPT_TIMEOUT_MS);
            } catch (Throwable t) {
                // A timeout, or one bad connection: the socket keeps listening.
                if (!fdReceiverClosed && !(t instanceof SocketTimeoutException)) {
                    LOG.warning("[RESS] pool fd accept failed: " + t);
                }
                continue;
            }
            final int fd = received.fd;
            PendingPool p = pendingByNonce.remove(hex(received.payload));
            if (p == null) {
                LOG.warning(String.format("[RESS] refused a pool fd without a valid OpenIpcPool "
                    + "nonce from pid=%d uid=%d gid=%d", received.pid, received.uid, received.gid));
                closeFdQuietly(fd);
            } else {
                try {
                    ipcIngestExecutor.submit(() -> importPool(p, fd));
                } catch (java.util.concurrent.RejectedExecutionException e) {
                    closeFdQuietly(fd);
                    p.future.completeExceptionally(e);
                }
            }
        }
    }

    private void importPool(PendingPool p, int fd) {
        try {
            try {
                Cuda.setDevice(p.cudaDeviceId);
            } catch (Throwable e) {
                closeFdQuietly(fd);
                throw e;
            }
            // Closes fd whether or not the import succeeds.
            long peerPool = Cuda.memPoolImportFromPosixFd(fd);
            ImportedIpcPool imported = new ImportedIpcPool(p.key, peerPool, p.cudaDeviceId,
                ImportedIpcPool.CUDA, poolDestroyRetryExecutor);
            LOG.info(String.format("[RESS] OpenIpcPool imported key=%s dev=%d peerPool=0x%x",
                p.key, p.cudaDeviceId, peerPool));
            if (stoppedApps.contains(p.appId)) {
                // stopApplication ran while this import was in flight.
                LOG.warning(String.format(
                    "[RESS_POOL_DESTROY] event=import-after-stop key=%s pool=0x%x",
                    p.key, peerPool));
                imported.close();
            }
            p.future.complete(imported);
        } catch (Throwable e) {
            p.future.completeExceptionally(e);
            LOG.severe(String.format("[RESS] OpenIpcPool import failed key=%s dev=%d: %s",
                p.key, p.cudaDeviceId, e.getMessage()));
        }
    }

    private static void closeFdQuietly(int fd) {
        try {
            IpcMemUtils.closeFd(fd);
        } catch (Throwable t) {
            LOG.warning("[RESS] close of pool fd " + fd + " failed: " + t);
        }
    }

    /** Drop the registrations {@code which} selects that are still waiting for their fd, and fail
     *  their pool futures so nothing waits on them. */
    private void dropPending(java.util.function.Predicate<PendingPool> which, String reason) {
        pendingByNonce.values().removeIf(p -> {
            if (!which.test(p)) {
                return false;
            }
            p.future.completeExceptionally(new IllegalStateException(
                "[RESS] pool fd for " + p.key + " never arrived: " + reason));
            return true;
        });
    }

    private static String hex(byte[] b) {
        StringBuilder sb = new StringBuilder(b.length * 2);
        for (byte x : b) {
            sb.append(String.format("%02x", x & 0xff));
        }
        return sb.toString();
    }

    void handleOpenIpcPool(OpenIpcPoolRequest req, TransportClient client,
                                    RpcResponseCallback callback) {
        nvtx.push("RESS:OpenIpcPool");
        try {
            // Imported pools are released by stopContainer for the executor's container, or by
            // stopApplication; releasing on channelInactive breaks executors that reconnect
            // after an idle disconnect.
            String key = execKey(req.appId, req.execId);
            if (stoppedApps.contains(req.appId)) {
                LOG.warning(String.format(
                    "[RESS_POOL_DESTROY] event=open-refused key=%s: application already stopped",
                    key));
                callback.onFailure(new IllegalStateException(
                    "[RESS] OpenIpcPool after stopApplication for " + key));
                return;
            }
            final String containerId = req.containerId;
            if (!containerId.isEmpty() && stoppedContainers.containsKey(containerId)) {
                LOG.warning(String.format(
                    "[RESS_POOL_DESTROY] event=open-refused key=%s container=%s: "
                        + "container already stopped", key, containerId));
                callback.onFailure(new IllegalStateException(
                    "[RESS] OpenIpcPool after stopContainer for " + key + " " + containerId));
                return;
            }
            String socketPath = fdSocketPath;
            if (socketPath == null) {
                callback.onFailure(new IllegalStateException(
                    "[RESS] OpenIpcPool: this RESS does not receive pool fds"));
                return;
            }
            CompletableFuture<ImportedIpcPool> poolFuture = new CompletableFuture<>();
            CompletableFuture<ImportedIpcPool> existing =
                ipcPoolByExec.putIfAbsent(key, poolFuture);
            if (existing != null) {
                if (existing.isDone()) {
                    callback.onFailure(new IllegalStateException(
                        "[RESS] OpenIpcPool: a pool is already imported for " + key));
                    return;
                }
                // The executor retries before its fd arrived: issue a new nonce for the same
                // registration and drop the old one.
                pendingByNonce.values().removeIf(p -> p.key.equals(key));
                poolFuture = existing;
            }
            ipcDeviceByExec.put(key, req.cudaDeviceId);
            if (!containerId.isEmpty()) {
                execKeyByContainer.put(containerId, key);
                if (stoppedContainers.containsKey(containerId)) {
                    // stopContainer ran between the check above and the put.
                    destroyIpcPoolForContainer(req.appId, containerId);
                }
            }
            byte[] nonce = new byte[NONCE_BYTES];
            nonceRandom.nextBytes(nonce);
            pendingByNonce.put(hex(nonce),
                new PendingPool(key, req.appId, req.cudaDeviceId, poolFuture));
            callback.onSuccess(new OpenIpcPoolAck(nonce, socketPath).encode());
        } finally {
            nvtx.pop();
        }
    }

    /** SealMap: record the map's batch count and seal it if ready. Recorded before the ack:
     *  once acked, the map task reports status and reducers may arrive. */
    void handleSealMap(SealMapRequest req, RpcResponseCallback callback) {
        try {
            store.sealMap(req.appId, req.execId, req.shuffleId, req.mapId, req.attemptId,
                req.numBatches, req.numPartitions);
            callback.onSuccess(new IpcCopyAck(req.shuffleId, req.mapId).encode());
        } catch (Throwable e) {
            LOG.severe("[RESS] SealMap failed " + req + ": " + e.getMessage());
            callback.onFailure(e);
        }
    }

    void handleIpcCopy(IpcCopyRequest req, RpcResponseCallback callback) {
        handleIpcCopy(req, callback, 0L, 0, false);
    }

    void handleIpcCopy(IpcCopyRequest req, RpcResponseCallback callback,
                               long directDevicePtr, int directCudaDeviceId,
                               boolean directPointer) {
        final long arrivedNs = System.nanoTime();
        // Covers the netty IO thread visit; a large range means the IO thread was delayed.
        nvtx.push("RESS:IpcCopy:handler",
            () -> "s=" + req.shuffleId + ",m=" + req.mapId + ",b=" + req.batchIndex);
        nvtx.push("RESS:IpcCopy");
        try {
            int numPartitions = req.partitionByteOffsets.length - 1;

            // Ack only after importPointer, D2H and ipcFreePointer: an earlier ack lets the task
            // free the device buffer RESS still reads, or report output durable while on device.
            final CompletableFuture<ImportedIpcPool> poolF;
            final int cudaDeviceId;
            if (directPointer) {
                poolF = null;
                cudaDeviceId = directCudaDeviceId;
            } else {
                poolF = ipcPoolByExec.get(execKey(req.appId, req.execId));
                if (poolF == null) {
                    callback.onFailure(new IllegalStateException(
                        "[RESS] IpcCopy before OpenIpcPool for " + req.appId + "/" + req.execId));
                    return;
                }
                Integer dev = ipcDeviceByExec.get(execKey(req.appId, req.execId));
                cudaDeviceId = dev == null ? 0 : dev;
            }
            // Same tag as the executor's commitViaIpc ranges; built only when NVTX is on.
            final Supplier<String> batchTag = () -> String.format("s=%d,m=%d,b=%d,sz=%d",
                req.shuffleId, req.mapId, req.batchIndex, req.totalBytes);
            final AutoCloseable queueRangeId = nvtx.startRange("RESS:IpcCopy:queue", batchTag);
            // Register before queueing so a concurrent IpcReleaseRequest finds the slot.
            final OutstandingIngests.Slot slot = outstanding.begin(
                req.appId, req.execId, req.shuffleId, req.mapId, req.batchIndex, req.attemptId);
            ipcIngestExecutor.submit(() -> ingestIpcCopy(
                req, callback, directPointer, directDevicePtr, poolF, cudaDeviceId,
                numPartitions, arrivedNs, batchTag, queueRangeId, slot));
        } finally {
            nvtx.pop();  // RESS:IpcCopy
            nvtx.pop();  // RESS:IpcCopy:handler — bottom of netty IO thread visit
        }
    }

    /** Allocation offset within the peer pool: the last 8 bytes of cudaMemPoolPtrExportData. */
    private static long exportOffset(byte[] exportData) {
        if (exportData == null || exportData.length < 32) {
            return -1L;
        }
        long v = 0L;
        for (int i = 31; i >= 24; i--) {
            v = (v << 8) | (exportData[i] & 0xffL);
        }
        return v;
    }

    /** "rc type dev" for a pointer, matching the fields the failure path prints. */
    private static String ptrAttrs(String prefix, long ptr) {
        try {
            long[] a = IpcMemUtils.pointerAttributes(ptr);
            if (a != null && a.length == 3) {
                return String.format("%s_attr_rc=%d %s_type=%d %s_dev=%d",
                    prefix, a[0], prefix, a[1], prefix, a[2]);
            }
        } catch (Throwable ignored) {
        }
        return String.format("%s_attr_rc=? %s_type=? %s_dev=?", prefix, prefix, prefix);
    }

    /** First 32 bytes of the cudaMemPoolPtrExportData as hex, plus its length. */
    private static String exportDataHex(byte[] exportData) {
        if (exportData == null) {
            return "<null>";
        }
        int n = Math.min(exportData.length, 32);
        StringBuilder sb = new StringBuilder(n * 2);
        for (int i = 0; i < n; i++) {
            sb.append(String.format("%02x", exportData[i] & 0xff));
        }
        return sb.toString() + (exportData.length > 32 ? "..." : "")
            + "[len=" + exportData.length + "]";
    }

    private void ingestIpcCopy(
            IpcCopyRequest req,
            RpcResponseCallback callback,
            boolean directPointer,
            long directDevicePtr,
            CompletableFuture<ImportedIpcPool> poolF,
            int cudaDeviceId,
            int numPartitions,
            long arrivedNs,
            Supplier<String> batchTag,
            AutoCloseable queueRangeId,
            OutstandingIngests.Slot slot) {
        nvtx.endRange(queueRangeId);
        // claim() fails if the producer already released the pointer; it must not be touched.
        if (!slot.claim()) {
            LOG.info(String.format(
                "[RESS] IpcCopy cancelled before ingest app=%s exec=%s shuffle=%d map=%d "
                    + "batch=%d attempt=%d -- producer released the exported pointer",
                req.appId, req.execId, req.shuffleId, req.mapId, req.batchIndex, req.attemptId));
            try {
                callback.onFailure(new IllegalStateException(
                    "[RESS] IpcCopy cancelled by IpcReleaseRequest"));
            } catch (Throwable ignored) {
                // The producer is no longer waiting on this ack.
            }
            slot.finish();
            return;
        }
        nvtx.push("RESS:IpcCopy:ingest", batchTag);
        long peerDevPtr = 0L;
        ImportedIpcPool importedPool = null;
        long okDstAddr = 0L;
        long okSrcAddr = 0L;  // peerDevPtr is zeroed after ipcFreePointer; capture it first
        String okSrcAttrs = "src_attr_rc=? src_type=? src_dev=?";
        String okDstAttrs = "dst_attr_rc=? dst_type=? dst_dev=?";
        boolean acked = false;
        MapOutputBatchWrite write = null;
        try {
            if (req.partitionByteOffsets[numPartitions] != req.totalBytes) {
                throw new IllegalArgumentException(String.format(
                    "[RESS] partition offsets total does not match request total "
                        + "shuffle=%d map=%d batch=%d offsetsTotal=%d totalBytes=%d",
                    req.shuffleId, req.mapId, req.batchIndex,
                    req.partitionByteOffsets[numPartitions], req.totalBytes));
            }

            // Register the batch and borrow its ingest slab, blocking while the ingest budget is
            // exhausted. The device pointer is imported only once the slab is held.
            final long d2hStartNs = System.nanoTime();
            nvtx.push("RESS:IpcCopy:beginBatch", batchTag);
            try {
                write = store.beginBatch(req.appId, req.execId, req.shuffleId, req.mapId,
                    req.attemptId, req.batchIndex, req.isFinalBatch, numPartitions,
                    req.partitionByteOffsets, req.hasRows);
            } finally {
                nvtx.pop();
            }
            Cuda.setDevice(cudaDeviceId);
            long peerPoolHandle = 0L;
            if (directPointer) {
                peerDevPtr = directDevicePtr;
            } else {
                nvtx.push("RESS:IpcCopy:openPoolWait");
                try {
                    importedPool = poolF.get();  // wait for OpenIpcPool import
                    peerPoolHandle = importedPool.handle();
                } finally { nvtx.pop(); }
                nvtx.push("RESS:IpcCopy:importPointer");
                try {
                    peerDevPtr = importedPool.importPointer(req.exportData);
                    // Counted here so RESS device residency is exact.
                    RessGauges.addImportedDevice(req.totalBytes);
                } finally { nvtx.pop(); }
            }
            if (req.totalBytes != 0L) {

                // One D2H for the whole batch into the write's slab.
                HostMemoryBuffer pbuf = write.slab();
                nvtx.push("RESS:IpcCopy:memcpyD2HPageable", batchTag);
                try {
                    okDstAddr = pbuf.getAddress();
                    okSrcAddr = peerDevPtr;
                    // Sampled before the copy because the pointer is freed afterwards.
                    if (LOG.isLoggable(Level.FINE)) {
                        okSrcAttrs = ptrAttrs("src", peerDevPtr);
                        okDstAttrs = ptrAttrs("dst", pbuf.getAddress());
                    }
                    // Wraps the imported pointer without owning it: close frees nothing.
                    try (DeviceMemoryBuffer src =
                             DeviceMemoryBuffer.fromRmm(peerDevPtr, req.totalBytes, 0L)) {
                        pbuf.copyFromMemoryBuffer(0L, src, 0L, req.totalBytes, Cuda.DEFAULT_STREAM);
                    }
                } finally { nvtx.pop(); }
                RessGauges.addIngest(req.totalBytes);
            }

            // The batch is on the host: release the peer's device memory before the commit,
            // which with a zero pageable budget waits for the batch to reach disk.
            if (!directPointer) {
                // Free on this CUDA-bound thread; much slower from a thread without a context.
                nvtx.push("RESS:IpcCopy:closePointer");
                logIpcFree(req, peerPoolHandle, peerDevPtr, "ok");
                try { importedPool.freePointer(peerDevPtr); }
                finally {
                    RessGauges.releaseImportedDevice(req.totalBytes);
                    nvtx.pop();
                }
            }
            peerDevPtr = 0L;

            nvtx.push("RESS:IpcCopy:commit", batchTag);
            try {
                write.commit();
            } finally {
                nvtx.pop();
            }

            nvtx.push("RESS:IpcCopy:ack-onSuccess");
            try {
                callback.onSuccess(
                    new IpcCopyAck(req.shuffleId, req.mapId).encode());
            } finally { nvtx.pop(); }
            acked = true;
            // Same fields as the failure log so ok and failing lines are comparable.
            if (LOG.isLoggable(Level.FINE)) {
                long ackedMs = (System.nanoTime() - arrivedNs) / 1_000_000L;
                long okPeerPool = -1L;
                if (!directPointer && poolF != null) {
                    okPeerPool = poolHandleOrMinusOne(poolF);
                }
                LOG.fine(String.format(
                    "[RESS] IpcCopy ok app=%s exec=%s shuffle=%d map=%d batch=%d attempt=%d "
                        + "totalBytes=%d dev=%d peerPool=0x%x exportData=%s poolOffset=0x%x "
                        + ": size=%d src=0x%x dst=0x%x %s %s arrivedToAckMs=%d d2hStartToAckMs=%d",
                    req.appId, req.execId, req.shuffleId, req.mapId, req.batchIndex,
                    req.attemptId, req.totalBytes, cudaDeviceId, okPeerPool,
                    exportDataHex(req.exportData), exportOffset(req.exportData), req.totalBytes,
                    okSrcAddr, okDstAddr, okSrcAttrs, okDstAttrs, ackedMs,
                    (System.nanoTime() - d2hStartNs) / 1_000_000L));
            }
        } catch (Throwable e) {
            if (write != null) {

                // A write that was not committed returns its slab here. A failed commit has
                // already failed and released it.
                try {
                    write.abort(e);
                } catch (Throwable abortErr) {
                    LOG.log(Level.WARNING, "[RESS] abort failed for " + req, abortErr);
                }
            }
            // Log exportData and pool handle to separate corrupt exportData from pool mismatch.
            String exportHex = exportDataHex(req.exportData);
            long peerPoolHandleForLog = -1L;
            if (!directPointer && poolF != null) {
                peerPoolHandleForLog = poolHandleOrMinusOne(poolF);
            }
            LOG.severe(String.format(
                "[RESS] IpcCopy ingest failed app=%s exec=%s shuffle=%d map=%d "
                    + "batch=%d attempt=%d totalBytes=%d dev=%d "
                    + "peerPool=0x%x exportData=%s poolOffset=0x%x : %s",
                req.appId, req.execId,
                req.shuffleId, req.mapId, req.batchIndex, req.attemptId,
                req.totalBytes, cudaDeviceId, peerPoolHandleForLog,
                exportHex, exportOffset(req.exportData), e.getMessage()));
            if (!directPointer && peerDevPtr != 0L) {
                logIpcFree(req, peerPoolHandleForLog, peerDevPtr, "failure");
                try { importedPool.freePointer(peerDevPtr); }
                catch (Throwable ignored) {}
                finally { RessGauges.releaseImportedDevice(req.totalBytes); }
            }
            if (!acked) {
                try { callback.onFailure(e); } catch (Throwable ignored) {}
            }
        } finally {
            // The pointer is freed or was never imported, so a pending release can be acked.
            slot.finish();
            nvtx.pop();
        }
    }

    /** The imported pool handle if the import finished, else -1; for logging. */
    private static long poolHandleOrMinusOne(CompletableFuture<ImportedIpcPool> poolF) {
        try {
            ImportedIpcPool p = poolF.getNow(null);
            return p == null ? -1L : p.handle();
        } catch (Throwable ignored) {
            return -1L;
        }
    }

    /** Logged before every free of an imported pointer, so a crash inside cudaFree leaves the
     *  request it belonged to as the last [RESS_IPC_FREE] line of the crashing thread. */
    private static void logIpcFree(IpcCopyRequest req, long peerPool, long peerDevPtr,
                                   String outcome) {
        LOG.info(String.format(
            "[RESS_IPC_FREE] path=ingest app=%s exec=%s shuffle=%d map=%d batch=%d attempt=%d "
                + "pool=0x%x ptr=0x%x outcome=%s",
            req.appId, req.execId, req.shuffleId, req.mapId, req.batchIndex, req.attemptId,
            peerPool, peerDevPtr, outcome));
    }

    /** Sent when a batch's {@link IpcCopyAck} missed the durable-commit deadline. The ack waits
     *  for the ingest slot to finish, so no server thread touches the pointer again. */
    public void handleIpcRelease(IpcReleaseRequest req, RpcResponseCallback callback) {
        outstanding.release(req.appId, req.execId, req.shuffleId, req.mapId, req.batchIndex,
            req.attemptId, ack -> {
                try {
                    callback.onSuccess(ack.encode());
                } catch (Throwable t) {
                    LOG.warning("[RESS] failed to ack " + req + ": " + t);
                }
            });
    }

    /** Queued or running IPC ingests keyed by batch. The ingest thread must {@link Slot#claim()}
     *  before touching the pointer; {@link #release} cancels the slot and defers its ack until
     *  {@link Slot#finish()}, so the producer can close the source buffer on ack. */
    static final class OutstandingIngests {

        /** One queued-or-running ingest. */
        static final class Slot {
            private final AtomicBoolean cancelled = new AtomicBoolean(false);
            private final AtomicBoolean claimed = new AtomicBoolean(false);
            private final CompletableFuture<Boolean> done = new CompletableFuture<>();
            private final Runnable onFinish;

            Slot(Runnable onFinish) {
                this.onFinish = onFinish;
            }

            /** Called by the ingest thread before reading the exported pointer. Returns false
             *  if a release already cancelled this slot; the pointer must not be read then. */
            boolean claim() {
                if (cancelled.get()) {
                    return false;
                }
                claimed.set(true);
                // Re-check: a release between the test and the set would otherwise be lost.
                return !cancelled.get();
            }

            boolean isCancelled() {
                return cancelled.get();
            }

            /** Called by the ingest thread when it will no longer read the pointer. */
            void finish() {
                onFinish.run();
                done.complete(cancelled.get() && !claimed.get());
            }
        }

        private final Map<String, Slot> slots = new ConcurrentHashMap<>();

        private static String key(String appId, String execId, int shuffleId, long mapId,
                int batchIndex, long attemptId) {
            return appId + '/' + execId + '/' + shuffleId + '/' + mapId + '/' + batchIndex
                + '/' + attemptId;
        }

        /** Register an ingest that is about to be queued. */
        Slot begin(String appId, String execId, int shuffleId, long mapId, int batchIndex,
                long attemptId) {
            String k = key(appId, execId, shuffleId, mapId, batchIndex, attemptId);
            Slot slot = new Slot(() -> slots.remove(k));
            slots.put(k, slot);
            return slot;
        }

        /** Cancel use of one batch's pointer; ack once no thread will read it. Unknown
         *  batches ack inline. */
        void release(String appId, String execId, int shuffleId, long mapId, int batchIndex,
                long attemptId, java.util.function.Consumer<IpcReleaseAck> ack) {
            Slot slot = slots.get(key(appId, execId, shuffleId, mapId, batchIndex, attemptId));
            if (slot == null) {
                ack.accept(new IpcReleaseAck(shuffleId, mapId, batchIndex, false));
                return;
            }
            slot.cancelled.set(true);
            slot.done.whenComplete((wasCancelled, err) ->
                ack.accept(new IpcReleaseAck(shuffleId, mapId, batchIndex,
                    err == null && Boolean.TRUE.equals(wasCancelled))));
        }

        /** Outstanding ingest count; for logging and tests. */
        int size() {
            return slots.size();
        }
    }
}
