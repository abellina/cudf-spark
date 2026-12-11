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

import com.nvidia.spark.rapids.ress.rpc.*;

import ai.rapids.cudf.Cuda;
import com.nvidia.spark.rapids.jni.IpcMemUtils;

import org.apache.spark.network.TransportContext;
import org.apache.spark.network.client.RpcResponseCallback;
import org.apache.spark.network.client.TransportClient;
import org.apache.spark.network.client.TransportClientBootstrap;
import org.apache.spark.network.client.TransportClientFactory;
import org.apache.spark.network.crypto.AuthClientBootstrap;
import org.apache.spark.network.sasl.SecretKeyHolder;
import org.apache.spark.network.server.NoOpRpcHandler;
import org.apache.spark.network.shuffle.protocol.RemoveBlocks;
import org.apache.spark.network.util.MapConfigProvider;
import org.apache.spark.network.util.TransportConf;

import java.io.Closeable;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.TimeoutException;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.function.Function;
import java.util.logging.Level;
import java.util.logging.Logger;

/**
 * Executor-side RESS client for the IPC mempool plane. Returned futures complete on the Netty
 * IO thread. Thread-safe: writer threads share one TransportClient via the synchronized
 * getOrCreateConnection().
 */
public class RessClient implements Closeable {

    private static final Logger LOG = Logger.getLogger(RessClient.class.getName());

    private final String appId;
    private final String execId;
    private final String ressHost;
    private final int    ressPort;
    private final TransportClientFactory clientFactory;
    private final RessBlockHandler directHandler;
    private volatile TransportClient connection;

    private final AtomicBoolean closed = new AtomicBoolean(false);

    /** Durable-commit barrier deadline, resolved once from {@link RessConf}. */
    private final long durableCommitTimeoutMs;

    public RessClient(String ressHost, int ressPort, String appId, String execId,
            Map<String, String> conf) {
        this(ressHost, ressPort, appId, execId, conf, null);
    }

    /**
     * @param secretHolder the app's secret (the executor's SecurityManager) when
     *     {@code spark.authenticate} is on, else null. Each connection then authenticates as
     *     {@code appId} before its first request, as Spark's shuffle client does.
     */
    public RessClient(String ressHost, int ressPort, String appId, String execId,
            Map<String, String> conf, SecretKeyHolder secretHolder) {
        this.appId = appId;
        this.execId = execId;
        this.ressHost = ressHost;
        this.ressPort = ressPort;
        this.durableCommitTimeoutMs = new RessConf(conf).durableCommitTimeoutMs();

        TransportConf transportConf =
            new TransportConf("shuffle", new MapConfigProvider(conf));
        TransportContext context =
            new TransportContext(transportConf, new NoOpRpcHandler(), true);
        List<TransportClientBootstrap> bootstraps = new ArrayList<>();
        if (secretHolder != null) {
            bootstraps.add(new AuthClientBootstrap(transportConf, appId, secretHolder));
        }
        this.clientFactory = context.createClientFactory(bootstraps);
        this.directHandler = null;
    }

    public RessClient(RessBlockHandler directHandler, String appId, String execId,
            Map<String, String> conf) {
        if (directHandler == null) {
            throw new IllegalArgumentException("directHandler must be non-null");
        }
        this.appId = appId;
        this.execId = execId;
        this.ressHost = "local-direct";
        this.ressPort = -1;
        this.clientFactory = null;
        this.directHandler = directHandler;
        this.durableCommitTimeoutMs = new RessConf(conf).durableCommitTimeoutMs();
    }

    /** End-of-map-task durable-commit barrier deadline (ms, 0 disables): the writer waits for every
     *  outstanding IPC handoff ack before reporting MapStatus success. */
    public long durableCommitTimeoutMs() {
        return durableCommitTimeoutMs;
    }

    public String appId() {
        return appId;
    }

    public String execId() {
        return execId;
    }

    public boolean requiresIpcPoolBootstrap() {
        return directHandler == null;
    }

    /** Delete RESS data for (shuffleId, mapId) pairs on this NM; for {@code unregisterShuffle}. */
    public void removeBlocks(int shuffleId, long[] mapIds)
            throws IOException, InterruptedException {
        if (closed.get()) throw new IllegalStateException("RessClient is closed");
        if (mapIds == null || mapIds.length == 0) return;
        String[] blockIds = new String[mapIds.length];
        for (int i = 0; i < mapIds.length; i++) {
            blockIds[i] = "shuffle_" + shuffleId + "_" + mapIds[i] + "_0";
        }
        RemoveBlocks msg = new RemoveBlocks(appId, execId, blockIds);
        RpcResponseCallback logFailure = new RpcResponseCallback() {
            @Override public void onSuccess(ByteBuffer response) { }
            @Override public void onFailure(Throwable e) {
                LOG.log(Level.WARNING, String.format(
                    "[RESS-client] RemoveBlocks failed app=%s exec=%s shuffle=%d blocks=%d; "
                        + "RESS keeps that output until app removal",
                    appId, execId, shuffleId, blockIds.length), e);
            }
        };
        if (directHandler != null) {
            directHandler.directRemoveBlocks(msg, logFailure);
            return;
        }
        TransportClient c = getOrCreateConnection();
        // Fire-and-forget: a sync wait would block Spark's dispatcher thread while the NM is busy.
        c.sendRpc(msg.toByteBuffer(), logFailure);
    }

    /** Delete every map output the local RESS holds for a shuffle. */
    public void removeShuffle(int shuffleId)
            throws IOException, InterruptedException {
        removeBlocks(shuffleId, new long[] {-1L});
    }

    /** Bootstrap the mempool IPC channel: RESS binds an AF_UNIX receiver at {@code socketPath} and
     *  acks; the executor then sends the pool fd via SCM_RIGHTS. */
    public CompletableFuture<OpenIpcPoolAck> openIpcPool(
            String socketPath, int cudaDeviceId)
            throws IOException, InterruptedException {
        if (closed.get()) throw new IllegalStateException("RessClient is closed");
        CompletableFuture<OpenIpcPoolAck> future = new CompletableFuture<>();
        if (directHandler != null) {
            future.complete(new OpenIpcPoolAck());
            return future;
        }
        TransportClient c = getOrCreateConnection();
        // YARN sets CONTAINER_ID for every container; the NM destroys this executor's imported
        // pool when that container stops.
        OpenIpcPoolRequest req = new OpenIpcPoolRequest(appId, execId, socketPath, cudaDeviceId,
            System.getenv("CONTAINER_ID"));
        c.sendRpc(req.encode(), replyTo(future, OpenIpcPoolAck::decode));
        return future;
    }

    /** Ask RESS to stop using one batch's exported device pointer; sent when its {@link IpcCopyAck}
     *  missed the durable-commit deadline. The future completes once no server thread will read the
     *  pointer, so the caller may close the buffer then; it completes exceptionally if the request
     *  could not be sent (the server cannot reach the pointer either). */
    public CompletableFuture<IpcReleaseAck> releaseIpc(int shuffleId,
            long mapId, int batchIndex, long attemptId) {
        CompletableFuture<IpcReleaseAck> future = new CompletableFuture<>();
        if (closed.get()) {
            future.complete(new IpcReleaseAck(shuffleId, mapId, batchIndex, false));
            return future;
        }
        try {
            rpc(new IpcReleaseRequest(appId, execId, shuffleId, mapId, batchIndex, attemptId)
                .encode(), replyTo(future, IpcReleaseAck::decode));
        } catch (Throwable t) {
            future.completeExceptionally(t);
        }
        return future;
    }

    /** Per-batch IPC copy: export {@code devicePtr} and send the export data and offsets; RESS
     *  imports, copies D2H, frees and acks. {@code isFinalBatch=true} records this batch as the
     *  map's last; the map seals once every batch is compressed. {@code hasRows} (nullable)
     *  marks the partitions that have rows; the server neither stores nor serves the others.
     *  @throws IllegalArgumentException if {@code totalBytes <= 0} or {@code devicePtr == 0} */
    public CompletableFuture<IpcCopyAck> writeBatch(
            int shuffleId, long mapId, long attemptId,
            int batchIndex, boolean isFinalBatch, long totalBytes,
            long devicePtr, long[] partitionByteOffsets, boolean[] hasRows)
            throws IOException, InterruptedException {
        if (closed.get()) throw new IllegalStateException("RessClient is closed");
        if (totalBytes <= 0L) {
            throw new IllegalArgumentException("totalBytes must be positive, got " + totalBytes);
        }
        if (devicePtr == 0L) {
            throw new IllegalArgumentException("devicePtr must be non-zero");
        }
        // The batch was produced on this thread's PTDS stream; sync it before RESS reads.
        if (directHandler != null) {
            Cuda.DEFAULT_STREAM.sync();
            IpcCopyRequest req = new IpcCopyRequest(appId, execId,
                shuffleId, mapId, attemptId, batchIndex, isFinalBatch, totalBytes,
                new byte[0], partitionByteOffsets, hasRows);
            CompletableFuture<IpcCopyAck> future = new CompletableFuture<>();
            directHandler.directIpcCopy(req, devicePtr, Cuda.getDevice(), ackCallback(future));
            return future;
        }
        byte[] exportData = Cuda.memPoolExportPointer(devicePtr);
        Cuda.DEFAULT_STREAM.sync();
        // Diagnostic only; localPoolReservation() costs four CUDA calls.
        if (LOG.isLoggable(Level.FINE)) {
            // Identifiers match the server's ok/failure line for the same copy.
            LOG.fine(String.format(
                "[RESS] ipcExport app=%s exec=%s shuffle=%d map=%d batch=%d attempt=%d "
                    + "size=%d src=0x%x %s",
                appId, execId, shuffleId, mapId, batchIndex, attemptId,
                totalBytes, devicePtr, localPoolReservation()));
        }
        return send(new IpcCopyRequest(appId, execId,
            shuffleId, mapId, attemptId, batchIndex, isFinalBatch, totalBytes,
            exportData, partitionByteOffsets, hasRows));
    }

    /** Seal the map when no batch carried {@code isFinalBatch=true}: its output is batches
     *  0..numBatches-1 (numBatches may be 0). Sends no data. */
    public CompletableFuture<IpcCopyAck> sealMap(
            int shuffleId, long mapId, long attemptId, int numBatches, int numPartitions)
            throws IOException, InterruptedException {
        if (closed.get()) throw new IllegalStateException("RessClient is closed");
        CompletableFuture<IpcCopyAck> future = new CompletableFuture<>();
        rpc(new SealMapRequest(appId, execId, shuffleId, mapId, attemptId, numBatches,
            numPartitions).encode(), ackCallback(future));
        return future;
    }

    private CompletableFuture<IpcCopyAck> send(IpcCopyRequest req)
            throws IOException, InterruptedException {
        TransportClient c = getOrCreateConnection();
        CompletableFuture<IpcCopyAck> future = new CompletableFuture<>();
        c.sendRpc(req.encode(), ackCallback(future));
        return future;
    }

    private static RpcResponseCallback ackCallback(CompletableFuture<IpcCopyAck> future) {
        return replyTo(future, IpcCopyAck::decode);
    }

    /** Send {@code msg} to RESS (in process in local mode) and route the reply to {@code cb}. */
    private void rpc(ByteBuffer msg, RpcResponseCallback cb)
            throws IOException, InterruptedException {
        if (directHandler != null) {
            directHandler.receive(null, msg, cb);
        } else {
            getOrCreateConnection().sendRpc(msg, cb);
        }
    }

    /** Callback completing {@code future} with the decoded reply, or failing it. */
    private static <T> RpcResponseCallback replyTo(
            CompletableFuture<T> future, Function<ByteBuffer, T> decode) {
        return new RpcResponseCallback() {
            @Override public void onSuccess(ByteBuffer response) {
                try { future.complete(decode.apply(response.slice())); }
                catch (Exception e) { future.completeExceptionally(e); }
            }
            @Override public void onFailure(Throwable e) { future.completeExceptionally(e); }
        };
    }

    public CompletableFuture<BatchReady> fetchAndDecode(
            String appId, String execId, int shuffleId,
            long[] mapIds, int[][] reduceIds, boolean batchFetchEnabled,
            long targetBatchBytes, int maxConcurrent,
            long taskAttemptId,
            String[] sourceHosts, int[] sourcePorts)
            throws IOException, InterruptedException {
        if (closed.get()) throw new IllegalStateException("RessClient is closed");
        CompletableFuture<BatchReady> future = new CompletableFuture<>();
        FetchAndDecodeRequest req = new FetchAndDecodeRequest(
            appId, execId, shuffleId, mapIds, reduceIds,
            batchFetchEnabled, targetBatchBytes, maxConcurrent,
            taskAttemptId, sourceHosts, sourcePorts);
        if (directHandler != null) {
            directHandler.directFetchAndDecode(req, new RpcResponseCallback() {
                @Override public void onSuccess(ByteBuffer response) {
                    try { future.complete(BatchReady.decode(response.slice())); }
                    catch (Exception e) { future.completeExceptionally(e); }
                }
                @Override public void onFailure(Throwable e) { future.completeExceptionally(e); }
            });
            return future;
        }
        TransportClient c = getOrCreateConnection();
        c.sendRpc(req.encode(), new RpcResponseCallback() {
            @Override public void onSuccess(ByteBuffer response) {
                try { future.complete(BatchReady.decode(response.slice())); }
                catch (Exception e) { future.completeExceptionally(e); }
            }
            @Override public void onFailure(Throwable e) { future.completeExceptionally(e); }
        });
        return future;
    }

    /**
     * Fetch-handoff phase 2: hand over the device buffer for RESS to fill.
     * This method exports {@code baseDevicePtr} with {@code cudaMemPoolExportPointer}
     * and sends the resulting {@code cudaMemPoolPtrExportData}. RESS imports the
     * pointer (via the IPC pool previously shared via
     * {@link #openIpcPool}) and H2D's the pinned batch into it at
     * {@code destOffset} past the imported base.
     *
     * <p>{@code baseDevicePtr} MUST be the base address of a pool allocation:
     * cudaMemPoolExportPointer rejects an interior pointer with
     * cudaErrorInvalidValue. Callers staging several batches into one arena pass
     * the arena base here and the running offset in {@code destOffset}.
     */
    public CompletableFuture<BatchDelivered> acceptInto(
            String appId, String execId, long streamId, long batchId,
            long deviceCapacity, long baseDevicePtr, long destOffset)
            throws IOException, InterruptedException {
        if (closed.get()) throw new IllegalStateException("RessClient is closed");
        CompletableFuture<BatchDelivered> future = new CompletableFuture<>();
        if (directHandler != null) {
            validateDirectDevicePointer(baseDevicePtr + destOffset, deviceCapacity);
            // In-process: no export/import, so resolve the offset here and keep the
            // request's destOffset zero for the direct handler.
            AcceptIntoRequest req = new AcceptIntoRequest(
                streamId, batchId, appId, execId, deviceCapacity, 0L, new byte[0]);
            directHandler.directAcceptInto(req, baseDevicePtr + destOffset, Cuda.getDevice(),
                    new RpcResponseCallback() {
                @Override public void onSuccess(ByteBuffer response) {
                    try { future.complete(BatchDelivered.decode(response.slice())); }
                    catch (Exception e) { future.completeExceptionally(e); }
                }
                @Override public void onFailure(Throwable e) { future.completeExceptionally(e); }
            });
            return future;
        }
        byte[] exportData = exportDevicePointer(baseDevicePtr, deviceCapacity);
        TransportClient c = getOrCreateConnection();
        AcceptIntoRequest req = new AcceptIntoRequest(
            streamId, batchId, appId, execId, deviceCapacity, destOffset, exportData);
        c.sendRpc(req.encode(), new RpcResponseCallback() {
            @Override public void onSuccess(ByteBuffer response) {
                try { future.complete(BatchDelivered.decode(response.slice())); }
                catch (Exception e) { future.completeExceptionally(e); }
            }
            @Override public void onFailure(Throwable e) { future.completeExceptionally(e); }
        });
        return future;
    }

    /** Fetch the next decoded chunk for an opened handoff stream. Returns null
     *  when the server replies StreamEnded. */
    public CompletableFuture<BatchReady> fetchNextChunk(long streamId)
            throws IOException, InterruptedException {
        if (closed.get()) throw new IllegalStateException("RessClient is closed");
        CompletableFuture<BatchReady> future = new CompletableFuture<>();
        FetchNextChunk req = new FetchNextChunk(streamId);
        if (directHandler != null) {
            directHandler.directFetchNextChunk(req, new RpcResponseCallback() {
                @Override public void onSuccess(ByteBuffer response) {
                    try {
                        byte typeId = response.get(response.position());
                        if (typeId == BatchReady.TYPE_ID) {
                            future.complete(BatchReady.decode(response.slice()));
                        } else if (typeId == StreamEnded.TYPE_ID) {
                            StreamEnded.decode(response.slice());
                            future.complete(null);
                        } else {
                            future.completeExceptionally(new IllegalArgumentException(
                                "Unexpected FetchNextChunk response type: " + typeId));
                        }
                    } catch (Exception e) {
                        future.completeExceptionally(e);
                    }
                }
                @Override public void onFailure(Throwable e) { future.completeExceptionally(e); }
            });
            return future;
        }
        TransportClient c = getOrCreateConnection();
        c.sendRpc(req.encode(), new RpcResponseCallback() {
            @Override public void onSuccess(ByteBuffer response) {
                try {
                    byte typeId = response.get(response.position());
                    if (typeId == BatchReady.TYPE_ID) {
                        future.complete(BatchReady.decode(response.slice()));
                    } else if (typeId == StreamEnded.TYPE_ID) {
                        StreamEnded.decode(response.slice());
                        future.complete(null);
                    } else {
                        future.completeExceptionally(new IllegalArgumentException(
                            "Unexpected FetchNextChunk response type: " + typeId));
                    }
                } catch (Exception e) {
                    future.completeExceptionally(e);
                }
            }
            @Override public void onFailure(Throwable e) { future.completeExceptionally(e); }
        });
        return future;
    }

    /** Tell RESS to drop an in-flight batch (e.g. local GPU allocation failed,
     *  task aborted). Fire-and-forget. */
    public void abortBatch(long streamId, long batchId) {
        if (closed.get()) return;
        try {
            BatchAbort req = new BatchAbort(streamId, batchId);
            if (directHandler != null) {
                directHandler.directBatchAbort(req, new RpcResponseCallback() {
                    @Override public void onSuccess(ByteBuffer response) {}
                    @Override public void onFailure(Throwable e) {}
                });
                return;
            }
            TransportClient c = getOrCreateConnection();
            c.sendRpc(req.encode(), new RpcResponseCallback() {
                @Override public void onSuccess(ByteBuffer response) {}
                @Override public void onFailure(Throwable e) {}
            });
        } catch (Throwable ignored) {
            // best-effort cleanup, swallow
        }
    }

    @Override
    public void close() {
        if (!closed.compareAndSet(false, true)) return;
        TransportClient c = connection;
        if (c != null) c.close();
        if (clientFactory != null) clientFactory.close();
    }

    private synchronized TransportClient getOrCreateConnection() throws IOException, InterruptedException {
        if (directHandler != null) {
            throw new IllegalStateException("local-direct RessClient has no TransportClient");
        }
        if (connection == null || !connection.isActive()) {
            if (connection != null) {
                try { connection.close(); } catch (Exception ignored) {}
            }
            connection = clientFactory.createClient(ressHost, ressPort);
            LOG.info(String.format("[RESS-client] connected to %s:%d", ressHost, ressPort));
        }
        return connection;
    }

    /** Reservation of the locally owned RMM async-ipc pool; only observable on the owning side
     *  because cudaMemPoolGetAttribute fails on an imported pool handle. */
    private static String localPoolReservation() {
        try {
            long h = RessRmmPool.exportablePoolHandle();
            if (h == 0L) {
                return "poolResCur=n/a poolResHigh=n/a poolUsedCur=n/a poolUsedHigh=n/a";
            }
            return String.format("poolResCur=%d poolResHigh=%d poolUsedCur=%d poolUsedHigh=%d",
                IpcMemUtils.getMemPoolAttribute(h, IpcMemUtils.MEM_POOL_ATTR_RESERVED_MEM_CURRENT),
                IpcMemUtils.getMemPoolAttribute(h, IpcMemUtils.MEM_POOL_ATTR_RESERVED_MEM_HIGH),
                IpcMemUtils.getMemPoolAttribute(h, IpcMemUtils.MEM_POOL_ATTR_USED_MEM_CURRENT),
                IpcMemUtils.getMemPoolAttribute(h, IpcMemUtils.MEM_POOL_ATTR_USED_MEM_HIGH));
        } catch (Throwable t) {
            return "poolResCur=err poolResHigh=err poolUsedCur=err poolUsedHigh=err";
        }
    }

    private static byte[] exportDevicePointer(long devicePtr, long byteCount) {
        if (byteCount <= 0L) {
            return new byte[0];
        }
        if (devicePtr == 0L) {
            throw new IllegalArgumentException("devicePtr must be non-zero when byteCount > 0");
        }
        byte[] exportData = Cuda.memPoolExportPointer(devicePtr);
        // Device-wide sync: the buffer's producing work may be on another thread's per-thread
        // stream, and the server must not read the pointer before that work completes.
        Cuda.deviceSynchronize();
        return exportData;
    }

    private static void validateDirectDevicePointer(long devicePtr, long byteCount) {
        if (byteCount <= 0L) {
            return;
        }
        if (devicePtr == 0L) {
            throw new IllegalArgumentException("devicePtr must be non-zero when byteCount > 0");
        }
        // In local mode there is no export/import round trip, but the server-side copy must
        // not race preceding work on the default stream.
        Cuda.DEFAULT_STREAM.sync();
    }
}
