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

import com.nvidia.spark.rapids.ress.metrics.RessNvtx;
import com.nvidia.spark.rapids.ress.serve.RessChunkFetchHandler;
import com.nvidia.spark.rapids.ress.serve.RessStreamRequestHandler;

import io.netty.channel.ChannelHandler;
import io.netty.channel.ChannelPipeline;
import io.netty.channel.socket.SocketChannel;

import org.apache.spark.network.TransportContext;
import org.apache.spark.network.client.TransportClient;
import org.apache.spark.network.server.ChunkFetchRequestHandler;
import org.apache.spark.network.server.RpcHandler;
import org.apache.spark.network.server.StreamManager;
import org.apache.spark.network.server.TransportChannelHandler;
import org.apache.spark.network.util.TransportConf;

import java.lang.invoke.MethodHandle;
import java.lang.invoke.MethodHandles;
import java.lang.invoke.MethodType;
import java.util.logging.Logger;

/**
 * TransportContext that replaces Spark's synchronous {@link ChunkFetchRequestHandler} with the
 * async {@link RessChunkFetchHandler}, which never blocks the event loop, and adds
 * {@link RessStreamRequestHandler}.
 *
 * <p>Requires {@code chunkFetchHandlerThreadsPercent > 0} (set by {@code RessShuffleService})
 * so Spark installs "chunkFetchHandler". The original handler is passed in as the fallback
 * for streams not in {@link RessAsyncStreamRegistry}. Netty's {@code replace()} keeps the
 * EventExecutorGroup binding.
 */
public class RessTransportContext extends TransportContext {

    private static final Logger LOG = Logger.getLogger(RessTransportContext.class.getName());

    private final RessNvtx nvtx;
    private final StreamManager streamManager;

    public RessTransportContext(TransportConf conf, RpcHandler rpcHandler,
                                boolean closeIdleConnections, RessNvtx nvtx) {
        super(conf, rpcHandler, closeIdleConnections, false);
        this.nvtx = nvtx;
        this.streamManager = rpcHandler.getStreamManager();
    }

    /**
     * Called by some Spark builds' TransportServer. Deliberately has no @Override: the
     * build-time Spark network jar may not declare this method.
     */
    public TransportChannelHandler initializeServerPipeline(SocketChannel channel,
                                                            RpcHandler channelRpcHandler) {
        TransportChannelHandler ch = initializeBaseServerPipeline(channel, channelRpcHandler);
        installAsyncChunkFetchHandler(channel.pipeline(), ch.getClient());
        installStreamRequestHandler(channel.pipeline());
        return ch;
    }

    public TransportChannelHandler initializePipeline(SocketChannel channel,
                                                      RpcHandler channelRpcHandler) {
        return initializeServerPipeline(channel, channelRpcHandler);
    }

    private TransportChannelHandler initializeBaseServerPipeline(SocketChannel channel,
                                                                RpcHandler channelRpcHandler) {
        NoSuchMethodException serverMissing = null;
        try {
            return invokeTransportContext(
                "initializeServerPipeline",
                MethodType.methodType(TransportChannelHandler.class, SocketChannel.class,
                    RpcHandler.class),
                channel, channelRpcHandler);
        } catch (NoSuchMethodException e) {
            serverMissing = e;
        }

        try {
            return invokeTransportContext(
                "initializePipeline",
                MethodType.methodType(TransportChannelHandler.class, SocketChannel.class,
                    RpcHandler.class),
                channel, channelRpcHandler);
        } catch (NoSuchMethodException e) {
            serverMissing.addSuppressed(e);
            throw new IllegalStateException("No compatible Spark TransportContext server pipeline API",
                serverMissing);
        }
    }

    private TransportChannelHandler invokeTransportContext(String methodName, MethodType methodType,
                                                          Object... args)
            throws NoSuchMethodException {
        try {
            MethodHandle method = MethodHandles.lookup().findSpecial(
                TransportContext.class, methodName, methodType, RessTransportContext.class);
            return (TransportChannelHandler) method.bindTo(this).invokeWithArguments(args);
        } catch (NoSuchMethodException e) {
            throw e;
        } catch (RuntimeException | Error e) {
            throw e;
        } catch (Throwable t) {
            throw new IllegalStateException("Spark TransportContext." + methodName + " failed", t);
        }
    }

    /**
     * Handle StreamRequests (used above spark.network.maxRemoteBlockSizeFetchToMem) for RESS
     * chunks not produced yet, without parking the event loop. Spark dispatches them inline via
     * the synchronous StreamManager.openStream, which RessStreamManager uses for produced chunks.
     */
    private static void installStreamRequestHandler(ChannelPipeline pipeline) {
        if (pipeline.get(RessStreamRequestHandler.HANDLER_NAME) != null) {
            return;
        }
        String before = pipeline.get("handler") != null ? "handler" : null;
        if (before == null) {
            LOG.warning("[RESS] no \"handler\" in the pipeline; StreamRequests for chunks that are "
                + "not yet produced will fail as \"Stream not found\"");
            return;
        }
        pipeline.addBefore(before, RessStreamRequestHandler.HANDLER_NAME,
            new RessStreamRequestHandler());
        LOG.info("[RESS] installed RessStreamRequestHandler — fetch-to-disk StreamRequests served");
    }

    /** Replace Spark's "chunkFetchHandler" with the async wrapper; throws if it is missing. */
    private void installAsyncChunkFetchHandler(ChannelPipeline pipeline, TransportClient client) {
        ChannelHandler existing = pipeline.get("chunkFetchHandler");
        if (!(existing instanceof ChunkFetchRequestHandler)) {
            // RessShuffleService.start requires chunkFetchHandlerThreadsPercent > 0, so Spark
            // always installs one; anything else means the pipeline changed under us.
            throw new IllegalStateException("[RESS] expected Spark's ChunkFetchRequestHandler as "
                + "\"chunkFetchHandler\", found "
                + (existing == null ? "none" : existing.getClass().getName()));
        }
        ChunkFetchRequestHandler fallback = (ChunkFetchRequestHandler) existing;
        pipeline.replace("chunkFetchHandler", "ressChunkFetchHandler",
            new RessChunkFetchHandler(fallback, nvtx, client, streamManager));
        LOG.info("[RESS] swapped Spark's ChunkFetchRequestHandler for "
            + "RessChunkFetchHandler — async push path active");
    }
}
