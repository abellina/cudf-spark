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

package com.nvidia.spark.rapids.ress.serve;

import com.nvidia.spark.rapids.ress.memory.MultiTierManagedBuffer;
import java.util.concurrent.CompletableFuture;
import java.util.logging.Logger;
import org.apache.commons.lang3.tuple.Pair;
import org.apache.spark.network.buffer.ManagedBuffer;
import org.apache.spark.network.server.OneForOneStreamManager;

/**
 * Stream manager that answers Spark's fetch-to-disk StreamRequests (fetches above
 * {@code spark.network.maxRemoteBlockSizeFetchToMem}) for RESS async chunks, which live in
 * {@link RessAsyncStreamRegistry} rather than {@link OneForOneStreamManager}.
 *
 * <p>{@code openStream} runs synchronously on the Netty event loop, so only chunks whose future
 * has already completed are served here; it never blocks. Not-yet-ready chunks are handled by
 * {@link RessStreamRequestHandler} earlier in the pipeline (returning null here would fail the
 * fetch as "not found"). {@code streamSent} does the {@link RessAsyncStreamRegistry#chunkServed}
 * accounting, as {@link RessChunkFetchHandler} does after its own write.
 */
public final class RessStreamManager extends OneForOneStreamManager {

    private static final Logger LOG = Logger.getLogger(RessStreamManager.class.getName());

    /** Decode Spark's "<streamId>_<chunkIndex>" id, or null when it is not that shape. */
    static Pair<Long, Integer> parseOrNull(String streamChunkId) {
        try {
            return OneForOneStreamManager.parseStreamChunkId(streamChunkId);
        } catch (RuntimeException | AssertionError e) {
            // parseStreamChunkId validates with `assert`: an AssertionError under -ea, a
            // NumberFormatException otherwise. Catch both so behavior does not depend on -ea.
            return null;
        }
    }

    /**
     * A RESS chunk ready to send now: its future completed normally and it claimed cleanly for a
     * Netty write. Returns null if not ours or not ready.
     */
    static ManagedBuffer readyBufferOrNull(long streamId, int chunkIndex) {
        CompletableFuture<ManagedBuffer> cf = RessAsyncStreamRegistry.get(streamId, chunkIndex);
        if (cf == null || !cf.isDone() || cf.isCompletedExceptionally()) {
            return null;
        }
        ManagedBuffer buf = cf.getNow(null);
        if (buf == null) {
            return null;
        }
        // A concurrent sweep or channelClosed may have released it; writing would send freed memory.
        if (buf instanceof MultiTierManagedBuffer
                && !((MultiTierManagedBuffer) buf).claimForNettyWrite()) {
            RessAsyncStreamRegistry.chunkServed(streamId);
            return null;
        }
        return buf;
    }

    /** True when {@code parsed} names a chunk of a RESS async stream; any other stream (an
     *  unparsable id, or a registerLazyStream stream) is owned by the base class. */
    private static boolean isRessChunk(Pair<Long, Integer> parsed) {
        return parsed != null && RessAsyncStreamRegistry.get(parsed.getLeft(), parsed.getRight()) != null;
    }

    @Override
    public ManagedBuffer openStream(String streamChunkId) {
        Pair<Long, Integer> parsed = parseOrNull(streamChunkId);
        if (!isRessChunk(parsed)) {
            return super.openStream(streamChunkId);
        }
        long streamId = parsed.getLeft();
        int chunkIndex = parsed.getRight();

        ManagedBuffer buf = readyBufferOrNull(streamId, chunkIndex);
        if (buf != null) {
            return buf;
        }

        // Not ready: RessStreamRequestHandler should have intercepted this, so it is not
        // installed. Report instead of blocking the event loop.
        LOG.warning(String.format(
            "[RESS] StreamRequest for stream=%d chunk=%d arrived at openStream before its future "
                + "completed, so it will fail as \"not found\". RessStreamRequestHandler is not "
                + "installed on this pipeline.", streamId, chunkIndex));
        return null;
    }

    @Override
    public void streamBeingSent(String streamChunkId) {
        if (!isRessChunk(parseOrNull(streamChunkId))) {
            super.streamBeingSent(streamChunkId);
        }
        // RESS streams are accounted by RessAsyncStreamRegistry; nothing to do for ours.
    }

    @Override
    public void streamSent(String streamChunkId) {
        Pair<Long, Integer> parsed = parseOrNull(streamChunkId);
        if (!isRessChunk(parsed)) {
            super.streamSent(streamChunkId);
            return;
        }
        // Write completed; same accounting as RessChunkFetchHandler.
        RessAsyncStreamRegistry.chunkServed(parsed.getLeft());
    }
}
