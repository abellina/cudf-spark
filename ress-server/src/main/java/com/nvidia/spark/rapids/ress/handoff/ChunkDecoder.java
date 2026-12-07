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

package com.nvidia.spark.rapids.ress.handoff;

import ai.rapids.cudf.HostMemoryBuffer;
import java.io.IOException;

/**
 * The reduce-side handoff decode contract. Implementations pull compressed
 * per-partition blocks, decompress them, and lay the result out in a single
 * pinned host buffer in the {@code KudoGpuSerializer.assembleFromDeviceRaw}-
 * compatible layout (kudo partitions followed by an offsets table), returning
 * one {@link DecodedChunk} per decoded chunk.
 *
 * <p>Implementations: {@link DirectWireDecoder} (the single-source decode
 * engine) and {@link MultiSourceStreamDecoder} (the multi-source pump that
 * multiplexes several sources and delegates per-source decode to a
 * {@code DirectWireDecoder}). Construct a multi-source decoder via
 * {@link MultiSourceStreamDecoder#open}.
 */
interface ChunkDecoder extends AutoCloseable {
    boolean hasNext() throws IOException;
    DecodedChunk nextChunk() throws IOException;
    @Override
    void close();

    /**
     * DecodedChunk of a decode: handoff host buffer + layout metadata. The host
     * buffer is usually pinned but can be pageable when the pinned pool is full.
     * Caller owns the buffer and must release it exactly once via the batch
     * lifecycle.
     */
    final class DecodedChunk {
        final HostMemoryBuffer pinned;
        /** Total pinned bytes written = dataLen + offsetsLen. */
        final long totalBytes;
        /** Bytes in the kudo partition data section, including inter-partition padding. */
        final long dataLen;
        /** Bytes of offsets table = 8 * (numBlocks + 1). */
        final long offsetsLen;
        /** Number of kudo partitions concatenated in the data section. */
        final int blockCount;
        /** True when {@link #pinned} came from the pageable fallback, not the pinned pool. */
        final boolean pageable;
        DecodedChunk(HostMemoryBuffer pinned, long totalBytes, long dataLen,
               long offsetsLen, int blockCount, boolean pageable) {
            this.pinned = pinned;
            this.pageable = pageable;
            this.totalBytes = totalBytes;
            this.dataLen = dataLen;
            this.offsetsLen = offsetsLen;
            this.blockCount = blockCount;
        }
    }
}
