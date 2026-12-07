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

/** RESS -> reducer marker that a handoff stream has no more chunks. */
public final class StreamEnded {
    public static final byte TYPE_ID = (byte) 32;

    public final long streamId;

    public StreamEnded(long streamId) {
        this.streamId = streamId;
    }

    public ByteBuffer encode() {
        ByteBuffer buf = ByteBuffer.allocate(1 + 8);
        buf.put(TYPE_ID);
        buf.putLong(streamId);
        buf.flip();
        return buf;
    }

    public static StreamEnded decode(ByteBuffer buf) {
        buf.get(); // type
        return new StreamEnded(buf.getLong());
    }
}
