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

/** RESS -> reducer completion/failed status for one accepted handoff batch (scaffold). */
public final class BatchDelivered {
    public static final byte TYPE_ID = (byte) 29;

    public enum Status {
        OK(0),
        DECODE_ERROR(1),
        H2D_ERROR(2),
        ABANDONED(3),
        NOT_IMPLEMENTED(4);

        public final int code;
        Status(int code) { this.code = code; }
        public static Status fromCode(int code) {
            for (Status s : values()) if (s.code == code) return s;
            return H2D_ERROR;
        }
    }

    public final long batchId;
    public final Status status;
    public final String errorMessage;

    public BatchDelivered(long batchId, Status status, String errorMessage) {
        this.batchId = batchId;
        this.status = status;
        this.errorMessage = errorMessage == null ? "" : errorMessage;
    }

    public ByteBuffer encode() {
        byte[] msg = errorMessage.getBytes(StandardCharsets.UTF_8);
        ByteBuffer buf = ByteBuffer.allocate(1 + 8 + 4 + 2 + msg.length);
        buf.put(TYPE_ID);
        buf.putLong(batchId);
        buf.putInt(status.code);
        buf.putShort((short) msg.length);
        buf.put(msg);
        buf.flip();
        return buf;
    }

    public static BatchDelivered decode(ByteBuffer buf) {
        buf.get(); // type
        long batchId = buf.getLong();
        Status status = Status.fromCode(buf.getInt());
        byte[] msg = new byte[buf.getShort() & 0xffff];
        buf.get(msg);
        return new BatchDelivered(batchId, status, new String(msg, StandardCharsets.UTF_8));
    }
}

