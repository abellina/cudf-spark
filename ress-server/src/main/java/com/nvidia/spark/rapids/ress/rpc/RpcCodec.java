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

/** Wire helpers shared by the RESS RPC messages: each message starts with a 1-byte type id;
 *  strings and byte arrays are an unsigned 2-byte length followed by the bytes (UTF-8 for
 *  strings). */
final class RpcCodec {
    private RpcCodec() {}

    static byte[] utf8(String s) {
        return s.getBytes(StandardCharsets.UTF_8);
    }

    /** Bytes {@link #putBytes} writes for {@code b}. */
    static int sizeOf(byte[] b) {
        return 2 + b.length;
    }

    static void putBytes(ByteBuffer buf, byte[] b) {
        buf.putShort((short) b.length);
        buf.put(b);
    }

    static byte[] getBytes(ByteBuffer buf) {
        byte[] b = new byte[buf.getShort() & 0xffff];
        buf.get(b);
        return b;
    }

    static String getString(ByteBuffer buf) {
        return new String(getBytes(buf), StandardCharsets.UTF_8);
    }

    /** Read the type id and fail unless it is {@code expected}. */
    static void expectType(ByteBuffer buf, byte expected, String message) {
        byte type = buf.get();
        if (type != expected) {
            throw new IllegalArgumentException(
                "Expected " + message + " type " + expected + ", got " + type);
        }
    }
}
