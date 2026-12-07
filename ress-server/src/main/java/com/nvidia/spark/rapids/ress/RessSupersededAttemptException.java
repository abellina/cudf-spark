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

/**
 * A map attempt's write was rejected because another attempt of the same map is authoritative.
 * Not an ingest failure: as Spark does for a losing duplicate attempt (TaskKilled, no MapStatus,
 * not counted toward maxFailures), the writer must discard its output and void its attempt
 * rather than fail the task. Across the RPC only the message survives, so {@link #isSuperseded}
 * matches on type or {@link #MARKER}.
 */
public class RessSupersededAttemptException extends IllegalStateException {

    private static final long serialVersionUID = 1L;

    /**
     * Stable token carried in every message so the client can recognise it across the RPC.
     *
     * <p>Why a string: the server rejects a losing attempt through Spark's RPC failure path.
     * TransportRequestHandler sends {@code RpcFailure(requestId,
     * Throwables.getStackTraceAsString(e))} and TransportResponseHandler hands the client
     * {@code new RuntimeException(errorString)} (spark-network-common 3.5.8), so the exception
     * type does not survive and {@code instanceof} only matches in-process. Caveats: editing this
     * text or how it is wrapped breaks the match without an error, and any failure whose text
     * contains it (e.g. a server error with this exception in its cause chain) is treated as
     * superseded. A sturdier design replies successfully with an explicit status in
     * {@code IpcCopyAck} (today success-only) and keeps RPC failures for transport errors.
     */
    public static final String MARKER = "[RESS] superseded map attempt";

    public RessSupersededAttemptException(String detail) {
        super(MARKER + " " + detail);
    }

    /** True when {@code t} or any cause is a superseded-attempt rejection, by type or marker. */
    public static boolean isSuperseded(Throwable t) {
        for (Throwable c = t; c != null; c = c.getCause()) {
            if (c instanceof RessSupersededAttemptException) {
                return true;
            }
            String m = c.getMessage();
            if (m != null && m.contains(MARKER)) {
                return true;
            }
            if (c.getCause() == c) {
                break;
            }
        }
        return false;
    }
}
