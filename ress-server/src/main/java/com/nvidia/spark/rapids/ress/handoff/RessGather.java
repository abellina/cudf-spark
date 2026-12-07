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

import java.util.List;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.Executor;
import java.util.function.Consumer;

/**
 * Feature 003 US4 (T028): wait for a set of source registrations WITHOUT holding a thread.
 *
 * <p>The multi-source gather used to be a thread parked on {@code issued.get(gi2).get()} inside
 * {@code emitExecutor}. That made {@code emitExecutor} the only pool in RESS that holds a thread
 * for an entire OPERATION rather than for a step, which is why it is the only pool ever measured
 * saturated (64/64 with 28 queued) and why raising it 8 -> 64 moved first-chunk median from 172 ms
 * to 52 ms. Registration blocks a median of 81 ms per source (mean 154, p95 388), so at an 8-peer
 * fan-in a stream sat on an emit thread for a large fraction of a second before a byte moved.
 *
 * <p>This turns that wait into a completion callback. No thread is held while registrations are
 * outstanding; an emit thread is taken only once there is actual work to do. The continuation is
 * dispatched onto {@code continuationExec} rather than run inline on whichever registration thread
 * finished last, because the continuation goes on to call {@code emitNextStreamChunk}, which
 * blocks -- running it inline would park a {@code handoffStreamExecutor} thread instead, moving the
 * problem rather than removing it.
 *
 * <p>Kept as a separate, dependency-free helper so the "holds no thread while awaiting" property is
 * directly testable without standing up a multi-source fetch (see {@code RessGatherSuite}).
 */
public final class RessGather {
    private RessGather() {}

    /**
     * Invoke {@code continuation} on {@code continuationExec} once every future in {@code issued}
     * has completed, passing the first failure (or {@code null} if all succeeded).
     *
     * <p>Returns immediately. The calling thread is never parked, and no thread of
     * {@code continuationExec} is occupied until the continuation is actually dispatched.
     *
     * <p>An empty {@code issued} list dispatches the continuation immediately with a {@code null}
     * throwable, matching {@link CompletableFuture#allOf} with no arguments.
     *
     * <p>The continuation runs exactly once. Individual futures are NOT unwrapped here: the
     * continuation is expected to {@code join()} them, which cannot block because they have all
     * completed by the time it runs.
     */
    public static void whenAllIssued(
            List<? extends CompletableFuture<?>> issued,
            Executor continuationExec,
            Consumer<Throwable> continuation) {
        CompletableFuture<?>[] arr = issued.toArray(new CompletableFuture<?>[0]);
        CompletableFuture.allOf(arr).whenComplete(
            (ignored, err) -> continuationExec.execute(() -> continuation.accept(err)));
    }
}
