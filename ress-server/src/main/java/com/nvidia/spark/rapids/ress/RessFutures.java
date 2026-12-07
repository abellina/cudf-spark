/*
 * Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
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

import java.util.concurrent.CompletableFuture;
import java.util.concurrent.Executor;
import java.util.concurrent.ForkJoinPool;
import java.util.concurrent.ScheduledThreadPoolExecutor;
import java.util.concurrent.ScheduledFuture;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.TimeoutException;

/**
 * Java 8 replacements for the Java 9+ {@link CompletableFuture} helpers {@code orTimeout} and
 * {@code delayedExecutor}; ress-server compiles to Java 8 bytecode.
 */
public final class RessFutures {
    private RessFutures() {}

    /**
     * The single timeout scheduler for the service. RESS times out individual futures (most not
     * attached to any channel), so Spark's channel-idle timeout model does not apply.
     *
     * <p>Tasks submitted here must not block: a blocking callback stalls every timer in the
     * service. Diagnostic logging runs on {@code shuffleLogger} instead.
     */
    public static final ScheduledThreadPoolExecutor TIMEOUT_SCHEDULER =
        RessPools.newScheduled("timeoutScheduler", "ress-timeout-scheduler");

    static {
        // By default a cancelled task stays queued until its scheduled time; orTimeout cancels on
        // every normal completion, so drop cancelled tasks immediately.
        TIMEOUT_SCHEDULER.setRemoveOnCancelPolicy(true);
    }

    /** Stop the shared timeout scheduler. */
    public static void shutdown() {
        try { TIMEOUT_SCHEDULER.shutdownNow(); } catch (Throwable ignored) { }
    }

    /**
     * Java 8 {@code CompletableFuture.orTimeout}: completes {@code future} exceptionally with a
     * {@link TimeoutException} if not done in time, and returns the same instance.
     */
    public static <T> CompletableFuture<T> orTimeout(
            CompletableFuture<T> future, long timeout, TimeUnit unit) {
        if (!future.isDone()) {
            final ScheduledFuture<?> timeoutTask = TIMEOUT_SCHEDULER.schedule(() -> {
                if (!future.isDone()) {
                    future.completeExceptionally(new TimeoutException());
                }
            }, timeout, unit);
            // Cancel the timeout once the future settles.
            future.whenComplete((result, error) -> timeoutTask.cancel(false));
        }
        return future;
    }

    /**
     * Java 8 {@code CompletableFuture.delayedExecutor}: runs each task on the common pool after
     * the delay, so the scheduler thread never runs user work.
     */
    public static Executor delayedExecutor(long delay, TimeUnit unit) {
        return command -> TIMEOUT_SCHEDULER.schedule(
            () -> ForkJoinPool.commonPool().execute(command), delay, unit);
    }
}
