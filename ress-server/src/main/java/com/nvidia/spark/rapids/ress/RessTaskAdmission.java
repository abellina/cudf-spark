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

import java.util.List;
import java.util.Set;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.CopyOnWriteArrayList;

/**
 * Reduce tasks admitted to the GPU on this executor (local mode: RESS shares the executor JVM).
 * The reader marks a task once it holds the GPU admission (device gate or semaphore) and clears it
 * at task completion. {@link com.nvidia.spark.rapids.ress.handoff.FetchGate} reads it to dispatch
 * admitted tasks' peer fetches before prefetch fetches of tasks still waiting for admission.
 */
public final class RessTaskAdmission {
    private static final Set<Long> ADMITTED = ConcurrentHashMap.newKeySet();
    private static final List<Runnable> LISTENERS = new CopyOnWriteArrayList<>();
    /** One-shot callbacks per task, run once when that task is admitted. */
    private static final ConcurrentHashMap<Long, List<Runnable>> WAITERS = new ConcurrentHashMap<>();

    private RessTaskAdmission() {}

    /** Mark {@code taskAttemptId} admitted; runs the listeners (gate drains) when it is new. */
    public static void markAdmitted(long taskAttemptId) {
        if (ADMITTED.add(taskAttemptId)) {
            for (Runnable r : LISTENERS) {
                try { r.run(); } catch (Throwable ignored) { /* a drain failure is the gate's */ }
            }
            runWaiters(taskAttemptId);
        }
    }

    public static void clear(long taskAttemptId) {
        ADMITTED.remove(taskAttemptId);
        // A task that ends without admission (killed, failed) never runs its waiters; their
        // streams are closed by the task's own cleanup.
        WAITERS.remove(taskAttemptId);
    }

    public static boolean isAdmitted(long taskAttemptId) {
        return ADMITTED.contains(taskAttemptId);
    }

    /**
     * Run {@code r} once {@code taskAttemptId} is admitted: now (on the calling thread) when it
     * already is, or a task id < 0 (unknown counts as admitted); otherwise on the thread that
     * admits it. Returns true when {@code r} ran now.
     */
    public static boolean runWhenAdmitted(long taskAttemptId, Runnable r) {
        if (taskAttemptId < 0L || ADMITTED.contains(taskAttemptId)) {
            r.run();
            return true;
        }
        // Queue r atomically with runWaiters' WAITERS.remove (same key, so compute and remove
        // serialize). markAdmitted adds to ADMITTED before it removes the list, so either r is
        // queued before that remove and runs from it, or this compute sees ADMITTED and r runs
        // here. A separate computeIfAbsent(..).add(r) could add r to a list already removed.
        boolean[] queued = {false};
        WAITERS.compute(taskAttemptId, (k, l) -> {
            if (ADMITTED.contains(taskAttemptId)) {
                return l;
            }
            List<Runnable> list = l == null ? new CopyOnWriteArrayList<>() : l;
            list.add(r);
            queued[0] = true;
            return list;
        });
        if (!queued[0]) {
            r.run();
            return true;
        }
        return false;
    }

    private static void runWaiters(long taskAttemptId) {
        List<Runnable> ws = WAITERS.remove(taskAttemptId);
        if (ws == null) return;
        for (Runnable w : ws) {
            try { w.run(); } catch (Throwable ignored) { /* the callback owns its failure */ }
        }
    }

    public static void addListener(Runnable r) {
        LISTENERS.add(r);
    }
}
