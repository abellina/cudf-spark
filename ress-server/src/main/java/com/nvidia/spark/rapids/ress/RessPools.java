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

import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.LinkedBlockingQueue;
import java.util.concurrent.ScheduledThreadPoolExecutor;
import java.util.concurrent.ThreadPoolExecutor;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicInteger;

/**
 * Factory for every RESS server thread and thread pool. Every thread is a daemon thread. Named
 * pools are registered, so the periodic accounting snapshot reports per-pool saturation
 * (active/size, queue depth).
 */
public final class RessPools {

    private RessPools() {}

    /** An unstarted daemon thread named {@code threadName} that runs {@code body}. */
    public static Thread newThread(String threadName, Runnable body) {
        Thread t = new Thread(body, threadName);
        t.setDaemon(true);
        return t;
    }

    /** A fixed pool of {@code threads} daemon threads named {@code threadName-1..N}. */
    public static ThreadPoolExecutor newFixed(int threads, String threadName) {
        AtomicInteger threadId = new AtomicInteger();
        return new ThreadPoolExecutor(threads, threads, 0L, TimeUnit.MILLISECONDS,
            new LinkedBlockingQueue<Runnable>(),
            r -> newThread(threadName + "-" + threadId.incrementAndGet(), r));
    }

    private static final ConcurrentHashMap<String, ThreadPoolExecutor> POOLS =
        new ConcurrentHashMap<>();

    /** A fixed pool of {@code threads} daemon threads named {@code threadName-1..N}, registered
     *  as {@code name} until it terminates. */
    public static ThreadPoolExecutor newFixed(String name, int threads, String threadName) {
        AtomicInteger threadId = new AtomicInteger();
        ThreadPoolExecutor p = new ThreadPoolExecutor(threads, threads, 0L, TimeUnit.MILLISECONDS,
            new LinkedBlockingQueue<Runnable>(),
            r -> newThread(threadName + "-" + threadId.incrementAndGet(), r)) {
            @Override
            protected void terminated() {
                POOLS.remove(name, this);
            }
        };
        register(name, p);
        return p;
    }

    /** A single-thread scheduled pool with one daemon thread named {@code threadName},
     *  registered as {@code name} until it terminates. */
    public static ScheduledThreadPoolExecutor newScheduled(String name, String threadName) {
        ScheduledThreadPoolExecutor p =
            new ScheduledThreadPoolExecutor(1, r -> newThread(threadName, r)) {
                @Override
                protected void terminated() {
                    POOLS.remove(name, this);
                }
            };
        register(name, p);
        return p;
    }

    /** Register {@code p} as {@code name}. Terminated pools leave the registry.
     *  @throws IllegalStateException if a live pool already has this name */
    private static void register(String name, ThreadPoolExecutor p) {
        ThreadPoolExecutor[] live = new ThreadPoolExecutor[1];
        POOLS.compute(name, (k, prev) -> {
            if (prev != null && !prev.isShutdown()) {
                live[0] = prev;
                return prev;
            }
            return p;
        });
        if (live[0] != null) {

            // Outside compute(): shutting p down runs terminated(), which touches POOLS.
            p.shutdownNow();
            throw new IllegalStateException(
                "[RESS] a live pool is already registered as \"" + name + "\"");
        }
    }

    /** One-line snapshot: {@code pools=[name:active/size q=queue ...]}. */
    public static String snapshot() {
        if (POOLS.isEmpty()) return "pools=[none]";
        StringBuilder sb = new StringBuilder(96);
        sb.append("pools=[");
        boolean first = true;
        for (Map.Entry<String, ThreadPoolExecutor> e : POOLS.entrySet()) {
            ThreadPoolExecutor p = e.getValue();
            if (!first) sb.append(' ');
            first = false;
            sb.append(e.getKey()).append(':').append(p.getActiveCount())
              .append('/').append(p.getPoolSize())
              .append(" q=").append(p.getQueue().size());
        }
        return sb.append(']').toString();
    }
}
