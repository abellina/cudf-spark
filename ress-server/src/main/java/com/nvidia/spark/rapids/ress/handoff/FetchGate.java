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
import java.util.ArrayDeque;
import java.util.Iterator;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Queue;
import java.util.concurrent.ConcurrentLinkedQueue;
import java.util.concurrent.Executor;
import java.util.function.LongPredicate;

import com.nvidia.spark.rapids.ress.RessTaskAdmission;

/**
 * Admission for outbound peer chunk fetches, bounded by BYTES in flight (FR-049).
 *
 * <p>This was a fixed count of permits, and the count was the single largest cost in the whole
 * reduce path. Measured: the peer had chunk 0 ready 0.6 ms after the request arrived, while the
 * client waited a mean of 155 ms (p95 over 1 s) for it -- the fetch was queued behind a 64-permit
 * gate, and that queueing sat on roughly 78% of all gather time.
 *
 * <p>A count is also the wrong shape. It bounds no memory: N fetches of unspecified size can hold
 * any amount, so the safe value depends on the chunk sizes a cluster happens to produce. Measured
 * at 64 it starved first chunks; at 1024 it caused incast and steady-state gather fell from
 * 11.3 to 7.1 Gbit/s. Neither is a property anyone can reason about in advance.
 *
 * <p>So the bound is bytes. Chunk size is not known until the data arrives, so a fetch is charged
 * an ESTIMATE on dispatch, and the actual size is folded into the estimate on release. The
 * estimate is an exponential moving average of observed chunk sizes, which makes the gate
 * self-tuning: it needs no per-cluster retuning, which the count did.
 *
 * <p>Each fetch carries a {@link Permit} that records what its dispatch charged; release subtracts
 * that amount. Subtracting the estimate current at release instead leaves the difference in
 * {@code inFlightBytes} whenever the estimate moved in between (950 MB chunks followed by small
 * ones), until nothing fits and every later fetch waits forever. A permit released before
 * dispatch is skipped by the gate and never charged.
 *
 * <p>A task holding nothing is always admitted, so the gate can never deadlock a fetch that is
 * larger than the whole budget -- the same >=1 progress guarantee the reduce-side budget uses.
 *
 * <p>Admitted-first (prefetchCapBytes > 0): each permit carries its reduce task id. Permits of
 * tasks admitted to the GPU ({@link RessTaskAdmission}) dispatch before any prefetch permit (a task
 * not yet admitted), in task arrival order; a prefetch permit dispatches only when no admitted
 * permit is waiting and prefetch bytes in flight stay within prefetchCapBytes (one prefetch fetch
 * is always allowed when none is in flight). Admission is re-read at every dispatch, and the gate
 * drains when a task is admitted. A permit with no task id (-1) counts as admitted. With
 * prefetchCapBytes <= 0 the gate keeps arrival order, as before.
 */
public final class FetchGate {
    private final Executor pool;
    private final long limitBytes;
    private final Queue<Permit> pending =
        new ConcurrentLinkedQueue<>();
    /** Admitted-first mode only: queued permits per task, tasks in arrival order. */
    private final LinkedHashMap<Long, ArrayDeque<Permit>> byTask = new LinkedHashMap<>();
    private final long prefetchCapBytes;
    private final LongPredicate admitted;
    /** Bytes charged to dispatched prefetch (not-yet-admitted) fetches. */
    private long prefetchInFlightBytes;

    /** Bytes currently charged to in-flight fetches. */
    private long inFlightBytes;
    /** Bytes charged per dispatch, an EWMA of observed chunk sizes. */
    private long estimateBytes;

    /** One fetch's admission. Its state is guarded by the owning gate's lock. */
    public static final class Permit {
        private static final int PENDING = 0;
        private static final int DISPATCHED = 1;
        private static final int RELEASED = 2;

        private Runnable task;
        private int state = PENDING;
        /** Bytes charged at dispatch; release subtracts exactly this. */
        private long chargedBytes;
        /** Reduce task attempt id, or -1 when unknown (counts as admitted). */
        final long taskId;
        /** Dispatched as prefetch (its task was not admitted at dispatch). */
        private boolean prefetch;

        public Permit() { this(-1L); }
        public Permit(long taskId) { this.taskId = taskId; }
    }

    public FetchGate(Executor pool, long limitBytes, long initialEstimate) {
        this(pool, limitBytes, initialEstimate, 0L, null);
    }

    public FetchGate(Executor pool, long limitBytes, long initialEstimate, long prefetchCapBytes) {
        this(pool, limitBytes, initialEstimate, prefetchCapBytes, null);
    }

    /** {@code admitted} decides admission per task id (tests); null uses {@link RessTaskAdmission}. */
    public FetchGate(Executor pool, long limitBytes, long initialEstimate, long prefetchCapBytes,
                     LongPredicate admitted) {
        this.pool = pool;
        this.limitBytes = Math.max(1L, limitBytes);
        this.estimateBytes = Math.max(1L, initialEstimate);
        this.prefetchCapBytes = prefetchCapBytes;
        this.admitted = admitted != null ? admitted
            : (t -> t < 0L || RessTaskAdmission.isAdmitted(t));
        if (prefetchCapBytes > 0L && admitted == null) {
            RessTaskAdmission.addListener(this::drain);
        }
    }

    private boolean admittedFirst() { return prefetchCapBytes > 0L; }

    /** Enqueue a fetch under {@code permit}; dispatched once its estimated bytes fit the budget. */
    void submit(Permit permit, Runnable task) {
        synchronized (this) {
            if (permit.task != null) {
                throw new IllegalStateException("[RESS] FetchGate permit submitted twice");
            }
            permit.task = task;
            if (admittedFirst()) {
                byTask.computeIfAbsent(permit.taskId, k -> new ArrayDeque<>()).add(permit);
            }
        }
        if (!admittedFirst()) pending.add(permit);
        drain();
    }

    /**
     * Free the bytes {@code permit}'s dispatch charged and fold the real size into the estimate.
     * A permit not yet dispatched is cancelled: the gate drops it without charging or running it.
     * Releasing a permit twice is a no-op.
     *
     * @param actualBytes bytes actually received, or <=0 when unknown (a failure, say), in which
     *                    case the estimate is left alone.
     */
    void release(Permit permit, long actualBytes) {
        synchronized (this) {
            if (permit.state == Permit.RELEASED) return;
            if (permit.state == Permit.DISPATCHED) {
                inFlightBytes -= permit.chargedBytes;
                if (permit.prefetch) prefetchInFlightBytes -= permit.chargedBytes;
            }
            permit.state = Permit.RELEASED;
            permit.task = null;
            if (actualBytes > 0L) {
                // EWMA, 1/8 weight: tracks a shifting chunk size without chasing one outlier.
                estimateBytes = Math.max(1L, (estimateBytes * 7L + actualBytes) / 8L);
            }
        }
        drain();
    }

    /** Bytes in flight, for tests and instrumentation. */
    public synchronized long inFlightBytes() { return inFlightBytes; }

    /** Current per-chunk estimate, for tests and instrumentation. */
    public synchronized long estimateBytes() { return estimateBytes; }

    /** Prefetch bytes in flight, for tests and instrumentation. */
    public synchronized long prefetchInFlightBytes() { return prefetchInFlightBytes; }

    /** Admitted-first pick under the lock: the oldest admitted task's next permit, else a
     *  prefetch permit if the prefetch cap allows. Drops released permits and empty tasks. */
    private Permit pickLocked() {
        for (Iterator<Map.Entry<Long, ArrayDeque<Permit>>> it = byTask.entrySet().iterator();
                it.hasNext(); ) {
            Map.Entry<Long, ArrayDeque<Permit>> e = it.next();
            ArrayDeque<Permit> q = e.getValue();
            while (!q.isEmpty() && q.peekFirst().state != Permit.PENDING) q.pollFirst();
            if (q.isEmpty()) { it.remove(); continue; }
            if (admitted.test(e.getKey())) {
                Permit p = q.pollFirst();
                if (q.isEmpty()) it.remove();
                p.prefetch = false;
                return p;
            }
        }
        boolean prefetchFits = prefetchInFlightBytes == 0L
            || prefetchInFlightBytes + estimateBytes <= prefetchCapBytes;
        if (!prefetchFits) return null;
        for (Iterator<Map.Entry<Long, ArrayDeque<Permit>>> it = byTask.entrySet().iterator();
                it.hasNext(); ) {
            ArrayDeque<Permit> q = it.next().getValue();
            if (q.isEmpty()) { it.remove(); continue; }
            Permit p = q.pollFirst();
            if (q.isEmpty()) it.remove();
            p.prefetch = true;
            return p;
        }
        return null;
    }

    private void drain() {
        while (true) {
            Permit permit;
            Runnable task;
            synchronized (this) {
                // >=1 progress guarantee: with nothing in flight, admit regardless of size, or a
                // chunk larger than the whole budget could never move.
                boolean fits = inFlightBytes == 0L || inFlightBytes + estimateBytes <= limitBytes;
                if (!fits) return;
                permit = admittedFirst() ? pickLocked() : pending.poll();
                if (permit == null) return;
                if (permit.state != Permit.PENDING) continue;  // released while queued
                permit.state = Permit.DISPATCHED;
                permit.chargedBytes = estimateBytes;
                inFlightBytes += estimateBytes;
                if (permit.prefetch) prefetchInFlightBytes += estimateBytes;
                task = permit.task;
            }
            try {
                pool.execute(task);
            } catch (Throwable t) {
                // Dispatch failed, so this task will never call release(): give the bytes back.
                release(permit, 0L);
                throw t;
            }
        }
    }
}
