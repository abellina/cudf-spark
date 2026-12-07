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

package com.nvidia.spark.rapids.ress.metrics;

import java.util.List;
import java.util.concurrent.CopyOnWriteArrayList;

/**
 * One daemon thread ("nvtx-sampler") that calls the registered callbacks every
 * {@code ai.rapids.cudf.nvtx.sampler.intervalMs} milliseconds (default 1000).
 *
 * <p>It runs only when cudf's NVTX gate {@code -Dai.rapids.cudf.nvtx.enabled=true} is set.
 * Otherwise {@link #register} does nothing and the thread is never started.
 *
 * <p>Each callback receives the seconds since the previous tick, measured with
 * {@code System.nanoTime}, so rates stay correct when the thread runs late.
 */
public final class NvtxSampler {

    /** A periodic sampling callback. */
    public interface Sample {

        /** @param elapsedSeconds seconds since the previous tick */
        void sample(double elapsedSeconds);
    }

    private static final boolean isEnabled = Boolean.getBoolean("ai.rapids.cudf.nvtx.enabled");
    private static final long intervalMs =
        Long.getLong("ai.rapids.cudf.nvtx.sampler.intervalMs", 1000L);

    private static final List<Sample> samples = new CopyOnWriteArrayList<>();
    private static volatile Thread thread;

    private NvtxSampler() {}

    /** Whether cudf's NVTX gate is set. */
    public static boolean isEnabled() {
        return isEnabled;
    }

    /**
     * Call {@code sample} on every tick. The first registration starts the thread. Does nothing
     * when NVTX is disabled.
     */
    public static void register(Sample sample) {
        if (!isEnabled || sample == null) {
            return;
        }
        samples.add(sample);
        startIfNeeded();
    }

    private static synchronized void startIfNeeded() {
        if (thread != null) {
            return;
        }
        Thread t = new Thread(NvtxSampler::run, "nvtx-sampler");
        t.setDaemon(true);
        thread = t;
        t.start();
    }

    private static void run() {
        long last = System.nanoTime();
        while (true) {
            try {
                Thread.sleep(intervalMs);
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
                return;
            }
            long now = System.nanoTime();
            double elapsedSeconds = (now - last) / 1_000_000_000.0;
            last = now;
            if (elapsedSeconds <= 0.0) {
                continue;
            }
            for (Sample sample : samples) {
                try {
                    sample.sample(elapsedSeconds);
                } catch (Throwable t) {

                    // One failing callback must not stop the thread for the others.
                }
            }
        }
    }
}
