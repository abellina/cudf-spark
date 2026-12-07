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

import java.io.File;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.util.ArrayList;
import java.util.List;
import java.util.Set;
import java.util.concurrent.ConcurrentHashMap;
import java.util.function.BiConsumer;
import java.util.logging.Logger;

/**
 * Pins RESS codec threads to CPU lists (spark.rapids.ress.codecDecompressCpus /
 * codecCompressCpus) without native code: Linux exposes each thread's name (first 15 bytes) in
 * /proc/self/task/<tid>/comm, and `taskset -p -c <cpus> <tid>` sets one thread's affinity. Codec
 * pools create threads lazily, so a daemon re-scans every 5 s and pins threads not yet pinned.
 */
public final class RessThreadAffinity {
    private static final Logger LOG = Logger.getLogger(RessThreadAffinity.class.getName());
    /** comm is the thread name truncated to 15 bytes. */
    static final String DECOMPRESS_COMM = "ress-codec-deco";
    static final String COMPRESS_COMM = "ress-codec-comp";

    private RessThreadAffinity() {}

    /** Thread ids under {@code procSelf}/task whose comm starts with {@code commPrefix}. */
    static List<Long> matchingTids(File procSelf, String commPrefix) {
        List<Long> out = new ArrayList<>();
        File[] tasks = new File(procSelf, "task").listFiles();
        if (tasks == null) return out;
        for (File t : tasks) {
            try {
                long tid = Long.parseLong(t.getName());
                String comm = new String(Files.readAllBytes(new File(t, "comm").toPath()),
                    StandardCharsets.UTF_8).trim();
                if (comm.startsWith(commPrefix)) out.add(tid);
            } catch (Exception ignored) {
                // thread exited between listing and reading, or not a tid directory
            }
        }
        return out;
    }

    /** Pin every matching thread not in {@code done}; returns how many were pinned now. */
    static int pinOnce(File procSelf, String commPrefix, String cpus, Set<Long> done,
            BiConsumer<Long, String> pin) {
        int n = 0;
        for (long tid : matchingTids(procSelf, commPrefix)) {
            if (done.add(tid)) {
                pin.accept(tid, cpus);
                n++;
            }
        }
        return n;
    }

    private static void taskset(long tid, String cpus) {
        try {
            Process p = new ProcessBuilder("taskset", "-p", "-c", cpus, Long.toString(tid))
                .redirectErrorStream(true).start();
            byte[] buf = new byte[4096];
            java.io.InputStream in = p.getInputStream();
            while (in.read(buf) >= 0) { /* drain */ }
            int rc = p.waitFor();
            if (rc != 0) LOG.warning("[RESS_AFFINITY] taskset rc=" + rc + " tid=" + tid);
        } catch (Exception e) {
            LOG.warning("[RESS_AFFINITY] taskset failed tid=" + tid + ": " + e);
        }
    }

    /** {@code renice -n <nice> -p <tid>}: a process may raise its own threads' niceness without
     *  privileges; on Linux setpriority(PRIO_PROCESS, tid) applies to that one thread. */
    static List<String> reniceCommand(long tid, int nice) {
        List<String> cmd = new ArrayList<>();
        cmd.add("renice"); cmd.add("-n"); cmd.add(Integer.toString(nice));
        cmd.add("-p"); cmd.add(Long.toString(tid));
        return cmd;
    }

    static void renice(long tid, String nice) {
        try {
            Process p = new ProcessBuilder(reniceCommand(tid, Integer.parseInt(nice.trim())))
                .redirectErrorStream(true).start();
            byte[] buf = new byte[4096];
            java.io.InputStream in = p.getInputStream();
            while (in.read(buf) >= 0) { /* drain */ }
            int rc = p.waitFor();
            if (rc != 0) LOG.warning("[RESS_AFFINITY] renice rc=" + rc + " tid=" + tid);
        } catch (Exception e) {
            LOG.warning("[RESS_AFFINITY] renice failed tid=" + tid + ": " + e);
        }
    }

    /** Start the pinning daemon if either CPU list is non-empty. */
    public static void start(String decompressCpus, String compressCpus) {
        start(decompressCpus, compressCpus, 0);
    }

    /** As above; {@code compressNice > 0} also renices compress-pool threads to that niceness. */
    public static void start(String decompressCpus, String compressCpus, int compressNice) {
        boolean d = decompressCpus != null && !decompressCpus.trim().isEmpty();
        boolean c = compressCpus != null && !compressCpus.trim().isEmpty();
        boolean n = compressNice > 0;
        if (!d && !c && !n) return;
        Set<Long> doneN = ConcurrentHashMap.newKeySet();
        File self = new File("/proc/self");
        Set<Long> doneD = ConcurrentHashMap.newKeySet();
        Set<Long> doneC = ConcurrentHashMap.newKeySet();
        Thread t = new Thread(() -> {
            while (true) {
                int nd = d ? pinOnce(self, DECOMPRESS_COMM, decompressCpus.trim(), doneD,
                    RessThreadAffinity::taskset) : 0;
                int nc = c ? pinOnce(self, COMPRESS_COMM, compressCpus.trim(), doneC,
                    RessThreadAffinity::taskset) : 0;
                int nn = n ? pinOnce(self, COMPRESS_COMM, Integer.toString(compressNice), doneN,
                    RessThreadAffinity::renice) : 0;
                if (nn > 0) {
                    LOG.info(String.format("[RESS_AFFINITY] reniced compress=%d (total %d) nice=%d",
                        nn, doneN.size(), compressNice));
                }
                if (nd + nc > 0) {
                    LOG.info(String.format("[RESS_AFFINITY] pinned decompress=%d (total %d) "
                        + "cpus=%s compress=%d (total %d) cpus=%s", nd, doneD.size(),
                        decompressCpus, nc, doneC.size(), compressCpus));
                }
                try { Thread.sleep(5000L); } catch (InterruptedException e) { return; }
            }
        }, "ress-affinity");
        t.setDaemon(true);
        t.start();
    }
}
