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

package com.nvidia.spark.rapids.ress.store;

import java.io.File;
import java.util.concurrent.ConcurrentHashMap;

import org.apache.spark.network.shuffle.ExecutorDiskUtils;

/**
 * Resolves and removes the on-disk paths of RESS map output.
 *
 * <p>Files go into the {@code DiskBlockManager} dirs the executor registered
 * ({@link #registerExecutorDirs}), at the path its {@code DiskBlockManager} would use
 * ({@link ExecutorDiskUtils#getFilePath}). YARN deletes those dirs at app end. An unregistered
 * (app, exec) fails. There is no fallback dir.
 *
 * <p>The NodeManager user must be able to write the executor's dirs. That holds when the
 * NodeManager and the containers run as the same OS user. Under secure YARN with
 * {@code LinuxContainerExecutor}, writes can fail with {@code AccessDeniedException}.
 */
public final class RessFileManager {

    /** Resolves a file name to its path in the executor's own DiskBlockManager, which creates
     *  the sub-directory itself, under its lock. Local mode registers one per executor. */
    public interface FileResolver {
        File getFile(String filename);
    }


    /** An executor's registered DiskBlockManager roots and sub-directory count. */
    private static final class ExecutorDirs {
        final String[] localDirs;
        final int subDirsPerLocalDir;
        ExecutorDirs(String[] localDirs, int subDirsPerLocalDir) {
            this.localDirs = localDirs;
            this.subDirsPerLocalDir = subDirsPerLocalDir;
        }
    }

    // appId -> (execId -> dirs). Registered on the caller's threads, read on compressor and
    // drain threads.
    private final ConcurrentHashMap<String, ConcurrentHashMap<String, ExecutorDirs>> executorDirs =
        new ConcurrentHashMap<>();

    // appId -> (execId -> resolver). Local mode: the executor's DiskBlockManager.
    private final ConcurrentHashMap<String, ConcurrentHashMap<String, FileResolver>> resolvers =
        new ConcurrentHashMap<>();

    public RessFileManager() {
    }

    /** Record the dirs an executor registered. Null/empty is ignored. */
    public void registerExecutorDirs(String appId, String execId, String[] dirs,
                                     int subDirsPerLocalDir) {
        if (appId == null || execId == null || dirs == null || dirs.length == 0) {
            return;
        }
        executorDirs.computeIfAbsent(appId, k -> new ConcurrentHashMap<>())
            .put(execId, new ExecutorDirs(dirs.clone(), subDirsPerLocalDir));
    }

    /** Record the executor's DiskBlockManager resolver (local mode). RESS then asks it for every
     *  path and creates no directory itself. */
    public void registerExecutorFileResolver(String appId, String execId, FileResolver r) {
        if (appId == null || execId == null || r == null) {
            return;
        }
        resolvers.computeIfAbsent(appId, k -> new ConcurrentHashMap<>()).put(execId, r);
    }

    private FileResolver lookupResolver(String appId, String execId) {
        ConcurrentHashMap<String, FileResolver> perExec = resolvers.get(appId);
        return perExec == null ? null : perExec.get(execId);
    }

    /** Forget an app's registration. Files are left to the dirs' owner (YARN appcache cleanup,
     *  or the local-mode DiskBlockManager on stop), as with Spark's external shuffle service. */
    void removeApp(String appId) {
        executorDirs.remove(appId);
        resolvers.remove(appId);
    }

    /** Registered dirs for (app, exec), or null if unregistered or the app was removed. */
    private ExecutorDirs lookup(String appId, String execId) {
        ConcurrentHashMap<String, ExecutorDirs> perExec = executorDirs.get(appId);
        return perExec == null ? null : perExec.get(execId);
    }

    /** The attempt is in the name: under spark.shuffle.useOldFetchProtocol=true every attempt of
     *  a map has the same mapId, and on one executor two attempts would share the files. */
    private static String cdataName(int shuffleId, long mapId, long attemptId, int batchIndex) {
        return "shuffle_" + shuffleId + "_" + mapId + "_a" + attemptId + "_b" + batchIndex
            + ".cdata";
    }

    /** Where the executor's DiskBlockManager would put {@code filename}. */
    private static File sparkPath(ExecutorDirs d, String filename) {
        return new File(ExecutorDiskUtils.getFilePath(d.localDirs, d.subDirsPerLocalDir, filename));
    }

    /** Path to the per-(map,batch) .cdata file; creates its sub-directory.
     *  @throws IllegalStateException if the executor never registered its dirs */
    File partFileCompressedBatch(String appId, String execId, int shuffleId,
                                 long mapId, long attemptId, int batchIndex) {
        FileResolver r = lookupResolver(appId, execId);
        if (r != null) {
            return r.getFile(cdataName(shuffleId, mapId, attemptId, batchIndex));
        }
        ExecutorDirs d = lookup(appId, execId);
        if (d == null) {
            throw new IllegalStateException(
                "RESS: no shuffle dirs registered for app=" + appId + " exec=" + execId
                + "; the executor did not report its DiskBlockManager dirs "
                + "(registerExecutorDirs)");
        }
        File f = sparkPath(d, cdataName(shuffleId, mapId, attemptId, batchIndex));
        f.getParentFile().mkdirs();
        return f;
    }

    /** Delete a map's .cdata files. No-op once the app is removed (YARN / the executor own
     *  the dirs then). */
    void unlinkCdataFiles(String appId, String execId, int shuffleId,
                           long mapId, long attemptId, int[] batchIndices) {
        if (batchIndices == null) {
            return;
        }
        FileResolver r = lookupResolver(appId, execId);
        ExecutorDirs d = r == null ? lookup(appId, execId) : null;
        if (r == null && d == null) {
            return;
        }
        for (int b : batchIndices) {
            String name = cdataName(shuffleId, mapId, attemptId, b);
            File f = r != null ? r.getFile(name) : sparkPath(d, name);
            if (f.exists()) {
                f.delete();
            }
        }
    }
}
