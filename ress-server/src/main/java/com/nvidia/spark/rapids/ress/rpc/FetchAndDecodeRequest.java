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
import java.util.HashSet;

/**
 * Reducer → RESS request for callback-driven fetch/decode handoff.
 *
 * <p>The reducer names the (shuffleId, mapIds, reduceIds) it wants. RESS:
 *   1. validates state is ready for all named ranges (raw size known)
 *   2. acquires a decompress slot (back-pressure)
 *   3. allocates a pinned host buffer = sum of raw bytes
 *   4. LZ4-decompresses each per-partition compressed block into the
 *      pinned buffer, back-to-back, retaining the existing 17-byte
 *      per-block header so the wire format matches what
 *      {@link com.nvidia.spark.rapids.ress.handoff.DirectWireDecoder} parses
 *   5. replies {@link BatchReady} with the exact byte count to allocate
 *
 * <p>{@code execId} is required: RESS uses it to look up the executor's
 * imported IPC mempool (set up at app start via OpenIpcPool) so the
 * subsequent {@link AcceptIntoRequest}'s exportData can be imported.
 */
public final class FetchAndDecodeRequest {
    public static final byte TYPE_ID = (byte) 37;

    public final String appId;
    public final String execId;
    public final int shuffleId;
    public final long[] mapIds;
    public final int[][] reduceIds;
    public final boolean batchFetchEnabled;
    public final long targetBatchBytes;
    public final int maxConcurrent;
    /** Spark task attempt id. Used only for RESS-side queue priority: lower
     *  task ids are admitted to FetchAndDecode first when the server is
     *  saturated. */
    public final long taskAttemptId;
    /** Compatibility view for single-source requests. For multi-source
     *  requests this is set to "multi"; use {@link #sourceHost(int)} instead. */
    public final String sourceHost;
    /** Compatibility view for single-source requests. */
    public final int sourcePort;
    /** Per-map source NM host. Empty string means "the receiving NM is the
     *  source" (writer-local data). */
    public final String[] sourceHosts;
    /** Per-map source NM RESS port. Ignored when the corresponding host is empty. */
    public final int[] sourcePorts;
    private final int distinctSourceCount;

    public FetchAndDecodeRequest(
            String appId,
            String execId,
            int shuffleId,
            long[] mapIds,
            int[][] reduceIds,
            boolean batchFetchEnabled,
            long targetBatchBytes,
            int maxConcurrent,
            long taskAttemptId,
            String sourceHost,
            int sourcePort) {
        this(appId, execId, shuffleId, mapIds, reduceIds, batchFetchEnabled,
            targetBatchBytes, maxConcurrent, taskAttemptId,
            fillHosts(mapIds == null ? 0 : mapIds.length, sourceHost),
            fillPorts(mapIds == null ? 0 : mapIds.length, sourcePort));
    }

    public FetchAndDecodeRequest(
            String appId,
            String execId,
            int shuffleId,
            long[] mapIds,
            int[][] reduceIds,
            boolean batchFetchEnabled,
            long targetBatchBytes,
            int maxConcurrent,
            long taskAttemptId,
            String[] sourceHosts,
            int[] sourcePorts) {
        this.appId = appId;
        this.execId = execId == null ? "" : execId;
        this.shuffleId = shuffleId;
        this.mapIds = mapIds;
        this.reduceIds = reduceIds;
        this.batchFetchEnabled = batchFetchEnabled;
        this.targetBatchBytes = targetBatchBytes;
        this.maxConcurrent = maxConcurrent;
        this.taskAttemptId = taskAttemptId;
        int n = mapIds == null ? 0 : mapIds.length;
        this.sourceHosts = normalizeHosts(sourceHosts, n);
        this.sourcePorts = normalizePorts(sourcePorts, n);
        this.distinctSourceCount = countSources(this.sourceHosts, this.sourcePorts);
        if (isSingleSource()) {
            this.sourceHost = n == 0 ? "" : this.sourceHosts[0];
            this.sourcePort = n == 0 ? 0 : this.sourcePorts[0];
        } else {
            this.sourceHost = "multi";
            this.sourcePort = 0;
        }
    }

    public boolean isLocalSource(int index) {
        String host = sourceHost(index);
        return host == null || host.isEmpty();
    }

    public String sourceHost(int index) {
        return sourceHosts == null || index < 0 || index >= sourceHosts.length
            ? ""
            : sourceHosts[index];
    }

    public int sourcePort(int index) {
        return sourcePorts == null || index < 0 || index >= sourcePorts.length
            ? 0
            : sourcePorts[index];
    }

    public boolean isSingleSource() {
        int n = sourceHosts == null ? 0 : sourceHosts.length;
        if (n <= 1) {
            return true;
        }
        String firstHost = sourceHosts[0] == null ? "" : sourceHosts[0];
        int firstPort = sourcePorts == null || sourcePorts.length == 0 ? 0 : sourcePorts[0];
        for (int i = 1; i < n; i++) {
            String host = sourceHosts[i] == null ? "" : sourceHosts[i];
            int port = sourcePorts == null || i >= sourcePorts.length ? 0 : sourcePorts[i];
            if (!firstHost.equals(host) || firstPort != port) {
                return false;
            }
        }
        return true;
    }

    public int sourceCount() {
        return distinctSourceCount;
    }

    public ByteBuffer encode() {
        byte[] app = appId.getBytes(StandardCharsets.UTF_8);
        byte[] exec = execId.getBytes(StandardCharsets.UTF_8);
        SourceEncoding sourceEncoding = SourceEncoding.build(sourceHosts, sourcePorts);
        long size = 1L + 2L + app.length + 2L + exec.length + 4L + 4L + 1L + 8L + 4L
                  + 8L + 4L;
        for (int i = 0; i < mapIds.length; i++) {
            int[] r = reduceIds[i];
            size += 8L + 4L + (long) r.length * 4L;
        }
        size += sourceEncoding.encodedSize();
        if (size > Integer.MAX_VALUE) {
            throw new IllegalArgumentException("FetchAndDecodeRequest too large: " + size);
        }
        ByteBuffer buf = ByteBuffer.allocate((int) size);
        buf.put(TYPE_ID);
        buf.putShort((short) app.length);
        buf.put(app);
        buf.putShort((short) exec.length);
        buf.put(exec);
        buf.putInt(shuffleId);
        buf.putInt(mapIds.length);
        for (int i = 0; i < mapIds.length; i++) {
            buf.putLong(mapIds[i]);
            int[] r = reduceIds[i];
            buf.putInt(r.length);
            for (int v : r) buf.putInt(v);
        }
        buf.put((byte) (batchFetchEnabled ? 1 : 0));
        buf.putLong(targetBatchBytes);
        buf.putInt(maxConcurrent);
        buf.putLong(taskAttemptId);
        sourceEncoding.writeTo(buf);
        buf.flip();
        return buf;
    }

    public static FetchAndDecodeRequest decode(ByteBuffer buf) {
        buf.get(); // type
        byte[] app = new byte[buf.getShort() & 0xffff];
        buf.get(app);
        byte[] exec = new byte[buf.getShort() & 0xffff];
        buf.get(exec);
        int shuffleId = buf.getInt();
        int n = buf.getInt();
        long[] mapIds = new long[n];
        int[][] reduceIds = new int[n][];
        for (int i = 0; i < n; i++) {
            mapIds[i] = buf.getLong();
            int rn = buf.getInt();
            int[] r = new int[rn];
            for (int j = 0; j < rn; j++) r[j] = buf.getInt();
            reduceIds[i] = r;
        }
        boolean batchFetchEnabled = buf.get() != 0;
        long targetBatchBytes = buf.getLong();
        int maxConcurrent = buf.getInt();
        long taskAttemptId = buf.getLong();
        int sourceCount = buf.getInt();
        String[] sourceHosts;
        int[] sourcePorts;
        if (sourceCount >= 0) {
            sourceHosts = new String[sourceCount];
            sourcePorts = new int[sourceCount];
            for (int i = 0; i < sourceCount; i++) {
                byte[] host = new byte[buf.getShort() & 0xffff];
                buf.get(host);
                sourceHosts[i] = new String(host, StandardCharsets.UTF_8);
                sourcePorts[i] = buf.getInt();
            }
        } else {
            int dictionarySize = -sourceCount;
            String[] dictionaryHosts = new String[dictionarySize];
            int[] dictionaryPorts = new int[dictionarySize];
            for (int i = 0; i < dictionarySize; i++) {
                byte[] host = new byte[buf.getShort() & 0xffff];
                buf.get(host);
                dictionaryHosts[i] = new String(host, StandardCharsets.UTF_8);
                dictionaryPorts[i] = buf.getInt();
            }
            sourceHosts = new String[n];
            sourcePorts = new int[n];
            for (int i = 0; i < n; i++) {
                int sourceIndex = buf.getInt();
                if (sourceIndex < 0 || sourceIndex >= dictionarySize) {
                    throw new IllegalArgumentException(
                        "invalid source dictionary index " + sourceIndex
                            + " of " + dictionarySize);
                }
                sourceHosts[i] = dictionaryHosts[sourceIndex];
                sourcePorts[i] = dictionaryPorts[sourceIndex];
            }
        }
        return new FetchAndDecodeRequest(
                new String(app, StandardCharsets.UTF_8),
                new String(exec, StandardCharsets.UTF_8),
                shuffleId,
                mapIds,
                reduceIds,
                batchFetchEnabled,
                targetBatchBytes,
                maxConcurrent,
                taskAttemptId,
                sourceHosts,
                sourcePorts);
    }

    private static String[] fillHosts(int n, String sourceHost) {
        String[] out = new String[n];
        String host = sourceHost == null ? "" : sourceHost;
        for (int i = 0; i < n; i++) out[i] = host;
        return out;
    }

    private static int[] fillPorts(int n, int sourcePort) {
        int[] out = new int[n];
        for (int i = 0; i < n; i++) out[i] = sourcePort;
        return out;
    }

    private static String[] normalizeHosts(String[] hosts, int n) {
        String[] out = new String[n];
        for (int i = 0; i < n; i++) {
            out[i] = hosts == null || i >= hosts.length || hosts[i] == null ? "" : hosts[i];
        }
        return out;
    }

    private static int[] normalizePorts(int[] ports, int n) {
        int[] out = new int[n];
        for (int i = 0; i < n; i++) {
            out[i] = ports == null || i >= ports.length ? 0 : ports[i];
        }
        return out;
    }

    private static int countSources(String[] hosts, int[] ports) {
        if (hosts == null || hosts.length == 0) {
            return 0;
        }
        HashSet<String> seen = new HashSet<>();
        for (int i = 0; i < hosts.length; i++) {
            String host = hosts[i] == null ? "" : hosts[i];
            int port = ports == null || i >= ports.length ? 0 : ports[i];
            seen.add(host + '\0' + port);
        }
        return seen.size();
    }

    private static final class SourceEncoding {
        private final int count;
        private final byte[][] dictionaryHosts;
        private final int[] dictionaryPorts;
        private final int[] sourceIndexes;

        private SourceEncoding(
                int count,
                byte[][] dictionaryHosts,
                int[] dictionaryPorts,
                int[] sourceIndexes) {
            this.count = count;
            this.dictionaryHosts = dictionaryHosts;
            this.dictionaryPorts = dictionaryPorts;
            this.sourceIndexes = sourceIndexes;
        }

        public static SourceEncoding build(String[] hosts, int[] ports) {
            int n = hosts == null ? 0 : hosts.length;
            if (n == 0) {
                return new SourceEncoding(0, new byte[0][], new int[0], new int[0]);
            }
            String[] dictHosts = new String[Math.min(n, 16)];
            int[] dictPorts = new int[Math.min(n, 16)];
            int[] sourceIndexes = new int[n];
            int dictionarySize = 0;
            for (int i = 0; i < n; i++) {
                String host = hosts[i] == null ? "" : hosts[i];
                int port = ports == null || i >= ports.length ? 0 : ports[i];
                int idx = -1;
                for (int j = 0; j < dictionarySize; j++) {
                    if (dictPorts[j] == port && dictHosts[j].equals(host)) {
                        idx = j;
                        break;
                    }
                }
                if (idx < 0) {
                    if (dictionarySize == dictHosts.length) {
                        int newSize = dictHosts.length * 2;
                        String[] newHosts = new String[newSize];
                        int[] newPorts = new int[newSize];
                        System.arraycopy(dictHosts, 0, newHosts, 0, dictHosts.length);
                        System.arraycopy(dictPorts, 0, newPorts, 0, dictPorts.length);
                        dictHosts = newHosts;
                        dictPorts = newPorts;
                    }
                    idx = dictionarySize;
                    dictHosts[dictionarySize] = host;
                    dictPorts[dictionarySize] = port;
                    dictionarySize++;
                }
                sourceIndexes[i] = idx;
            }
            byte[][] dictionaryHostBytes = new byte[dictionarySize][];
            int[] dictionaryPorts = new int[dictionarySize];
            for (int i = 0; i < dictionarySize; i++) {
                byte[] hostBytes = dictHosts[i].getBytes(StandardCharsets.UTF_8);
                if (hostBytes.length > 0xffff) {
                    throw new IllegalArgumentException(
                        "source host is too long: " + hostBytes.length);
                }
                dictionaryHostBytes[i] = hostBytes;
                dictionaryPorts[i] = dictPorts[i];
            }
            return new SourceEncoding(n, dictionaryHostBytes, dictionaryPorts, sourceIndexes);
        }

        public long encodedSize() {
            if (count == 0) {
                return 4L;
            }
            long size = 4L + (long) count * 4L;
            for (byte[] host : dictionaryHosts) {
                size += 2L + host.length + 4L;
            }
            return size;
        }

        public void writeTo(ByteBuffer buf) {
            if (count == 0) {
                buf.putInt(0);
                return;
            }
            buf.putInt(-dictionaryHosts.length);
            for (int i = 0; i < dictionaryHosts.length; i++) {
                byte[] host = dictionaryHosts[i];
                buf.putShort((short) host.length);
                buf.put(host);
                buf.putInt(dictionaryPorts[i]);
            }
            for (int sourceIndex : sourceIndexes) {
                buf.putInt(sourceIndex);
            }
        }
    }
}
