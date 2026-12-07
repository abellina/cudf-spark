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
import com.nvidia.spark.rapids.ress.ProxyFetchTarget;

import java.util.ArrayList;

/** Accumulates all (mapId, reduceIds, proxy target) tuples routed to one source key. */
final class FetchHandoffSourceGroup {
    final FetchHandoffSourceKey key;
    final ArrayList<Long> mapIds = new ArrayList<>();
    final ArrayList<int[]> reduceIds = new ArrayList<>();
    final ArrayList<ProxyFetchTarget> sourceTargets = new ArrayList<>();

    FetchHandoffSourceGroup(FetchHandoffSourceKey key) {
        this.key = key;
    }

    void add(
            long mapId,
            int[] reduces,
            ProxyFetchTarget sourceTarget) {
        mapIds.add(mapId);
        reduceIds.add(reduces);
        sourceTargets.add(sourceTarget);
    }

    long[] mapIdsArray() {
        long[] out = new long[mapIds.size()];
        for (int i = 0; i < mapIds.size(); i++) out[i] = mapIds.get(i);
        return out;
    }

    int[][] reduceIdsArray() {
        int[][] out = new int[reduceIds.size()][];
        for (int i = 0; i < reduceIds.size(); i++) out[i] = reduceIds.get(i);
        return out;
    }
}
