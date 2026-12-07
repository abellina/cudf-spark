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
import java.util.LinkedHashMap;


/** Grouped fetch plan: each source key -> its FetchHandoffSourceGroup, tracking total blocks. */
final class FetchPlan {
    final LinkedHashMap<FetchHandoffSourceKey, FetchHandoffSourceGroup> groups =
        new LinkedHashMap<>();
    long source;

    void add(
            FetchHandoffSourceKey key,
            long mapId,
            int[] reduces,
            ProxyFetchTarget sourceTarget,
            long logicalBlocks) {
        groups.computeIfAbsent(key, FetchHandoffSourceGroup::new)
            .add(mapId, reduces, sourceTarget);
        long count = Math.max(1L, logicalBlocks);
        source += count;
    }

    boolean allLocal() {
        if (groups.size() != 1) {
            return false;
        }
        FetchHandoffSourceGroup group = groups.values().iterator().next();
        return group.key.isLocal();
    }

    long totalLogicalBlocks() {
        return source;
    }
}
