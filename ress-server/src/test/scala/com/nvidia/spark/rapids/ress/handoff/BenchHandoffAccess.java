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

import java.lang.reflect.Field;

/** RessFetchServeBench access to the handoff registry. Test scope only. Consumes a READY batch
 *  as a zero-cost AcceptInto would: accept, then complete (releases the pinned buffer and
 *  advances the stream), without a host-to-device copy. */
public final class BenchHandoffAccess {
    private BenchHandoffAccess() {}

    private static RessFetchHandoffRegistry registry(RessFetchHandler h) throws Exception {
        Field f = RessFetchHandler.class.getDeclaredField("handoffRegistry");
        f.setAccessible(true);
        return (RessFetchHandoffRegistry) f.get(h);
    }

    /** True when the batch was READY and is now completed. */
    public static boolean consume(RessFetchHandler h, long batchId) throws Exception {
        RessFetchHandoffRegistry reg = registry(h);
        if (reg.accept(batchId) == null) return false;
        return reg.complete(batchId) != null;
    }
}
