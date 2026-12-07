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

package com.nvidia.spark.rapids

import ai.rapids.cudf.DeviceMemoryBuffer
import com.nvidia.spark.rapids.jni.GpuSplitAndRetryOOM

/**
 * Device allocation of the RESS reduce-side corpus arena (RessShuffleReader.ReduceCorpus).
 * The arena is optional: when it cannot be allocated the reader degrades to per-block assemble,
 * so a refusal is reported as None rather than thrown.
 *
 * Not in com.nvidia.spark.rapids.ress: dist/unshimmed-common-from-single-shim.txt puts that package
 * at the jar root, where the shimmed RmmRapidsRetryIterator is not visible
 * (NoClassDefFoundError on the first arena allocation).
 *
 * The allocation runs under the RMM retry framework. A GpuRetryOOM spills and retries; it is a
 * RuntimeException, not an RmmException, so a bare allocate let it escape and fail the reduce
 * task (lane 2, 2026-11-12: nf42 800096 task 214 of stage 19 failed 4 times, nf23 92). When the
 * framework gives up (GpuSplitAndRetryOOM: there is no input to split) the arena is refused.
 */
object RessCorpusArena {
  def tryAllocate(cap: Long)(alloc: Long => DeviceMemoryBuffer): Option[DeviceMemoryBuffer] = {
    try {
      Some(RmmRapidsRetryIterator.withRetryNoSplit[DeviceMemoryBuffer] {
        alloc(cap)
      })
    } catch {
      case _: GpuSplitAndRetryOOM | _: ai.rapids.cudf.RmmException | _: OutOfMemoryError => None
    }
  }
}
