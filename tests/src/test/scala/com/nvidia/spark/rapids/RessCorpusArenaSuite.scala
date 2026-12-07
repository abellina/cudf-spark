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
import com.nvidia.spark.rapids.jni.RmmSpark

/**
 * The corpus arena allocation must not let a GPU OOM escape and fail the reduce task
 * (nf42 800096 and nf23 92 on lane 2, 2026-11-12: GpuRetryOOM at
 * RessShuffleReader$ReduceCorpus.tryEnsureArena failed the task 4 times).
 */
class RessCorpusArenaSuite extends RmmSparkRetrySuiteBase {
  private val cap = 1024L * 1024L

  private def countingAlloc(calls: Array[Int]): Long => DeviceMemoryBuffer = { n =>
    calls(0) += 1
    DeviceMemoryBuffer.allocate(n)
  }

  test("arena allocates when there is no OOM") {
    val calls = Array(0)
    val arena = RessCorpusArena.tryAllocate(cap)(countingAlloc(calls))
    try {
      assert(arena.isDefined)
      assertResult(cap)(arena.get.getLength)
      assertResult(1)(calls(0))
    } finally arena.foreach(_.close())
  }

  test("GpuRetryOOM on the arena allocation is retried, not thrown") {
    RmmSpark.forceRetryOOM(RmmSpark.getCurrentThreadId, 1,
      RmmSpark.OomInjectionType.GPU.ordinal, 0)
    val calls = Array(0)
    val arena = RessCorpusArena.tryAllocate(cap)(countingAlloc(calls))
    try {
      assert(arena.isDefined)
      assertResult(cap)(arena.get.getLength)
      assertResult(2)(calls(0))
    } finally arena.foreach(_.close())
  }

  test("GpuSplitAndRetryOOM on the arena allocation refuses the arena (per-block degrade)") {
    RmmSpark.forceSplitAndRetryOOM(RmmSpark.getCurrentThreadId, 1,
      RmmSpark.OomInjectionType.GPU.ordinal, 0)
    val calls = Array(0)
    val arena = RessCorpusArena.tryAllocate(cap)(countingAlloc(calls))
    arena.foreach(_.close())
    assert(arena.isEmpty)
  }
}
