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

package com.nvidia.spark.rapids.ress

import org.scalatest.funsuite.AnyFunSuite

/**
 * T088 / SC-014: per-source progress must be **observable**.
 *
 * <p>Before this, `RessGauges` carried only the three fetch-budget suppliers, so the spread between
 * the most- and least-advanced source could not be seen. An unfair reader and a fair one produce
 * identical telemetry, which is the same failure mode as a gauge with no caller at all: it reads as
 * healthy. These gauges surface only as NVTX counters in an nsys profile, so the wiring is asserted
 * through a test-visible read-back, following T023's precedent.
 */
class RessSourceProgressSuite extends AnyFunSuite {

  private def srcs(sizes: Long*): Seq[SourceRequest] =
    sizes.zipWithIndex.map { case (b, i) => SourceRequest(i, b) }

  private def openAll(s: RessFetchScheduler): Unit = {
    s.tick().foreach(s.onIssued)
    s.tick().foreach(s.onIssued)
  }

  test("T088: spread is zero when sources advance together, and grows when one races ahead") {
    RessSchedulerRegistry.resetForTests()
    val s = new RessFetchScheduler(srcs(10000, 10000), budgetBytes = 100000)
    try {
      openAll(s)
      assert(RessSchedulerRegistry.maxProgressSpreadBytes == 0L, "no progress yet, no spread")

      s.onChunkReady(0, bytes = 500, isLast = false)
      s.onChunkReady(1, bytes = 500, isLast = false)
      assert(RessSchedulerRegistry.maxProgressSpreadBytes == 0L,
        "sources advancing together must report no spread -- this is the FR-041 signal")

      // One source races ahead while the other sits: exactly the unfairness SC-014 must expose.
      s.onChunkReady(0, bytes = 4000, isLast = false)
      assert(RessSchedulerRegistry.maxProgressSpreadBytes == 4000L,
        "a source racing ahead of a stalled peer must be visible as spread")
    } finally {
      s.close()
    }
  }

  test("T088: starved and open source counts are reported") {
    RessSchedulerRegistry.resetForTests()
    val s = new RessFetchScheduler(srcs(10000, 10000), budgetBytes = 100000)
    try {
      openAll(s)
      assert(RessSchedulerRegistry.openSources == 2)
      assert(RessSchedulerRegistry.starvedSources == 0,
        "both sources have a request outstanding, so neither is starved")
    } finally {
      s.close()
    }
  }

  test("T088: close unregisters, so a finished task stops contributing to the gauges") {
    RessSchedulerRegistry.resetForTests()
    val s = new RessFetchScheduler(srcs(10000, 10000), budgetBytes = 100000)
    openAll(s)
    assert(RessSchedulerRegistry.liveCount == 1)
    s.close()
    assert(RessSchedulerRegistry.liveCount == 0, "close must unregister")
    assert(RessSchedulerRegistry.openSources == 0, "a finished task must not skew the gauges")
    RessSchedulerRegistry.resetForTests()
  }

  test("T088: the per-source gauges are actually wired, not merely defined") {
    RessSchedulerRegistry.resetForTests()
    RessReaderBudget.resetForTests()
    val s = new RessFetchScheduler(srcs(10000, 10000), budgetBytes = 100000)
    try {
      RessReaderBudget.executorBudget(64L * 1024 * 1024)   // registers the suppliers
      openAll(s)
      s.onChunkReady(0, bytes = 3L * 1024 * 1024, isLast = false)
      val sample = metrics.RessGauges.fetchSourceSampleForTests()
      assert(sample != null, "creating the executor budget must register the per-source gauges")
      assert(sample(0) == 2, "open sources")
      assert(sample(2) == 3L, "spread must report real MB, not a constant")
    } finally {
      s.close()
      RessSchedulerRegistry.resetForTests()
      RessReaderBudget.resetForTests()
    }
  }
}
