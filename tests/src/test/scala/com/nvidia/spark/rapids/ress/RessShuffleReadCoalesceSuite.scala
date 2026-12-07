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

import com.nvidia.spark.rapids.RapidsConf
import org.scalatest.funsuite.AnyFunSuite

import org.apache.spark.SparkConf
import org.apache.spark.sql.rapids.GpuShuffleEnv

/**
 * Spec 010 (RESS production readiness), T229 — with RESS enabled a shuffle read is covered by
 * GpuShuffleCoalesceExec and never by a bare GpuCoalesceBatches.
 *
 * RESS keeps handoff on for the WRITE, but the READ is the classic block-fetch reader whose
 * output is SERIALIZED (KudoSerializedTableColumn). A consumer handed those as if they were
 * GPU-resident batches fails with a ClassCastException at runtime.
 *
 * One predicate decides it for both AQE settings. GpuTransitionOverrides gates the non-adaptive
 * insert on `!usesGpuBatchShuffleOutput` (`insertShuffleCoalesce`), and the adaptive path routes
 * through `addPostShuffleCoalesce`, which picks GpuCoalesceBatches when that same predicate is
 * true and GpuShuffleCoalesceExec when it is false. `usesGpuBatchShuffleOutput` is
 * `GpuShuffleEnv.useGPUShuffle`, so pinning it pins both AQE paths.
 *
 * This has been wrong twice -- `d5b92ed04` introduced the coupling, `da4fd7889` invalidated it,
 * T226 restored it -- and both times it surfaced only as a runtime ClassCastException on a
 * cluster, never in CI.
 */
class RessShuffleReadCoalesceSuite extends AnyFunSuite {

  private def conf(pairs: (String, String)*): RapidsConf = {
    val sc = new SparkConf()
    pairs.foreach { case (k, v) => sc.set(k, v) }
    new RapidsConf(sc)
  }

  private val ressMultithreaded = Seq(
    "spark.rapids.ress.enabled" -> "true",
    "spark.rapids.shuffle.mode" -> "MULTITHREADED")

  test("RESS reads are not treated as GPU-resident") {
    val c = conf(ressMultithreaded: _*)
    assert(c.ressEnabled, "precondition: RESS is on")
    assert(!c.isGPUShuffle,
      "RESS reads are serialized Kudo batches; isGPUShuffle must stay false or the read side " +
        "gets a bare GpuCoalesceBatches and fails with ClassCastException")
  }

  test("the predicate that selects the post-shuffle coalesce is false under RESS") {
    // GpuShuffleEnv.useGPUShuffle is GpuTransitionOverrides.usesGpuBatchShuffleOutput. False
    // here is what selects GpuShuffleCoalesceExec over GpuCoalesceBatches, on both AQE paths.
    assert(!GpuShuffleEnv.useGPUShuffle(conf(ressMultithreaded: _*)))
  }

  test("RESS with handoff on still does not make the read GPU-resident") {
    // The write-side handoff and the read-side representation are independent; conflating them
    // is the mistake this guards. Writes go through the RESS IPC path, reads do not.
    val c = conf(ressMultithreaded ++ Seq("spark.rapids.ress.handoff.enabled" -> "true"): _*)
    assert(c.ressHandoffEnabled, "precondition: the write-side handoff is on")
    assert(!c.isGPUShuffle)
    assert(!GpuShuffleEnv.useGPUShuffle(c))
  }

  // Controls: without these the assertions above would pass even if isGPUShuffle were hard-wired
  // to false, which would silently disable the RAPIDS shuffle read path instead of guarding it.

  test("control: UCX mode is still a GPU shuffle") {
    assert(conf("spark.rapids.shuffle.mode" -> "UCX").isGPUShuffle)
  }

  test("control: CACHE_ONLY mode is still a GPU shuffle") {
    assert(conf("spark.rapids.shuffle.mode" -> "CACHE_ONLY").isGPUShuffle)
  }

  test("control: MULTITHREADED without RESS is also not a GPU shuffle") {
    // The exclusion is carried by the shuffle mode, not by a RESS-specific branch, so RESS is
    // safe here only while it runs in MULTITHREADED mode. Recorded so the coupling is explicit.
    assert(!conf("spark.rapids.shuffle.mode" -> "MULTITHREADED").isGPUShuffle)
  }
}
