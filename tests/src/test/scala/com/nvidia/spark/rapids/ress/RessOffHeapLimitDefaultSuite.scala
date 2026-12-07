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

/**
 * Spec 010 (RESS production readiness), T223 — the off-heap limit default under RESS.
 *
 * RESS allocates host memory the plugin does not account for: the NodeManager pageable and
 * pinned pools, and the ingest budget. With the off-heap limit off, a RESS deployment has no
 * bound on host allocation. Measured with it off, executor RSS reached 50.9 GB against 253 MB
 * of host MemAvailable and nodes stopped answering ssh; with it on, RSS plateaued at
 * 25.5-30.0 GB and the same jobs passed.
 *
 * Only the RESS overlays turned it on, so any RESS deployment not using those overlays
 * inherited the unbounded behaviour.
 */
class RessOffHeapLimitDefaultSuite extends AnyFunSuite {

  private val offHeapKey = RapidsConf.OFF_HEAP_LIMIT_ENABLED.key
  private val ressKey = RapidsConf.RESS_ENABLED.key

  test("off-heap limit stays off by default when RESS is not enabled") {
    assert(!new RapidsConf(Map.empty[String, String]).offHeapLimitEnabled)
    assert(!new RapidsConf(Map(ressKey -> "false")).offHeapLimitEnabled)
  }

  test("off-heap limit defaults on when RESS is enabled") {
    assert(new RapidsConf(Map(ressKey -> "true")).offHeapLimitEnabled)
  }

  test("an explicit setting wins over the RESS-derived default") {
    assert(!new RapidsConf(
      Map(ressKey -> "true", offHeapKey -> "false")).offHeapLimitEnabled)
    assert(new RapidsConf(
      Map(ressKey -> "false", offHeapKey -> "true")).offHeapLimitEnabled)
  }
}
