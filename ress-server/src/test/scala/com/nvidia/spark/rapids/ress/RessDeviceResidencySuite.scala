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

import com.nvidia.spark.rapids.ress.metrics.RessGauges
import org.scalatest.BeforeAndAfterEach
import org.scalatest.funsuite.AnyFunSuite

/**
 * Spec 010 (RESS production readiness), T249 — RESS's own device residency is counted, not
 * sampled.
 *
 * The GpuSplitAndRetryOOM on these jobs tracks RESS's device-memory residency, and T239's
 * headroom arithmetic budgeted the NodeManager at its idle context size rather than its peak.
 * Sampling nvidia-smi cannot settle the question: a 5 s interval steps over the transient that
 * collides with an executor allocation, and --query-compute-apps does not reliably attribute
 * pids in other container cgroups (T237), so a measured 492 MiB peak is a lower bound.
 *
 * These counters are incremented where the peer pointer is imported and decremented where it is
 * freed, so what they report is exact and attributable to the IPC path. The invariant that makes
 * them trustworthy is balance: if a release is ever missed the outstanding figure drifts upward
 * for the life of the NodeManager and silently becomes fiction, which is exactly the failure
 * mode that made the sampled number untrustworthy in the first place.
 */
class RessDeviceResidencySuite extends AnyFunSuite with BeforeAndAfterEach {

  override def beforeEach(): Unit = RessGauges.resetImportedDeviceForTests()

  test("an import is counted and its release brings the outstanding figure back to zero") {
    RessGauges.addImportedDevice(64L * 1024 * 1024)
    assert(RessGauges.importedDeviceBytes() === 64L * 1024 * 1024)
    RessGauges.releaseImportedDevice(64L * 1024 * 1024)
    assert(RessGauges.importedDeviceBytes() === 0L)
  }

  test("the peak records the transient after the outstanding figure falls back") {
    // This is the number T249 needs and sampling misses: the high-water mark, not the level
    // observed whenever a sampler happened to look.
    RessGauges.addImportedDevice(100L)
    RessGauges.addImportedDevice(300L)
    assert(RessGauges.importedDeviceBytes() === 400L)
    RessGauges.releaseImportedDevice(400L)
    assert(RessGauges.importedDeviceBytes() === 0L)
    assert(RessGauges.importedDeviceBytesPeak() === 400L)
  }

  test("concurrent imports and releases stay balanced") {
    // The ingest path runs on a pool, so the counters are touched from several threads at once.
    val threads = 8
    val perThread = 500
    val size = 1024L
    val ts = (1 to threads).map { _ =>
      new Thread(() => {
        var i = 0
        while (i < perThread) {
          RessGauges.addImportedDevice(size)
          RessGauges.releaseImportedDevice(size)
          i += 1
        }
      })
    }
    ts.foreach(_.start()); ts.foreach(_.join())
    assert(RessGauges.importedDeviceBytes() === 0L,
      "a missed release leaks into the outstanding figure permanently")
    assert(RessGauges.importedDeviceBytesPeak() >= size)
  }

  test("a non-positive size is ignored rather than corrupting the figure") {
    // The final-marker IpcCopy carries totalBytes == 0 and imports nothing.
    RessGauges.addImportedDevice(0L)
    RessGauges.addImportedDevice(-1L)
    RessGauges.releaseImportedDevice(0L)
    assert(RessGauges.importedDeviceBytes() === 0L)
    assert(RessGauges.importedDeviceBytesPeak() === 0L)
  }
}
