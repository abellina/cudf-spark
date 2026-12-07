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

import com.nvidia.spark.rapids.NvtxRegistry
import org.scalatest.funsuite.AnyFunSuite

/**
 * Spec 010 (RESS production readiness), T236 — the RESS write path is traceable.
 *
 * RapidsShuffleInternalManagerBase substitutes RessShuffleWriter for
 * RapidsShuffleThreadedWriter when RESS is enabled. RessShuffleWriter pushed no NVTX range, so
 * `ThreadedWriter.write` and `Serialize Batch` were absent from every RESS trace while the
 * nightly spent 174.7-555.3 s and 182.7-450.2 s in them on one executor. An absent range is not
 * a measured saving.
 *
 * An NvtxId that is declared but never passed to register() is invisible in the generated
 * glossary and in RangeDebugger, which is the failure this guards.
 */
class RessWriteInstrumentationSuite extends AnyFunSuite {

  private def ensureRegistered(): Unit = {
    // init() is not idempotent -- register() throws on a duplicate name -- so only call it when
    // nothing has registered yet. A non-empty map means init() already ran to completion.
    if (NvtxRegistry.registeredRanges.isEmpty) {
      NvtxRegistry.init()
    }
  }

  test("the RESS writer range is registered") {
    ensureRegistered()
    assert(NvtxRegistry.registeredRanges.contains(NvtxRegistry.RESS_WRITER_WRITE.name))
  }

  test("the RESS writer range carries a name and documentation") {
    assert(NvtxRegistry.RESS_WRITER_WRITE.name === "RessWriter.write")
    assert(NvtxRegistry.RESS_WRITER_WRITE.doc.nonEmpty)
  }
}
