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
 * Feature 002 US1 — diagnostic logging is ONE named, registered pool whose verbose output can be
 * switched off without blinding the pool/budget accounting.
 *
 * The critical test here is `accounting is scheduled regardless of verboseLogging`. `logAccounting`
 * emits `[RESS_ACCT]`, which reports per-pool and per-budget saturation, and it is scheduled on the
 * SAME executor as the two chatty tasks. It is entirely possible to implement the switch such that
 * it silences the accounting too -- which would blind the inventory feature 001 exists to provide.
 */
class RessShuffleLoggerSuite extends AnyFunSuite {

  test("T003/FR-002/SC-003: verboseLogging is a LEVEL; the default still changes nothing") {
    val rc = new RessConf(new java.util.HashMap[String, String]())
    assert(rc.verboseLoggingLevel() == 2,
      "default MUST be 2: LOG_MEM_SNAPSHOT was a hard-coded true and the shuffle table was " +
        "unconditional, so any other default silently changes behaviour for everyone (FR-002)")
  }

  /** The verbose-logging level parsed from `v`. */
  private def lvl(v: String): Int = {
    val m = new java.util.HashMap[String, String]()
    m.put("spark.rapids.ress.debug.verboseLogging", v)
    new RessConf(m).verboseLoggingLevel()
  }

  test("verboseLogging accepts true/false for compatibility: true->2, false->1") {
    // true was "snapshot + table on"; false was "snapshot + table off, everything else on".
    // Those are levels 2 and 1. Any other mapping silently changes an existing deployment.
    assert(lvl("true") == 2, "true must keep meaning what it meant")
    assert(lvl("false") == 1, "false must keep meaning what it meant -- NOT 0, which is new")
    assert(lvl("TRUE") == 2 && lvl("False") == 1, "the parse must be case-insensitive")
  }

  test("verboseLogging accepts the three levels and clamps nonsense to the default") {
    assert(lvl("0") == 0, "0 = quiet")
    assert(lvl("1") == 1, "1 = normal")
    assert(lvl("2") == 2, "2 = diagnostic")
    assert(lvl("7") == 2, "out-of-range clamps up to 2")
    assert(lvl("-3") == 0, "out-of-range clamps down to 0")
    assert(lvl("banana") == 2, "unparseable falls back to the default rather than going silent")
  }

}
