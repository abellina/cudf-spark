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

import java.util.{HashMap => JHashMap}

import scala.collection.JavaConverters._

import org.scalatest.funsuite.AnyFunSuite

/**
 * Feature 004 US3 (T044) — unrecognised options must be REPORTED, never silently ignored.
 *
 * Constitution Principle IV. Before this existed, a misspelled key was accepted in silence and the
 * intended setting simply did not apply. That is not hypothetical: spec 001 records
 * `peerStreamsPerFetch=8` being "accepted and had no effect twice, costing two build-and-measure
 * cycles and two rounds of meaningless cluster numbers", and this config surface contains
 * `serverThreads` and `serveThreads`, which differ by one letter and tune different subsystems.
 *
 * These tests take no GPU and start no service, so they cannot be canceled and cannot disturb the
 * global timeout-scheduler state other suites depend on.
 */
class RessConfSuite extends AnyFunSuite {

  private def conf(pairs: (String, String)*): JHashMap[String, String] = {
    val m = new JHashMap[String, String]()
    pairs.foreach { case (k, v) => m.put(k, v) }
    m
  }

  test("T044: a misspelled RESS option is reported as unrecognized") {
    val bad = "spark.rapids.ress.serveThreadz"
    val unknown = RessConf.unrecognizedKeys(conf(bad -> "64")).asScala
    assert(unknown.contains(bad),
      s"a misspelled option must be reported, not silently ignored; got: $unknown")
  }

  test("T044: a real RESS option is NOT reported") {
    val good = "spark.rapids.ress.serveThreads"
    val unknown = RessConf.unrecognizedKeys(conf(good -> "64")).asScala
    assert(unknown.isEmpty,
      s"'$good' is read by RessConf and must not be flagged; got: $unknown")
  }

  test("T044: non-RESS keys are left alone") {
    val unknown = RessConf.unrecognizedKeys(
      conf("spark.executor.cores" -> "16", "spark.rapids.sql.enabled" -> "true")).asScala
    assert(unknown.isEmpty, s"only the spark.rapids.ress.* namespace is ours; got: $unknown")
  }

  test("T044: a null config is tolerated") {
    assert(RessConf.unrecognizedKeys(null).asScala.isEmpty)
  }

  test("the disk sink defaults to 128 threads and honors an explicit setting") {
    // sparkh NDS-H (spec 010 T269, f55/f57): at 32 threads drains waited for a pool thread while
    // other threads were blocked on a batch's file lock; 128 cut the mean drain backlog about 4x
    // with no Power change.
    assert(new RessConf(conf()).diskSinkThreads() === 128)
    assert(new RessConf(conf("spark.rapids.ress.diskSinkThreads" -> "32")).diskSinkThreads() === 32)
  }

  // T222 -- every ingest borrow is a preferPinned allocation from the PinnedMemoryPool arena, so
  // an ingest budget above the pinned pool admits work that arena cannot serve and the excess is
  // served from pageable host memory the pool does not account for. The old fixed 6g default
  // admitted three times the 2g pinned pool.

  test("the ingest budget defaults to the pinned pool size") {
    val c = new RessConf(conf())
    assert(c.ingestBudgetBytes() === c.pinnedPoolSize())
  }

  test("the ingest budget follows an explicitly sized pinned pool") {
    val c = new RessConf(conf("spark.rapids.ress.pinnedPoolSize" -> "4g"))
    assert(c.pinnedPoolSize() === 4L * 1024 * 1024 * 1024)
    assert(c.ingestBudgetBytes() === c.pinnedPoolSize())
  }

  test("an explicit ingest budget still wins over the default") {
    val c = new RessConf(conf(
      "spark.rapids.ress.pinnedPoolSize" -> "2g",
      "spark.rapids.ress.ingestBudgetBytes" -> "6g"))
    assert(c.ingestBudgetBytes() === 6L * 1024 * 1024 * 1024)
    assert(c.ingestBudgetBytes() > c.pinnedPoolSize())
  }
}
