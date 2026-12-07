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

/** Every pool built through RessPools is registered and appears in the snapshot. */
class RessPoolRegistrySuite extends AnyFunSuite {

  test("T003: a single-thread SCHEDULED pool is observable") {
    val name = "t003-scheduled"
    val exec = RessPools.newScheduled(name, "t003")
    try {
      assert(RessPools.snapshot().contains(name), "snapshot=" + RessPools.snapshot())
    } finally exec.shutdownNow()
  }

  test("T004: a fixed pool is observable and names its threads threadName-N") {
    val name = "t004-fixed"
    val exec = RessPools.newFixed(name, 2, "t004")
    try {
      assert(RessPools.snapshot().contains(name), "snapshot=" + RessPools.snapshot())
      val threadName = exec.submit(new java.util.concurrent.Callable[String] {
        override def call(): String = Thread.currentThread().getName
      }).get()
      assert(threadName.startsWith("t004-"), s"thread name was $threadName")
    } finally exec.shutdownNow()
  }

  test("registering a second live pool under the same name throws") {
    val name = "dup-live"
    val first = RessPools.newFixed(name, 1, "dup1")
    try {
      val ex = intercept[IllegalStateException](RessPools.newFixed(name, 1, "dup2"))
      assert(ex.getMessage.contains(name), ex.getMessage)
    } finally first.shutdownNow()
  }

  test("a pool leaves the registry when it terminates, and its name can be reused") {
    val name = "dup-reuse"
    val first = RessPools.newFixed(name, 1, "reuse1")
    first.shutdownNow()
    assert(first.awaitTermination(5, java.util.concurrent.TimeUnit.SECONDS))
    assert(!RessPools.snapshot().contains(name + ":"), "snapshot=" + RessPools.snapshot())
    val second = RessPools.newFixed(name, 1, "reuse2")
    try assert(RessPools.snapshot().contains(name + ":"), "snapshot=" + RessPools.snapshot())
    finally second.shutdownNow()
  }

}
