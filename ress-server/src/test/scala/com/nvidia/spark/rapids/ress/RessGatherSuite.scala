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

import java.util.concurrent.{CompletableFuture, CountDownLatch, Executors, TimeUnit}
import java.util.concurrent.atomic.AtomicInteger

import scala.collection.JavaConverters._

import com.nvidia.spark.rapids.ress.handoff.RessGather
import org.scalatest.funsuite.AnyFunSuite

/**
 * Feature 003 US4 (T027) — the gather must hold NO pool thread while awaiting registrations.
 *
 * This is the property the old code violated: `emitExecutor.submit(...)` took a thread and then
 * parked it on `issued.get(gi2).get()` for the whole registration (median 81 ms per source, p95
 * 388), so emit was the one pool holding a thread per OPERATION instead of per step. These tests
 * pin the new behaviour on a real executor rather than on the shape of the source.
 *
 * Deliberately does NOT start a `RessShuffleService`: a second service in one JVM publishes a
 * global `RessConf` and its stop() terminates the static timeout scheduler, which breaks other
 * suites. `RessGather` is dependency-free precisely so this can be tested without one.
 */
class RessGatherSuite extends AnyFunSuite {

  private val TIMEOUT_S = 10L

  test("T027: the continuation executor keeps ALL its threads free while registrations are pending") {
    // One thread total. If the gather held it while awaiting -- as the old Future.get() did --
    // the marker below could never run.
    val exec = Executors.newFixedThreadPool(1)
    try {
      val pending = new CompletableFuture[String]()
      val continued = new CountDownLatch(1)
      RessGather.whenAllIssued(
        List[CompletableFuture[_]](pending).asJava, exec, _ => continued.countDown())

      val marker = new CountDownLatch(1)
      exec.execute(() => marker.countDown())
      assert(marker.await(TIMEOUT_S, TimeUnit.SECONDS),
        "the single continuation thread was occupied while a registration was still outstanding " +
          "-- that is exactly the thread-per-operation behaviour US4 removes")
      assert(continued.getCount == 1, "continuation must not fire before the future completes")

      pending.complete("done")
      assert(continued.await(TIMEOUT_S, TimeUnit.SECONDS), "continuation never fired")
    } finally exec.shutdownNow()
  }

  test("T027: the calling thread is not parked") {
    val exec = Executors.newFixedThreadPool(1)
    try {
      val pending = new CompletableFuture[String]()
      val t0 = System.nanoTime()
      RessGather.whenAllIssued(List[CompletableFuture[_]](pending).asJava, exec, _ => ())
      val elapsedMs = (System.nanoTime() - t0) / 1000000L
      assert(elapsedMs < 1000L,
        s"whenAllIssued must return immediately; took ${elapsedMs}ms")
      pending.complete("done")
    } finally exec.shutdownNow()
  }

  test("T027: the continuation runs exactly once, after ALL registrations complete") {
    val exec = Executors.newFixedThreadPool(4)
    try {
      val futures = (1 to 5).map(_ => new CompletableFuture[String]()).toList
      val runs = new AtomicInteger(0)
      val done = new CountDownLatch(1)
      RessGather.whenAllIssued(futures.asInstanceOf[List[CompletableFuture[_]]].asJava, exec,
        _ => { runs.incrementAndGet(); done.countDown() })

      futures.take(4).foreach(_.complete("x"))
      assert(!done.await(300, TimeUnit.MILLISECONDS),
        "continuation fired before every registration had completed")
      futures.last.complete("x")
      assert(done.await(TIMEOUT_S, TimeUnit.SECONDS), "continuation never fired")
      Thread.sleep(200)
      assert(runs.get == 1, s"continuation must run exactly once, ran ${runs.get} times")
    } finally exec.shutdownNow()
  }

  test("T027: a failed registration reaches the continuation instead of being swallowed") {
    val exec = Executors.newFixedThreadPool(2)
    try {
      val ok = new CompletableFuture[String]()
      val bad = new CompletableFuture[String]()
      @volatile var seen: Throwable = null
      val done = new CountDownLatch(1)
      RessGather.whenAllIssued(List[CompletableFuture[_]](ok, bad).asJava, exec,
        err => { seen = err; done.countDown() })

      ok.complete("x")
      bad.completeExceptionally(new IllegalStateException("registration blew up"))
      assert(done.await(TIMEOUT_S, TimeUnit.SECONDS), "continuation never fired")
      assert(seen != null, "a failed registration must surface to the continuation")
      // The old code let this out of Future.get() as an ExecutionException inside the try block;
      // losing it would strand the stream with no callback and no close.
      assert(Option(seen.getCause).getOrElse(seen).getMessage.contains("registration blew up"),
        s"the original failure must be reachable, got: $seen")
    } finally exec.shutdownNow()
  }

  test("T027: an empty registration set still dispatches the continuation") {
    val exec = Executors.newFixedThreadPool(1)
    try {
      val done = new CountDownLatch(1)
      RessGather.whenAllIssued(
        List.empty[CompletableFuture[_]].asJava, exec, err => {
          assert(err == null, s"empty set must not report a failure, got $err")
          done.countDown()
        })
      assert(done.await(TIMEOUT_S, TimeUnit.SECONDS),
        "an empty source list must not strand the stream")
    } finally exec.shutdownNow()
  }
}
