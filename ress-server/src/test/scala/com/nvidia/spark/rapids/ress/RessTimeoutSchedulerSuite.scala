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

import java.util.concurrent.{CompletableFuture, TimeUnit}
import java.util.concurrent.TimeoutException

import org.scalatest.funsuite.AnyFunSuite

/**
 * Feature 002 US2 — the two timeout schedulers become one shared, registered, shut-down scheduler.
 *
 * Context for the design (research.md R2): Spark spends ZERO dedicated threads on request
 * timeouts. `TransportContext` installs a Netty `IdleStateHandler` built from
 * `TransportConf.connectionTimeoutMs()`, `TransportChannelHandler.userEventTriggered` reacts, and
 * the whole transport layer contains no `ScheduledExecutorService`. RESS cannot copy that directly
 * -- Spark times out an idle CHANNEL, RESS times out individual FUTURES, and
 * `RessMapOutputStore`'s readiness waits are attached to no channel at all. So the decision is
 * combine-two-into-one, not adopt-IdleStateHandler.
 */
class RessTimeoutSchedulerSuite extends AnyFunSuite {

  test("T011: a scheduled timeout still fires and completes the future exceptionally") {
    val f = new CompletableFuture[String]()
    RessFutures.orTimeout(f, 50, TimeUnit.MILLISECONDS)
    val ex = intercept[java.util.concurrent.ExecutionException](f.get(5, TimeUnit.SECONDS))
    assert(ex.getCause.isInstanceOf[TimeoutException],
      s"expected the timeout to complete the future exceptionally, got ${ex.getCause}")
  }

  test("T011: a future that completes in time is untouched by the timeout") {
    val f = new CompletableFuture[String]()
    RessFutures.orTimeout(f, 5, TimeUnit.SECONDS)
    f.complete("ok")
    assert(f.get(1, TimeUnit.SECONDS) == "ok", "a timely completion must not be disturbed")
  }

  test("cancelled timeouts are removed from the queue, not left to accumulate") {
    // Without setRemoveOnCancelPolicy(true) a ScheduledThreadPoolExecutor keeps cancelled tasks
    // queued until their scheduled time. Every operation that completes in time then leaves a dead
    // task behind: measured at 25,255 queued entries on one benchmark run before this was set.
    val before = RessFutures.TIMEOUT_SCHEDULER.getQueue.size()
    val futures = (1 to 200).map { _ =>
      val f = new CompletableFuture[String]()
      RessFutures.orTimeout(f, 60, TimeUnit.SECONDS)   // long timeout, completed immediately
      f.complete("done")
      f
    }
    futures.foreach(_.get(1, TimeUnit.SECONDS))
    Thread.sleep(200)   // cancellation is asynchronous via whenComplete
    val after = RessFutures.TIMEOUT_SCHEDULER.getQueue.size()
    assert(after - before < 100,
      s"200 timely completions should not leave ~200 cancelled tasks queued; queue went " +
        s"$before -> $after. setRemoveOnCancelPolicy(true) is what keeps this bounded.")
  }

}
