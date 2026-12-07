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

package org.apache.spark.sql.rapids

import org.scalatest.funsuite.AnyFunSuite

/**
 * Spec 010 T270: a SQL execution can end while a map stage writing one of its shuffles is still
 * running (sparkh NDS sf10k, query93). Cleaning that shuffle up then removes the RESS map state
 * under the running tasks, which fail with "IPC map state already removed". A shuffle is cleaned
 * up only once its execution has ended and no map stage for it is running.
 */
class ShuffleCleanupTrackerSuite extends AnyFunSuite {

  test("shuffles with no running map stage are released when the execution ends") {
    val t = new ShuffleCleanupTracker()
    t.jobStarted(76L, Set(309, 310))
    assert(t.executionEnded(76L).toSet === Set(309, 310))
  }

  test("a shuffle whose map stage is still running is released when that stage completes") {
    val t = new ShuffleCleanupTracker()
    t.jobStarted(76L, Set(309, 310, 311))
    t.mapStageSubmitted(309)
    assert(t.executionEnded(76L).toSet === Set(310, 311))
    assert(t.mapStageCompleted(309) === Seq(309))
  }

  test("a map stage completing for a shuffle whose execution is still running releases nothing") {
    val t = new ShuffleCleanupTracker()
    t.jobStarted(1L, Set(5))
    t.mapStageSubmitted(5)
    assert(t.mapStageCompleted(5).isEmpty)
    assert(t.executionEnded(1L) === Seq(5))
  }

  test("a deferred shuffle waits for every running attempt of its map stage") {
    val t = new ShuffleCleanupTracker()
    t.jobStarted(2L, Set(7))
    t.mapStageSubmitted(7)
    t.mapStageSubmitted(7)
    assert(t.executionEnded(2L).isEmpty)
    assert(t.mapStageCompleted(7).isEmpty)
    assert(t.mapStageCompleted(7) === Seq(7))
    assert(t.mapStageCompleted(7).isEmpty)
  }

  test("a map stage retried after its execution ended is cleaned up again when it completes") {
    // The first cleanup removed the shuffle's files; the retried stage writes them again, so its
    // completion must register the shuffle again or those files are left on disk.
    val t = new ShuffleCleanupTracker()
    t.jobStarted(8L, Set(12))
    assert(t.executionEnded(8L) === Seq(12))
    t.mapStageSubmitted(12)
    assert(t.mapStageCompleted(12) === Seq(12))
  }

  test("a map stage retried while a deferred cleanup is pending releases the shuffle once") {
    val t = new ShuffleCleanupTracker()
    t.jobStarted(9L, Set(13))
    t.mapStageSubmitted(13)
    assert(t.executionEnded(9L).isEmpty)
    t.mapStageSubmitted(13)
    assert(t.mapStageCompleted(13).isEmpty)
    assert(t.mapStageCompleted(13) === Seq(13))
  }

  test("stage completion reports whether the shuffle was deferred or already registered") {
    val t = new ShuffleCleanupTracker()
    t.jobStarted(10L, Set(14, 15))
    t.mapStageSubmitted(14)
    assert(t.executionEndedWithDeferred(10L) === ((Seq(15), Seq(14))))
    assert(t.mapStageCompletedWithReason(14) === ((Seq(14), true)))
    t.mapStageSubmitted(15)
    assert(t.mapStageCompletedWithReason(15) === ((Seq(15), false)))
  }

  test("an unknown execution releases nothing") {
    val t = new ShuffleCleanupTracker()
    assert(t.executionEnded(99L).isEmpty)
  }

  test("drainAll returns tracked and deferred shuffles once") {
    val t = new ShuffleCleanupTracker()
    t.jobStarted(1L, Set(1, 2))
    t.jobStarted(3L, Set(4))
    t.mapStageSubmitted(4)
    t.executionEnded(3L)
    assert(t.drainAll().toSet === Set(1, 2, 4))
    assert(t.drainAll().isEmpty)
  }
}
