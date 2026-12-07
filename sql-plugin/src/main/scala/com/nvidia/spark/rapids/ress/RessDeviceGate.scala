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

import java.util.concurrent.ConcurrentHashMap

import com.nvidia.spark.rapids.jni.TaskPriority

/**
 * Two-gate admission, device side: an executor-wide device-byte budget that RESS reduce tasks
 * enter, in TaskPriority order, before they first use the GPU. A task reserves its stage's
 * measured per-task device footprint (the largest seen from a finished task of that stage), or
 * `defaultTaskBytes` before any task of the stage has finished, and holds it until it completes.
 *
 * <p>Ordering and the over-limit progress guarantee come from [[ExecutorRecvBudget]], used here
 * with a device-byte limit. An estimate larger than the whole gate is clamped to it.
 */
class RessDeviceGate(
    val limitBytes: Long,
    defaultTaskBytes: Long,
    priorityOf: Long => Long,
    bytesPerPartitionByte: Double = 0.0,
    minTaskBytes: Long = 0L,
    fixedRatio: Boolean = false) {
  private val budget = new ExecutorRecvBudget(limitBytes, priorityOf)
  private val admitted = ConcurrentHashMap.newKeySet[java.lang.Long]()
  private val waitingTasks = ConcurrentHashMap.newKeySet[java.lang.Long]()
  private val stageFootprint = new ConcurrentHashMap[java.lang.Integer, java.lang.Long]()
  /** Largest footprint / partition-bytes ratio seen per stage (size-based mode only). */
  private val stageRatio = new ConcurrentHashMap[java.lang.Integer, java.lang.Double]()

  def estimate(stageId: Int): Long = {
    val v = stageFootprint.get(Integer.valueOf(stageId))
    if (v == null) defaultTaskBytes else v.longValue()
  }

  /** Device bytes to reserve for a task of `stageId` reading `partitionBytes`. Size-based mode
   *  (bytesPerPartitionByte > 0): the stage's learned footprint ratio (or bytesPerPartitionByte
   *  before one task has finished) times the partition bytes, clamped to [minTaskBytes, gate].
   *  Otherwise the per-stage default / learned maximum footprint. */
  def estimate(stageId: Int, partitionBytes: Long): Long = {
    if (bytesPerPartitionByte <= 0.0 || partitionBytes < 0L) return estimate(stageId)
    val r = if (fixedRatio) null else stageRatio.get(Integer.valueOf(stageId))
    val ratio = if (r == null) bytesPerPartitionByte else r.doubleValue()
    math.min(limitBytes, math.max(minTaskBytes, (ratio * partitionBytes).toLong))
  }

  def isAdmitted(taskAttemptId: Long): Boolean =
    admitted.contains(java.lang.Long.valueOf(taskAttemptId))

  /** Record that this task will wait for admission (idempotent; no-op once admitted). */
  def registerWaiting(taskAttemptId: Long): Unit =
    if (!isAdmitted(taskAttemptId)) waitingTasks.add(java.lang.Long.valueOf(taskAttemptId))

  /** How many not-yet-admitted tasks are ahead of this one: higher priority, or equal priority and
   *  a lower task id. 0 is the next task to be admitted. */
  def prefetchRank(taskAttemptId: Long): Int = {
    val mine = priorityOf(taskAttemptId)
    var n = 0
    waitingTasks.forEach { t =>
      val other = t.longValue()
      if (other != taskAttemptId) {
        val p = priorityOf(other)
        if (p > mine || (p == mine && other < taskAttemptId)) n += 1
      }
    }
    n
  }

  /** Wait until admitted, highest priority first. While waiting, `onWait` runs every `pollMs` so
   *  the caller can keep issuing fetches as its prefetch allowance changes. Returns the bytes
   *  reserved, 0 if this task was already admitted (a second shuffle read in the same task). */
  def admit(taskAttemptId: Long, stageId: Int, onWait: () => Unit = () => (),
      pollMs: Long = 20L): Long = admit(taskAttemptId, stageId, -1L, onWait, pollMs)

  def admit(taskAttemptId: Long, stageId: Int, partitionBytes: Long): Long =
    admit(taskAttemptId, stageId, partitionBytes, () => (), 20L)

  def admit(taskAttemptId: Long, stageId: Int, partitionBytes: Long, onWait: () => Unit,
      pollMs: Long): Long = {
    if (isAdmitted(taskAttemptId)) return 0L
    val bytes = math.max(1L, math.min(estimate(stageId, partitionBytes), limitBytes))
    registerWaiting(taskAttemptId)
    try {
      while (!budget.tryAcquire(taskAttemptId, bytes)) {
        onWait()
        Thread.sleep(pollMs)
      }
      admitted.add(java.lang.Long.valueOf(taskAttemptId))
    } finally {
      waitingTasks.remove(java.lang.Long.valueOf(taskAttemptId))
    }
    bytes
  }

  /** Release the task's reservation; record its measured footprint when known (> 0). */
  def taskDone(taskAttemptId: Long, stageId: Int, footprintBytes: Long): Unit =
    taskDone(taskAttemptId, stageId, footprintBytes, -1L)

  def taskDone(taskAttemptId: Long, stageId: Int, footprintBytes: Long,
      partitionBytes: Long): Unit = {
    if (footprintBytes > 0L && partitionBytes > 0L) {
      stageRatio.merge(Integer.valueOf(stageId),
        java.lang.Double.valueOf(footprintBytes.toDouble / partitionBytes),
        (a: java.lang.Double, b: java.lang.Double) => java.lang.Double.valueOf(math.max(a, b)))
    }
    if (footprintBytes > 0L) {
      stageFootprint.merge(Integer.valueOf(stageId), java.lang.Long.valueOf(footprintBytes),
        (a: java.lang.Long, b: java.lang.Long) => java.lang.Long.valueOf(math.max(a, b)))
    }
    waitingTasks.remove(java.lang.Long.valueOf(taskAttemptId))
    admitted.remove(java.lang.Long.valueOf(taskAttemptId))
    budget.taskDone(taskAttemptId)
  }

  /** Give back the task's device reservation before it completes, keeping it admitted (a later
   *  read in the same task does not wait again). Called when the RESS writer first releases the
   *  GPU semaphore after committing a batch -- the point where a run's semaphore receive
   *  reservation was freed -- so a task that is only writing stops holding a slot a reading task
   *  needs. Idempotent; the completion-time taskDone still runs. */
  def releaseEarly(taskAttemptId: Long): Unit =
    if (isAdmitted(taskAttemptId)) budget.taskDone(taskAttemptId)

  def usedBytes: Long = budget.usedBytes
  def waiters: Int = budget.waiters
}

object RessDeviceGate {
  @volatile private var instance: RessDeviceGate = _

  /** The executor's gate. Sized by the first caller's configuration; later calls reuse it. */
  def get(limitBytes: Long, defaultTaskBytes: Long, bytesPerPartitionByte: Double = 0.0,
      minTaskBytes: Long = 0L, fixedRatio: Boolean = false): RessDeviceGate = synchronized {
    if (instance == null) {
      instance = new RessDeviceGate(limitBytes, defaultTaskBytes,
        tid => TaskPriority.getTaskPriority(tid), bytesPerPartitionByte, minTaskBytes, fixedRatio)
    }
    instance
  }

  /** Writer hook: no-op when the gate is not in use on this executor. */
  def releaseEarly(taskAttemptId: Long): Unit = {
    val g = instance
    if (g != null) g.releaseEarly(taskAttemptId)
  }
}
