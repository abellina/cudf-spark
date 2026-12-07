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

import com.nvidia.spark.rapids.jni.TaskPriority

import org.apache.spark.internal.Logging

/**
 * Holder for the one reduce-fetch budget shared by every task in this executor.
 *
 * <p>Executor-wide by decision: a per-task budget would let N concurrent reducers each reserve the
 * full amount, which is not a bound at all. Ordering uses `TaskPriority.getTaskPriority`, the same
 * source `GpuSemaphore` orders on, so the two admission paths cannot invert each other.
 *
 * <p>The JNI call is confined to this object; `ExecutorRecvBudget` takes the priority function as a
 * parameter so it stays testable without the native library (FR-044).
 */
object RessReaderBudget extends Logging {

  @volatile private var instance: ExecutorRecvBudget = _

  /**
   * The one budget for this executor, sized by `spark.rapids.ress.reduce.budgetBytes`.
   *
   * <p>The limit comes from configuration, not from the first task to arrive. An earlier version
   * derived it from that task's `min(totalBytesAll, shuffleRecvMemorySize)`, which made the
   * executor-wide limit depend on which task happened to start first — different every run.
   */
  def executorBudget(limitBytes: Long): ExecutorRecvBudget = synchronized {
    if (instance == null) {
      val b = new ExecutorRecvBudget(limitBytes, tid => TaskPriority.getTaskPriority(tid))
      instance = b
      // T023/SC-014/FR-031. setFetchBudgetGauges had no callers, so its samplers never fired and
      // the reduce budget reported nothing -- which reads identically to "healthy".
      val mb = 1024L * 1024L
      com.nvidia.spark.rapids.ress.metrics.RessGauges.setFetchBudgetGauges(
        () => b.usedBytes / mb,
        () => b.limitBytes / mb,
        () => b.waiters)
      // Spec 009 US0. The gauges above surface only as NVTX counters in an nsys profile -- nowhere
      // an operator reading a stalled run will look. Register the budget's own state report so
      // [RESS_ACCT], the line that IS read during a stall, carries usage, holders, waiters and the
      // reconciliation delta. Without this the q58 stall was undiagnosable from a full capture.
      com.nvidia.spark.rapids.ress.metrics.RessGauges.setFetchBudgetReport(() => b.stateReport)
      // T088/SC-014: per-source progress, so FR-041 fairness is observable rather than assumed.
      com.nvidia.spark.rapids.ress.metrics.RessGauges.setFetchSourceGauges(
        () => RessSchedulerRegistry.openSources,
        () => RessSchedulerRegistry.starvedSources,
        () => RessSchedulerRegistry.maxProgressSpreadBytes / mb)
    } else if (instance.limitBytes != limitBytes) {
      // startupOnly, so this should not happen; say so rather than silently using the first value.
      logWarning(s"RESS reduce budget already sized at ${instance.limitBytes} bytes; ignoring " +
        s"request for $limitBytes. spark.rapids.ress.reduce.budgetBytes is startup-only.")
    }
    instance
  }

  /** Tests only: drop the singleton so a suite can start from a clean slate. */
  def resetForTests(): Unit = synchronized { instance = null }
}
