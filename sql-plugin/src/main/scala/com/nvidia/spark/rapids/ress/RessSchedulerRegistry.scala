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

import java.lang.ref.WeakReference
import java.util.concurrent.ConcurrentLinkedQueue

/**
 * The live reduce-fetch schedulers on this executor, so per-source progress can be observed.
 *
 * <p>Exists for SC-014/T088: `RessGauges` had only the three fetch-budget suppliers, so the spread
 * between the most- and least-advanced source was invisible and FR-041 fairness could not be
 * confirmed by instrumentation -- an unpopulated gauge reads exactly like a healthy one.
 *
 * <p>Entries are **weak**. A scheduler is unregistered by [[RessFetchScheduler.close]] on task
 * completion, but holding strong references would turn any missed close into an executor-lifetime
 * leak of a scheduler and everything it retains. Weak refs make the worst case a stale empty slot,
 * which is purged on the next read.
 */
object RessSchedulerRegistry {
  private val live = new ConcurrentLinkedQueue[WeakReference[RessFetchScheduler]]()

  def register(s: RessFetchScheduler): Unit = live.add(new WeakReference(s))

  def unregister(s: RessFetchScheduler): Unit = {
    val it = live.iterator()
    while (it.hasNext) {
      val r = it.next()
      val ref = r.get()
      if (ref == null || ref.eq(s)) it.remove()
    }
  }

  /** Live schedulers, purging any the GC has already reclaimed. */
  private def snapshot(): Seq[RessFetchScheduler] = {
    val out = Seq.newBuilder[RessFetchScheduler]
    val it = live.iterator()
    while (it.hasNext) {
      val ref = it.next().get()
      if (ref == null) it.remove() else out += ref
    }
    out.result()
  }

  def openSources: Int = snapshot().map(s => s.synchronized(s.openSources.size)).sum

  def starvedSources: Int = snapshot().map(s => s.synchronized(s.starvedSources.size)).sum

  /**
   * Worst per-source progress spread, in bytes: for each scheduler, the gap between its most- and
   * least-advanced OPEN source. This is the SC-014 fairness signal -- a fair reader keeps it small,
   * an unfair one lets one source race ahead while another sits idle.
   */
  def maxProgressSpreadBytes: Long = {
    val spreads = snapshot().map { s =>
      s.synchronized {
        val open = s.openSources
        if (open.size < 2) 0L
        else {
          val progress = s.perSourceProgress
          val vals = open.map(id => progress.getOrElse(id, 0L))
          vals.max - vals.min
        }
      }
    }
    if (spreads.isEmpty) 0L else spreads.max
  }

  /** Tests only: drop everything so a suite starts from a clean slate. */
  def resetForTests(): Unit = live.clear()

  /** Tests only: how many live schedulers are registered. */
  def liveCount: Int = snapshot().size
}
