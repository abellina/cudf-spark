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
 * RESS reduce tasks queued for the GPU semaphore, in TaskPriority order (the order the semaphore
 * admits them). Lets the next `topK` queued tasks prefetch before they hold the GPU. A task's
 * `kick` (its reader's drive) runs when the task moves into the top K because a task ahead of it
 * left the queue, so its fetches start while it is still blocked on the semaphore.
 */
class RessPrefetchQueue(priorityOf: Long => Long) {
  private val queued = new ConcurrentHashMap[java.lang.Long, () => Unit]()

  def register(taskAttemptId: Long, kick: () => Unit): Unit =
    queued.put(java.lang.Long.valueOf(taskAttemptId), kick)

  def isQueued(taskAttemptId: Long): Boolean =
    queued.containsKey(java.lang.Long.valueOf(taskAttemptId))

  /** Queued tasks ahead of this one: higher priority, or equal priority and a lower task id. */
  def rank(taskAttemptId: Long): Int = {
    val mine = priorityOf(taskAttemptId)
    var n = 0
    queued.keySet().forEach { t =>
      val other = t.longValue()
      if (other != taskAttemptId) {
        val p = priorityOf(other)
        if (p > mine || (p == mine && other < taskAttemptId)) n += 1
      }
    }
    n
  }

  /** Remove the task (it acquired the GPU, or ended); then kick every task now in the top K. */
  def unregister(taskAttemptId: Long, topK: Int): Unit = {
    if (queued.remove(java.lang.Long.valueOf(taskAttemptId)) != null) {
      queued.forEach { (t, kick) =>
        if (rank(t.longValue()) < topK) {
          try kick() catch { case _: Throwable => () }
        }
      }
    }
  }
}

object RessPrefetchQueue {
  @volatile private var instance: RessPrefetchQueue = _
  def get(): RessPrefetchQueue = synchronized {
    if (instance == null) instance = new RessPrefetchQueue(tid => TaskPriority.getTaskPriority(tid))
    instance
  }
}
