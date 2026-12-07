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

import scala.collection.mutable

import com.nvidia.spark.rapids.ShuffleCleanupManager

import org.apache.spark.internal.Logging
import org.apache.spark.scheduler.{SparkListener, SparkListenerEvent, SparkListenerJobStart,
  SparkListenerStageCompleted, SparkListenerStageSubmitted}
import org.apache.spark.sql.execution.SQLExecution
import org.apache.spark.sql.execution.ui.SparkListenerSQLExecutionEnd

/**
 * SparkListener that triggers RESS shuffle disk cleanup when a SQL execution completes.
 *
 * On JobStart: extracts the SQL execution ID from job properties and associates the
 * shuffle IDs (from ShuffleMapStage StageInfo entries) with that execution.
 * On SQLExecutionEnd: registers those shuffle IDs with ShuffleCleanupManager so that
 * the executor-side ShuffleCleanupEndpoint (which polls every second) can call
 * ressPushClient.removeShuffle() to delete the .cdata files.
 *
 * A shuffle whose map stage is still running when its execution ends is registered when that
 * stage completes instead: the execution can end first (sparkh NDS sf10k query93, spec 010 T270),
 * and cleaning up then removes the RESS map state under the running tasks.
 *
 * Note: placed in org.apache.spark.sql.rapids to access private[spark] shuffleDepId on StageInfo.
 */
class ShuffleCleanupListener extends SparkListener with Logging {

  private val tracker = new ShuffleCleanupTracker()

  private def register(ids: Seq[Int]): Unit = {
    val mgr = ShuffleCleanupManager.get
    if (mgr != null) ids.foreach(mgr.registerForCleanup)
  }

  override def onJobStart(jobStart: SparkListenerJobStart): Unit = {
    val executionIdOpt = Option(jobStart.properties)
      .flatMap(p => Option(p.getProperty(SQLExecution.EXECUTION_ID_KEY)))
      .flatMap(s => scala.util.Try(s.toLong).toOption)

    executionIdOpt.foreach { executionId =>
      val shuffleIds = jobStart.stageInfos.flatMap(_.shuffleDepId).toSet
      if (shuffleIds.nonEmpty) {
        logInfo(s"[RESS-CLEANUP] job ${jobStart.jobId} (execution $executionId) " +
          s"has ${shuffleIds.size} shuffle(s): ${shuffleIds.mkString(", ")}")
        tracker.jobStarted(executionId, shuffleIds)
      }
    }
  }

  override def onStageSubmitted(stageSubmitted: SparkListenerStageSubmitted): Unit = {
    stageSubmitted.stageInfo.shuffleDepId.foreach(tracker.mapStageSubmitted)
  }

  override def onStageCompleted(stageCompleted: SparkListenerStageCompleted): Unit = {
    stageCompleted.stageInfo.shuffleDepId.foreach { shuffleId =>
      val (ready, wasDeferred) = tracker.mapStageCompletedWithReason(shuffleId)
      if (ready.nonEmpty) {
        val why = if (wasDeferred) "deferred shuffle" else "shuffle of an already-ended execution"
        logInfo(s"[RESS-CLEANUP] map stage ${stageCompleted.stageInfo.stageId} for $why " +
          s"$shuffleId completed, registering it for cleanup")
        register(ready)
      }
    }
  }

  override def onOtherEvent(event: SparkListenerEvent): Unit = event match {
    case e: SparkListenerSQLExecutionEnd => onSQLExecutionEnd(e)
    case _ =>
  }

  private def onSQLExecutionEnd(event: SparkListenerSQLExecutionEnd): Unit = {
    val (ready, deferred) = tracker.executionEndedWithDeferred(event.executionId)
    if (ready.nonEmpty) {
      logInfo(s"[RESS-CLEANUP] SQL execution ${event.executionId} ended, registering " +
        s"${ready.size} shuffle(s) for cleanup: ${ready.mkString(", ")}")
      register(ready)
    }
    if (deferred.nonEmpty) {
      logInfo(s"[RESS-CLEANUP] SQL execution ${event.executionId} ended with map stages still " +
        s"running; deferring cleanup of ${deferred.mkString(", ")} until they complete")
    }
  }

  def shutdown(): Unit = register(tracker.drainAll())
}

/**
 * Bookkeeping for [[ShuffleCleanupListener]]: which shuffles each SQL execution produced, which
 * shuffles have a map stage running, and which ended executions are waiting on such a stage.
 */
private[rapids] class ShuffleCleanupTracker {
  private val executionShuffles = mutable.Map[Long, mutable.Set[Int]]()
  // shuffle id -> map stage attempts submitted and not yet completed
  private val runningMapStages = mutable.Map[Int, Int]()
  // shuffles of ended executions whose map stage was still running
  private val deferred = mutable.Set[Int]()
  // shuffles of ended executions: a map stage retried later rewrites files, so its completion
  // registers the shuffle again
  private val ended = mutable.Set[Int]()

  def jobStarted(executionId: Long, shuffleIds: Set[Int]): Unit = synchronized {
    executionShuffles.getOrElseUpdate(executionId, mutable.Set[Int]()) ++= shuffleIds
  }

  def mapStageSubmitted(shuffleId: Int): Unit = synchronized {
    runningMapStages(shuffleId) = runningMapStages.getOrElse(shuffleId, 0) + 1
  }

  /** A map stage for `shuffleId` completed; returns the shuffle if it is now ready for cleanup. */
  def mapStageCompleted(shuffleId: Int): Seq[Int] = mapStageCompletedWithReason(shuffleId)._1

  /**
   * A map stage for `shuffleId` completed; returns (the shuffle if it is now ready for cleanup,
   * whether it was deferred at execution end rather than already registered then).
   */
  def mapStageCompletedWithReason(shuffleId: Int): (Seq[Int], Boolean) = synchronized {
    val counted = runningMapStages.get(shuffleId) match {
      case Some(n) if n > 1 => runningMapStages(shuffleId) = n - 1; true
      case Some(_) => runningMapStages.remove(shuffleId); true
      case None => false  // no matching submit
    }
    if (!counted || runningMapStages.contains(shuffleId)) (Seq.empty, false)
    else if (deferred.remove(shuffleId)) (Seq(shuffleId), true)
    else if (ended.contains(shuffleId)) (Seq(shuffleId), false)
    else (Seq.empty, false)
  }

  /** The execution ended; returns its shuffles that are ready for cleanup now. */
  def executionEnded(executionId: Long): Seq[Int] = executionEndedWithDeferred(executionId)._1

  /** The execution ended; returns (ready now, deferred until their map stage completes). */
  def executionEndedWithDeferred(executionId: Long): (Seq[Int], Seq[Int]) = synchronized {
    val ids = executionShuffles.remove(executionId).map(_.toSeq).getOrElse(Seq.empty)
    val (running, ready) = ids.partition(runningMapStages.contains)
    deferred ++= running
    ended ++= ids
    (ready, running)
  }

  /** Every tracked or deferred shuffle, once (application shutdown). */
  def drainAll(): Seq[Int] = synchronized {
    val all = (executionShuffles.values.flatten ++ deferred).toSet.toSeq
    executionShuffles.clear()
    deferred.clear()
    ended.clear()
    all
  }
}
