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

package com.nvidia.spark.rapids

import java.util.concurrent.{Executors, ScheduledExecutorService, TimeUnit}

import scala.collection.mutable.ArrayBuffer

import com.nvidia.spark.rapids.jni.RmmSpark

import org.apache.spark.SparkEnv
import org.apache.spark.api.plugin.PluginContext
import org.apache.spark.internal.Logging
import org.apache.spark.sql.rapids.{GpuShuffleEnv, ProxyRapidsShuffleInternalManagerBase,
  RapidsShuffleInternalManagerBase}
import org.apache.spark.sql.rapids.execution.TrampolineUtil

/**
 * Executor-side endpoint for shuffle cleanup coordination.
 *
 * This endpoint periodically polls the driver for shuffles that need cleanup,
 * performs the cleanup on the executor's MultithreadedShuffleBufferCatalog,
 * and reports statistics back to the driver.
 *
 * With a UCX reclaimer, it reclaims UCX shuffles from the shuffle buffer catalog instead.
 *
 * @param pluginContext the plugin context for RPC communication
 * @param pollIntervalMs interval between polls to driver (in milliseconds)
 * @param ucxReclaimer when set, the endpoint polls for UCX reclaims through it, in place of the
 *                     MULTITHREADED cleanup
 * @param executorService runs the polls, by default on one daemon thread on the executor's GPU
 */
class ShuffleCleanupEndpoint(
    pluginContext: PluginContext,
    pollIntervalMs: Long = 1000,
    ucxReclaimer: Option[UcxCatalogReclaimer] = None,
    executorService: ScheduledExecutorService = ShuffleCleanupEndpoint.newPollThread())
  extends Logging with AutoCloseable {

  private val executorId: String = pluginContext.executorID()

  private val pollTask = new Runnable {
    override def run(): Unit = {
      try {
        ucxReclaimer match {
          case Some(reclaimer) => reclaimer.poll(executorId, pluginContext.ask, () => closed)
          case None => pollAndCleanup()
        }
      } catch {
        // close() interrupts a poll that outlives its wait, and the pool is ending then
        case _: InterruptedException =>
          Thread.currentThread().interrupt()
        case e: Exception =>
          logWarning("Error during shuffle cleanup poll", e)
        // a throwable that leaves a periodic task ends it for good, and its future keeps the
        // throwable unread
        case t: Throwable =>
          logError(s"Shuffle cleanup polling on executor $executorId stops after a fatal error",
            t)
          throw t
      }
    }
  }

  @volatile private var shutdownHookAdded = false
  @volatile private var closed = false
  // Removable ref for the ordered ShutdownHookManager hook (see start()).
  @volatile private var shutdownHookRef: AnyRef = _

  /** Whether `start` added the JVM shutdown hook, for tests. */
  private[rapids] def isShutdownHookAdded: Boolean = shutdownHookAdded

  /**
   * Start the periodic polling for shuffle cleanup.
   */
  def start(): Unit = {
    logInfo(s"Starting ShuffleCleanupEndpoint on executor $executorId " +
      s"with poll interval ${pollIntervalMs}ms")
    executorService.scheduleWithFixedDelay(
      pollTask,
      pollIntervalMs, // initial delay
      pollIntervalMs,
      TimeUnit.MILLISECONDS)
    
    // Add shutdown hook to ensure finalCleanup is called on JVM termination. A UCX endpoint has
    // no final cleanup, so it adds no hook.
    //
    // The hook is registered with Spark's ShutdownHookManager, which runs hooks in priority
    // order, not with Runtime.addShutdownHook, whose hooks run concurrently. finalCleanup frees
    // RESS blocks into the pageable pool, which the native memory teardown hook (priority 20)
    // releases. Priority 25 runs this hook first.
    synchronized {
      if (!shutdownHookAdded && ucxReclaimer.isEmpty) {
        shutdownHookAdded = true
        shutdownHookRef = TrampolineUtil.addShutdownHook(25, new Runnable {
          override def run(): Unit = {
            if (!closed) {
              logInfo("Shutdown hook triggered, performing final cleanup")
              try {
                finalCleanup()
              } catch {
                case e: Exception =>
                  logWarning("Error during shutdown hook cleanup", e)
              }
            }
          }
        })
      }
    }
  }

  /**
   * Poll driver for shuffles to clean up and process them.
   */
  private def pollAndCleanup(): Unit = {
    // Ask driver for shuffles that need cleanup
    val response = pluginContext.ask(RapidsShuffleCleanupPollMsg(executorId))

    response match {
      case RapidsShuffleCleanupResponseMsg(shuffleIds) if shuffleIds.nonEmpty =>
        logInfo(s"[RESS-CLEANUP] Received ${shuffleIds.length} shuffles to clean up: " +
          s"${shuffleIds.mkString(", ")}")
        processCleanup(shuffleIds)

      case RapidsShuffleCleanupResponseMsg(_) =>
        // No shuffles to clean up
        logTrace("No shuffles to clean up")

      case other =>
        logWarning(s"Unexpected response from driver: $other")
    }
  }

  /**
   * Process cleanup for the given shuffle IDs and report statistics.
   */
  private def processCleanup(shuffleIds: Array[Int]): Unit = {
    val catalog = GpuShuffleEnv.getMultithreadedCatalog
    val statsBuffer = new ArrayBuffer[ShuffleCleanupStats]()

    shuffleIds.foreach { shuffleId =>
      try {
        val stats = catalog.flatMap(_.unregisterShuffle(shuffleId))
        unregisterShuffleManager(shuffleId)
        stats match {
          case Some(s) =>
            logDebug(s"Cleaned up shuffle $shuffleId: " +
              s"bytesFromMemory=${s.bytesFromMemory}, bytesFromDisk=${s.bytesFromDisk}")
            statsBuffer += s
          case None =>
            // This executor either did not have multithreaded catalog data for
            // this shuffle, or the catalog is not enabled. Still report zero
            // stats so the driver knows this cleanup request was processed.
            if (catalog.isEmpty) {
              logDebug("MultithreadedShuffleBufferCatalog not available for " +
                s"shuffle $shuffleId; cleaned up via shuffle manager only")
            } else {
              logDebug(s"No data for shuffle $shuffleId on this executor")
            }
            // Report zero stats so driver knows we processed it
            statsBuffer += ShuffleCleanupStats(shuffleId, 0, 0)
        }
      } catch {
        case e: Exception =>
          logWarning(s"Failed to clean up shuffle $shuffleId", e)
          // Report zero stats on error
          statsBuffer += ShuffleCleanupStats(shuffleId, 0, 0)
      }
    }

    if (statsBuffer.nonEmpty) {
      reportStats(statsBuffer.toArray)
    }
  }

  /**
   * Route cleanup through the active RAPIDS shuffle manager as well as the
   * multithreaded catalog. This is what reaches the RESS removeBlocks path.
   */
  private def unregisterShuffleManager(shuffleId: Int): Unit = {
    try {
      val env = SparkEnv.get
      if (env == null || env.shuffleManager == null) {
        logDebug(s"Shuffle manager not available for cleanup of shuffle $shuffleId")
        return
      }
      env.shuffleManager match {
        case proxy: ProxyRapidsShuffleInternalManagerBase =>
          proxy.getRealImpl match {
            case rapids: RapidsShuffleInternalManagerBase =>
              rapids.unregisterShuffle(shuffleId)
            case other =>
              logDebug(s"Skipping shuffle manager cleanup for shuffle $shuffleId; " +
                s"unexpected real shuffle manager ${other.getClass}")
          }
        case rapids: RapidsShuffleInternalManagerBase =>
          rapids.unregisterShuffle(shuffleId)
        case other =>
          logDebug(s"Skipping shuffle manager cleanup for shuffle $shuffleId; " +
            s"unexpected shuffle manager ${other.getClass}")
      }
    } catch {
      case e: Exception =>
        logWarning(s"Failed to unregister shuffle $shuffleId from shuffle manager", e)
    }
  }

  /**
   * Report cleanup statistics to driver.
   */
  private def reportStats(stats: Array[ShuffleCleanupStats]): Unit = {
    try {
      val nonZeroStats = stats.filter(s => s.bytesFromMemory > 0 || s.bytesFromDisk > 0)
      if (nonZeroStats.nonEmpty) {
        logDebug(s"Reporting cleanup stats to driver for ${nonZeroStats.length} shuffle(s)")
      }
      pluginContext.send(RapidsShuffleCleanupStatsMsg(executorId, stats))
    } catch {
      case e: Exception =>
        logWarning("Failed to report cleanup stats to driver", e)
    }
  }

  override def close(): Unit = {
    if (closed) {
      return
    }
    closed = true
    logInfo(s"Shutting down ShuffleCleanupEndpoint on executor $executorId")

    // Deregister the ordered shutdown hook -- we clean up synchronously below while
    // RMM is still alive. removeShutdownHook throws if the JVM is already inside
    // shutdown; in that case the hook's own `closed` guard makes it a no-op.
    val hookRef = shutdownHookRef
    if (hookRef != null) {
      try {
        TrampolineUtil.removeShutdownHook(hookRef)
      } catch {
        case _: Throwable => // already shutting down; `closed` guard handles it
      }
      shutdownHookRef = null
    }

    // Stop the scheduled polling first
    executorService.shutdown()

    // Perform a final cleanup of any remaining data in the catalog
    // This ensures no data is left behind when executor shuts down
    try {
      // UCX mode builds no multithreaded catalog, so a UCX endpoint has no final cleanup
      if (ucxReclaimer.isEmpty) {
        finalCleanup()
      }
    } catch {
      case e: Exception =>
        logWarning("Error during final shuffle cleanup", e)
    }

    if (ucxReclaimer.isDefined) {
      awaitPollThreadThroughInterrupts()
    } else {
      // MULTITHREADED's endpoint closes after device shutdown, so its wait guards no free, and
      // an interrupt may end it
      try {
        if (!executorService.awaitTermination(ShuffleCleanupEndpoint.CLOSE_WAIT_SECONDS,
            TimeUnit.SECONDS)) {
          executorService.shutdownNow()
        }
      } catch {
        case _: InterruptedException =>
          executorService.shutdownNow()
      }
    }
  }

  /**
   * Waits up to `CLOSE_WAIT_SECONDS` for the poll thread to end, and then stops it. A UCX reclaim
   * frees no further buffer once `closed` is set, so this waits for one free or one ask at most.
   * An interrupt does not end the wait, since the UCX endpoint closes right before device
   * shutdown, which must not overlap a free. The interrupt status is restored after.
   */
  private def awaitPollThreadThroughInterrupts(): Unit = {
    val deadline =
      System.nanoTime() + TimeUnit.SECONDS.toNanos(ShuffleCleanupEndpoint.CLOSE_WAIT_SECONDS)
    var terminated = false
    var interrupted = false
    while (!terminated && deadline - System.nanoTime() > 0) {
      try {
        terminated = executorService.awaitTermination(deadline - System.nanoTime(),
          TimeUnit.NANOSECONDS)
      } catch {
        case _: InterruptedException => interrupted = true
      }
    }
    if (!terminated) {
      executorService.shutdownNow()
    }
    if (interrupted) {
      Thread.currentThread().interrupt()
    }
  }

  /**
   * Returns the active RAPIDS shuffle manager if available.
   */
  private def getRapidsShuffleManager(): Option[RapidsShuffleInternalManagerBase] = {
    Option(SparkEnv.get).flatMap { env =>
      env.shuffleManager match {
        case proxy: ProxyRapidsShuffleInternalManagerBase =>
          proxy.getRealImpl match {
            case rapids: RapidsShuffleInternalManagerBase => Some(rapids)
            case _ => None
          }
        case rapids: RapidsShuffleInternalManagerBase => Some(rapids)
        case _ => None
      }
    }
  }

  /**
   * Perform final cleanup of all shuffles at executor shutdown.
   * Handles both multithreaded-catalog (skipMerge) and RESS modes.
   */
  private def finalCleanup(): Unit = {
    val catalog = GpuShuffleEnv.getMultithreadedCatalog

    val shuffleIds: Seq[Int] = catalog match {
      case Some(mtCatalog) =>
        mtCatalog.getActiveShuffleIds.toSeq
      case None =>
        // RESS mode: get tracked shuffle IDs directly from the shuffle manager
        getRapidsShuffleManager()
          .map(_.getRegisteredShuffleIds())
          .getOrElse(Seq.empty[Int])
    }

    if (shuffleIds.isEmpty) {
      logDebug("No active shuffles to clean up during shutdown")
      return
    }

    logInfo(s"[RESS-CLEANUP] Final cleanup: cleaning ${shuffleIds.length} shuffle(s): " +
      shuffleIds.mkString(", "))
    val statsBuffer = new ArrayBuffer[ShuffleCleanupStats]()

    shuffleIds.foreach { shuffleId =>
      try {
        catalog.foreach { mtCatalog =>
          val stats = mtCatalog.unregisterShuffle(shuffleId)
          stats.foreach { s =>
            logDebug(s"Final cleanup: shuffle $shuffleId - " +
              s"bytesFromMemory=${s.bytesFromMemory}, bytesFromDisk=${s.bytesFromDisk}")
            statsBuffer += s
          }
        }
        unregisterShuffleManager(shuffleId)
      } catch {
        case e: Exception =>
          logWarning(s"Failed to clean up shuffle $shuffleId during shutdown", e)
      }
    }

    // Report final stats to driver (best effort)
    if (statsBuffer.nonEmpty) {
      val nonZeroStats = statsBuffer.filter(s => s.bytesFromMemory > 0 || s.bytesFromDisk > 0)
      if (nonZeroStats.nonEmpty) {
        try {
          logInfo(s"Reporting final cleanup stats for ${nonZeroStats.size} shuffle(s)")
          pluginContext.send(RapidsShuffleCleanupStatsMsg(executorId, nonZeroStats.toArray))
        } catch {
          case e: Exception =>
            logWarning("Failed to report final cleanup stats to driver", e)
        }
      }
    }
  }
}

object ShuffleCleanupEndpoint {
  /** How long `close()` waits for the poll thread to end. */
  private[rapids] val CLOSE_WAIT_SECONDS = 5L

  private def newPollThread(): ScheduledExecutorService =
    Executors.newSingleThreadScheduledExecutor(
      GpuDeviceManager.wrapThreadFactory(
        new ThreadFactoryBuilder()
          .setNameFormat("rapids-shuffle-cleanup")
          .setDaemon(true)
          .build(),
        null,
        () => RmmSpark.removeAllCurrentThreadAssociation()))
}
