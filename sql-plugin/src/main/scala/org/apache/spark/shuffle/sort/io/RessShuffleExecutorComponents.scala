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

package org.apache.spark.shuffle.sort.io

import java.util.{Map => JMap, Optional}

import com.nvidia.spark.rapids.jni.IpcMemUtils
import com.nvidia.spark.rapids.ress.{RessClient, RessRmmPool}

import org.apache.spark.TaskContext
import org.apache.spark.internal.Logging
import org.apache.spark.shuffle.api.{ShuffleExecutorComponents, ShuffleMapOutputWriter, SingleSpillShuffleMapOutputWriter}

/**
 * ShuffleExecutorComponents that routes map output to RESS via RessClient.
 *
 * One instance is held per executor (shared across all map tasks on that executor).
 * RessClient owns the underlying connection and background push threads.
 */
class RessShuffleExecutorComponents(
                                     ressClient: RessClient) extends ShuffleExecutorComponents with Logging {

  /** Cached: true if RESS has imported our mempool fd. Set on first map task. */
  @volatile private var ipcBootstrapped: Boolean = false

  /**
   * Hand RESS this executor's GPU mempool. OpenIpcPool goes over the RESS RPC (authenticated
   * when spark.authenticate is on) and returns a one-time nonce and RESS's fd socket path; the
   * exported pool fd is then sent to that socket with the nonce, and RESS imports it only for
   * this registration. RESS imports asynchronously. Idempotent.
   */
  def bootstrapIpcOnce(): Unit = if (!ipcBootstrapped) synchronized {
    if (!ipcBootstrapped) {
      if (!ressClient.requiresIpcPoolBootstrap()) {
        logInfo(s"[RESS_LOCAL] direct in-process client; skipping IPC pool fd bootstrap " +
          s"app=${ressClient.appId} exec=${ressClient.execId}")
        ipcBootstrapped = true
        return
      }
      // The pool RMM allocates from, not the device default pool (cudaDeviceGetMemPool), which
      // is left untouched. RMM ties the pool's lifecycle to the executor process, so its pages
      // are released when the executor exits.
      val pool = RessRmmPool.exportablePoolHandle()
      if (pool == 0L) {
        throw new IllegalStateException(
          "[RESS] no RMM async-IPC pool handle. Did you set " +
          "spark.rapids.memory.gpu.pool=async-ipc?")
      }
      val cudaDev = ai.rapids.cudf.Cuda.getDevice
      val ack = ressClient.openIpcPool(cudaDev).get()
      // Exported after the reply, so a failed OpenIpcPool leaves no fd open. sendFd closes it
      // once RESS holds its own copy; a failed send leaves it open, so it is closed here.
      val fd = ai.rapids.cudf.Cuda.memPoolExportToPosixFd(pool)
      logInfo(s"[RESS] OpenIpcPool app=${ressClient.appId} exec=${ressClient.execId} " +
        s"fd=$fd dev=$cudaDev pool=0x${java.lang.Long.toHexString(pool)} socket=${ack.socketPath}")
      try {
        IpcMemUtils.sendFd(ack.socketPath, ack.nonce, fd)
      } catch {
        case t: Throwable =>
          try {
            IpcMemUtils.closeFd(fd)
          } catch {
            case c: Throwable => t.addSuppressed(c)
          }
          throw t
      }
      ipcBootstrapped = true
    }
  }

  override def initializeExecutor(
      appId: String,
      execId: String,
      extraConfigs: JMap[String, String]): Unit = {}

  override def createMapOutputWriter(
      shuffleId: Int,
      mapTaskId: Long,
      numPartitions: Int): ShuffleMapOutputWriter = {
    // taskAttemptId, not attemptNumber: attemptNumber is taskAttempts(index).size inside one
    // TaskSetManager, and a stage re-run builds a new one, so it restarts at 0. Two attempts of
    // the same map would then compare equal and the later one would silently adopt the earlier
    // one's state. taskAttemptId is monotonic for the whole application.
    val attemptId = TaskContext.get().taskAttemptId()
    new RessShuffleMapOutputWriter(shuffleId, mapTaskId, attemptId,
      numPartitions, ressClient, this)
  }

  override def createSingleFileMapOutputWriter(
      shuffleId: Int,
      mapId: Long): Optional[SingleSpillShuffleMapOutputWriter] = {
    Optional.empty[SingleSpillShuffleMapOutputWriter]()
  }
}
