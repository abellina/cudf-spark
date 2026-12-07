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

import java.io.File
import java.util.{Map => JMap, Optional, UUID}

import com.nvidia.spark.rapids.ress.{RessClient, RessIpc, RessRmmPool}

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
                                     ressClient: RessClient,
                                     ipcSocketDir: String) extends ShuffleExecutorComponents with Logging {

  /** Cached: true if RESS has imported our mempool fd. Set on first map task. */
  @volatile private var ipcBootstrapped: Boolean = false

  private def buildSocketPath(pid: Int, appHash: Int, execHash: Int): String = {
    val dir = new File(ipcSocketDir)
    if (!dir.isDirectory && !dir.mkdirs()) {
      throw new IllegalStateException(s"[RESS] failed to create IPC socket directory $dir")
    }
    if (!dir.isDirectory) {
      throw new IllegalStateException(s"[RESS] IPC socket path is not a directory: $dir")
    }
    val nonce = UUID.randomUUID().toString.replace("-", "")
    new File(dir, s"ress-ipcfd-$pid-$appHash-$execHash-$nonce.sock").getPath
  }

  /**
   * Bootstrap the GPU mempool IPC channel using the NVIDIA helper_multiprocess
   * SCM_RIGHTS pattern: pick an AF_UNIX socket path, tell RESS to bind a receiver
   * there (await ack), then sendmsg(SCM_RIGHTS) the pool fd to that path. RESS
   * recvs and imports asynchronously. Idempotent.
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
      val fd = ai.rapids.cudf.Cuda.memPoolExportToPosixFd(pool)
      val cudaDev = ai.rapids.cudf.Cuda.getDevice
      val pid = new java.io.File("/proc/self").getCanonicalFile.getName.toInt
      val appHash = ressClient.appId.hashCode & 0xffff
      val execHash = ressClient.execId.hashCode & 0xffff
      val socketPath = buildSocketPath(pid, appHash, execHash)
      logInfo(s"[RESS] OpenIpcPool app=${ressClient.appId} exec=${ressClient.execId} " +
        s"pid=$pid fd=$fd dev=$cudaDev " +
        s"pool=0x${java.lang.Long.toHexString(pool)} socket=$socketPath")
      ressClient.openIpcPool(socketPath, cudaDev).get()
      RessIpc.sendFdToPath(socketPath, fd)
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
