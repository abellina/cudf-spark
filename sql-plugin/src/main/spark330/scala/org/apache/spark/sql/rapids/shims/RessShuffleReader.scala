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

/*** spark-rapids-shim-json-lines
{"spark":["330","350","400","420"],"carryForward":"all"}
spark-rapids-shim-json-lines ***/
package org.apache.spark.sql.rapids.shims


import scala.collection.mutable.ArrayBuffer

import ai.rapids.cudf.{Cuda, DeviceMemoryBuffer, HostMemoryBuffer, NvtxColor, NvtxRange}
import com.nvidia.spark.rapids.ress.RessReaderBudget
import com.nvidia.spark.rapids.{GpuColumnVector, GpuSemaphore, RapidsConf,
  RmmRapidsRetryIterator, SpillableBuffer, SpillPriorities}
import com.nvidia.spark.rapids.Arm.withResource
import com.nvidia.spark.rapids.jni.kudo.KudoGpuSerializer

import org.apache.spark.{InterruptibleIterator, MapOutputTracker, SparkEnv, TaskContext}
import org.apache.spark.internal.Logging
import org.apache.spark.shuffle.{FetchFailedException, ShuffleReader, ShuffleReadMetricsReporter}
import org.apache.spark.shuffle.sort.io.RessShuffleExecutorComponents
import org.apache.spark.sql.rapids.{
  ProxyRapidsShuffleInternalManagerBase,
  RapidsShuffleInternalManagerBase,
  ShuffleHandleWithMetrics
}
import org.apache.spark.sql.types.DataType
import org.apache.spark.sql.vectorized.ColumnarBatch
import org.apache.spark.storage.{BlockId, BlockManager, BlockManagerId, ShuffleBlockId}
import org.apache.spark.util.CompletionIterator

/**
 * RESS reducer-side reader using the callback-driven fetch-handoff protocol.
 *
 * <p>Replaces the per-block stream-fetching reader that previously sat under
 * this name. The new path:
 *
 *  1. Asks the executor's LOCAL RESS NM, via the RESS handoff client connection,
 *     for the entire (map, reduce-range) request in one
 *     {@code FetchAndDecodeRequest}. Block routing to the source NM is the
 *     server's responsibility — the local NM either has the bytes (push or
 *     local-owned, fetches from peer over existing TCP), or replies NOT_READY
 *     for the reducer to retry.
 *  2. Receives {@code BatchReady} with the total pinned-host byte count and
 *     the kudo-data / offsets layout.
 *  3. Acquires the GPU semaphore, allocates a single RMM device buffer of
 *     {@code actualBytes}, and passes its device pointer to RessClient.
 *     RessClient owns CUDA IPC pointer export and sends AcceptIntoRequest.
 *  4. RESS H2Ds the pinned buffer in (one cudaMemcpy) and replies OK.
 *  5. Reader slices the device buffer into the data section (first dataLen
 *     bytes) and the offsets section (remaining bytes), feeds both to
 *     {@code KudoGpuSerializer.assembleFromDeviceRaw}, and yields the
 *     resulting {@code ColumnarBatch}.
 *
 * <p>The server can return multiple {@code BatchReady} chunks for one task-wide
 * stream. The reader decodes those chunks in a tight loop, keeping fetch-next
 * prefetches ahead of the current H2D/assemble step, then returns an iterator
 * over the materialized batches.
 */
class RessShuffleReader[K, C](
    startMapIndex: Int,
    endMapIndex: Int,
    startPartition: Int,
    endPartition: Int,
    handle: ShuffleHandleWithMetrics[K, C, C],
    context: TaskContext,
    readMetrics: ShuffleReadMetricsReporter,
    maxBytesInFlight: Long,
    blockManager: BlockManager = SparkEnv.get.blockManager,
    mapOutputTracker: MapOutputTracker = SparkEnv.get.mapOutputTracker,
    canUseBatchFetch: Boolean = false,
    numReaderThreads: Int = 0)
    extends ShuffleReader[K, C] with Logging {

  private val dataTypes: Array[DataType] = handle.dependency.sparkTypes
  private val appId = SparkEnv.get.conf.getAppId
  private val execId = SparkEnv.get.executorId
  private val shuffleId = handle.shuffleId
  private val rapidsConf = new RapidsConf(SparkEnv.get.conf)

  /** Local-NM push-client connection. Same instance the writer uses.
   *
   *  EMR (and most non-Databricks paths) load the shim class
   *  {@code com.nvidia.spark.rapids.sparkXYZ.RapidsShuffleManager}, which
   *  extends {@link ProxyRapidsShuffleInternalManagerBase} and holds the
   *  real {@link RapidsShuffleInternalManagerBase} reachable via
   *  {@code getRealImpl}. Both cases are accepted.
   */
  private val rapidsMgr: RapidsShuffleInternalManagerBase = {
    SparkEnv.get.shuffleManager match {
      case proxy: ProxyRapidsShuffleInternalManagerBase =>
        proxy.getRealImpl match {
          case rapids: RapidsShuffleInternalManagerBase => rapids
          case other =>
            throw new IllegalStateException(
              s"[RESS_HANDOFF] proxy.getRealImpl returned ${other.getClass}")
        }
      case rapids: RapidsShuffleInternalManagerBase => rapids
      case other =>
        throw new IllegalStateException(
          s"[RESS_HANDOFF] unexpected shuffle manager: ${other.getClass}")
    }
  }
  private val pushClient = rapidsMgr.maybeRessClient.getOrElse(
    throw new IllegalStateException(
      "[RESS_HANDOFF] reader requires spark.rapids.ress.enabled=true"))

  // The reduce side hands RESS a destination device pointer via acceptInto, which
  // requires this executor's mempool to have been exported to a shareable handle
  // first; without it cudaMemPoolExportPointer fails with cudaErrorInvalidValue.
  // bootstrapIpcOnce was previously reached only from the map-output writer's
  // commitViaIpc, so an executor whose first RESS operation is a fetch could never
  // run it: the fetch feeding the write failed before the write could commit.
  // Idempotent and @volatile-guarded, so later readers pay only a volatile read.
  rapidsMgr.execComponents.foreach {
    case ress: RessShuffleExecutorComponents => ress.bootstrapIpcOnce()
    case _ => ()
  }
  /** This executor's local RESS NM identity, used to mark which blocks can be
   *  served directly by the local RESS NM and which blocks need server-side
   *  proxy fetch from a peer NM. */
  private val localBmId: Option[BlockManagerId] = rapidsMgr.ressBlockManagerId

  private case class RequestInputs(
      mapIds: Array[Long],
      reduceIds: Array[Array[Int]],
      sourceHosts: Array[String],
      sourcePorts: Array[Int],
      sourceCount: Int,
      totalBytes: Long)


  /** One RequestInputs per source (BlockManagerId): each becomes its OWN independent
   *  single-source stream on the server (no cross-source multiplexing). */
  private def buildPerSourceInputs(): Array[RequestInputs] = {
    val blocksByAddress = mapOutputTracker.getMapSizesByExecutorId(
        shuffleId, startMapIndex, endMapIndex, startPartition, endPartition)
    val out = new ArrayBuffer[RequestInputs]()
    blocksByAddress.foreach { case (bmId, blocks) =>
      val (sourceHost, sourcePort) = sourceForServer(bmId)
      val mapIds = new ArrayBuffer[Long]()
      val reduceIds = new ArrayBuffer[Array[Int]]()
      val sourceHosts = new ArrayBuffer[String]()
      val sourcePorts = new ArrayBuffer[Int]()
      var totalBytes = 0L
      blocks.foreach { case (blockId, blockSize, _) =>
        blockId match {
          case sbi: ShuffleBlockId =>
            mapIds += sbi.mapId
            reduceIds += Array(sbi.reduceId)
            sourceHosts += sourceHost
            sourcePorts += sourcePort
            totalBytes += blockSize
          case other: BlockId =>
            throw new IllegalStateException(s"[RESS_HANDOFF] non-shuffle blockId: $other")
        }
      }
      if (mapIds.nonEmpty) {
        out += RequestInputs(mapIds.toArray, reduceIds.toArray, sourceHosts.toArray,
          sourcePorts.toArray, 1, totalBytes)
      }
    }
    out.toArray
  }


  // Message emitted by the RESS server when an owner has no state for a map it is asked to serve
  // (RessMapOutputStore "[RESS] no map output state for shuffle=<S> map=<M>").
  private lazy val missingMapRe =
    """no map output state for shuffle=(\d+) map=(\d+)""".r

  // Extract "source=host:port" emitted by the RESS server on a transport/timeout failure.
  private lazy val deadSourceRe =
    """source=([A-Za-z0-9._\-]+):(\d+)""".r

  /** Scan the cause chain for a RESS "no map output state" failure; return (shuffleId, mapId). */
  private def missingMapOutputInfo(t: Throwable): Option[(Int, Long)] = {
    var cur = t
    var depth = 0
    while (cur != null && depth < 16) {
      val msg = cur.getMessage
      if (msg != null && msg.contains("no map output state for shuffle=")) {
        missingMapRe.findFirstMatchIn(msg) match {
          case Some(mm) => return Some((mm.group(1).toInt, mm.group(2).toLong))
          case None =>
        }
      }
      cur = cur.getCause
      depth += 1
    }
    None
  }

  /** mapId -> (owner BlockManagerId, mapIndex, a reduceId in range) for THIS reader's blocks.
   *  Built lazily ONLY on a fetch failure: lets a RESS missing-map-output be reported to Spark as a
   *  FetchFailedException (which invalidates that map output and recomputes the map stage) instead
   *  of a plain task failure that retries 4x into the same permanently-missing state and aborts. */
  private def buildFetchMeta(): Map[Long, (BlockManagerId, Int, Int)] = {
    val blocksByAddress = if (handle.dependency.isShuffleMergeFinalizedMarked) {
      mapOutputTracker.getPushBasedShuffleMapSizesByExecutorId(
        shuffleId, startMapIndex, endMapIndex, startPartition, endPartition).iter
    } else {
      mapOutputTracker.getMapSizesByExecutorId(
        shuffleId, startMapIndex, endMapIndex, startPartition, endPartition)
    }
    val m = scala.collection.mutable.HashMap[Long, (BlockManagerId, Int, Int)]()
    blocksByAddress.foreach { case (bmId, blocks) =>
      blocks.foreach {
        case (sbi: ShuffleBlockId, _, mapIndex) =>
          if (!m.contains(sbi.mapId)) m.put(sbi.mapId, (bmId, mapIndex, sbi.reduceId))
        case _ =>
      }
    }
    m.toMap
  }

  override def read(): Iterator[Product2[K, C]] = {
    val readStartNs = System.nanoTime()
    val tid = context.taskAttemptId()
    val perSource = buildPerSourceInputs()
    val totalBytesAll = perSource.iterator.map(_.totalBytes).sum
    val totalMapsAll = perSource.iterator.map(_.mapIds.length).sum
    val sourceCountAll = perSource.length
    logInfo(s"[RESS_HANDOFF_TRACE] reader-start tid=$tid sources=$sourceCountAll " +
      s"sizeFromMapOutput=${totalBytesAll} " +
      s"maps=$totalMapsAll " +
      s"part=[$startPartition,$endPartition) maps=[$startMapIndex,$endMapIndex)")
    if (totalMapsAll == 0) {
      logWarning(s"empty reader! ${tid}")
      return Iterator.empty.asInstanceOf[Iterator[Product2[K, C]]]
    }
    val targetBatchBytes = rapidsConf.ressHandoffTargetBatchBytes
    // Depth is byte-driven (FR-046); `maxConcurrent` is server-side fetch concurrency only and no
    // longer borrows a reader chunk-count window that bounded nothing.
    val maxConcurrent = Math.max(1, rapidsConf.ressHandoffMaxConcurrentPerReducer)
    logInfo(s"[RESS_HANDOFF_TRACE] reader-config tid=$tid " +
      s"targetBatchBytes=$targetBatchBytes maxConcurrent=$maxConcurrent")

    // [RESS compute-guarantee] Acquire the GPU semaphore BEFORE issuing the network fetch
    // (reverts Stage 1's deferral). Fetching semaphore-free parks bytes in host memory
    // waiting for a GPU slot -> wasted network + host memory (the 16 GiB reduce-budget OOM was
    // that failure at the extreme: fetch outran GPU consumption). Network is NOT the bottleneck
    // (~5-10% of 25 Gbps), so taking the GPU first couples fetch->consume: we only pull bytes
    // once guaranteed to land on the GPU and drain immediately. ORDER: budget-claim FIRST
    // (no GPU held, so a task blocked on budget can't deadlock GPU<->budget), THEN acquire GPU.

    // [RESS budget] Claim a shared host-memory BUDGET (bytes), priority-ordered by
    // TaskPriority.getTaskPriority(taskAttemptId) (HIGHEST value = highest priority, the SAME
    // priority GpuSemaphore uses), sized by this task's KNOWN download bytes (sum of block
    // sizes). Highest-priority task claims first and runs full-bore; lower-priority tasks
    // wait until bytes free. Bytes, NOT a count.
    // Claim host-memory budget ONCE per task (priority by TaskPriority), on its FIRST read() while it
    // still holds NO GPU. A task's later read()s (e.g. a join's 2nd shuffle) must NOT block here:
    // the task already holds the sticky GpuSemaphore, so blocking would deadlock GPU<->budget
    // (that hang was 12 tasks stuck in claim() + 18 holding budget). The byte reservation is
    // released as soon as this RESS read finishes host fetch/accept/assemble; the claimedTasks
    // marker remains until task completion so later reads still skip the budget claim.

    // FetchGate admitted-first ordering (spark.rapids.ress.fetch.prefetchInFlightBytes): this
    // task's peer fetches rank ahead of prefetch once it holds the GPU admission. Cleared at
    // task completion.
    def markRessAdmitted(): Unit = {
      val t = context.taskAttemptId()
      if (!com.nvidia.spark.rapids.ress.RessTaskAdmission.isAdmitted(t)) {
        com.nvidia.spark.rapids.ress.RessTaskAdmission.markAdmitted(t)
        context.addTaskCompletionListener[Unit] { _ =>
          com.nvidia.spark.rapids.ress.RessTaskAdmission.clear(t); ()
        }
      }
    }
    // Two-gate admission (deviceGateBytes > 0): fetch is issued BEFORE GPU admission, capped per
    // task until admitted; GPU admission is the device-byte gate below (after the first drive()),
    // and the GPU semaphore is acquired only after it. Disabled: acquire the semaphore here, first.
    val deviceGate: Option[com.nvidia.spark.rapids.ress.RessDeviceGate] =
      if (rapidsConf.ressReaderDeviceGateBytes > 0L) {
        Some(com.nvidia.spark.rapids.ress.RessDeviceGate.get(
          rapidsConf.ressReaderDeviceGateBytes, rapidsConf.ressReaderDeviceGateDefaultTaskBytes,
          rapidsConf.ressReaderDeviceGateBytesPerPartitionByte,
          rapidsConf.ressReaderDeviceGateMinTaskBytes,
          rapidsConf.ressReaderDeviceGateFixedRatio))
      } else None
    // Prefetch while queued (deviceGateBytes == 0): the GPU semaphore stays the GPU admission
    // point; the next preAdmissionTasks tasks queued for it prefetch before they hold the GPU.
    val prefetchQueue: Option[com.nvidia.spark.rapids.ress.RessPrefetchQueue] =
      if (deviceGate.isEmpty && rapidsConf.ressReaderPrefetchWhileQueued) {
        Some(com.nvidia.spark.rapids.ress.RessPrefetchQueue.get())
      } else None
    if (deviceGate.isEmpty && prefetchQueue.isEmpty) {
      GpuSemaphore.acquireIfNecessary(context)
      markRessAdmitted()
      logInfo(s"acquired semaphore for ${context.taskAttemptId()} recv_budget=0 " +
        s"partition_bytes=${totalBytesAll}")
    }

    var totalReadyWaitMs = 0L
    // T090: time the consumer is ACTUALLY parked on the chunk queue. Distinct from readyWaitMs,
    // which is issue-to-consume latency and counts time a prefetched chunk sat ready while the
    // consumer computed -- that is why readyWaitMs can exceed totalMs and cannot show starvation.
    var totalBlockedMs = 0L
    // T107/T117: the reader is blocked only ~20% of the time, so ~80% is spent WORKING. Split
    // that work: staging/assembling a chunk (GPU-side) versus everything else. Per-stream write
    // throughput is capped by this rate -- the server cannot outrun the consumer.
    var totalStageMs = 0L
    var totalGetMs = 0L
    var totalEmitMs = 0L
    var totalDriveMs = 0L
    var totalFillMs = 0L
    // T091: time parked waiting for reduce BUDGET. T020 introduced this wait and no metric
    // reported it; an unmeasured wait is indistinguishable from no wait (Constitution IV).
    var totalBudgetWaitMs = 0L
    // T095: split the blocked time. fromFetchNext=false is the FIRST chunk of a source (issued
    // via IssueSource); true is a mid-stream continuation. Aggregated blockedMs cannot tell them
    // apart, and they need opposite fixes: open sources earlier vs prefetch deeper.
    var blockedFirstMs = 0L
    var blockedNextMs = 0L
    var totalActualBytes = 0L
    var maxActualBytes = 0L
    var totalRows = 0L
    var batchesReturned = 0
    var streamId = -1L

    def logHandoffSummary(currentStreamId: Long): Unit = {
      val totalMs = (System.nanoTime() - readStartNs) / 1000000
      // T089: emitted for EVERY task. This was previously gated on
      // `totalMs >= 1000 || totalMapsAll >= 10000`, so every aggregate ever taken from these lines
      // described SLOW TASKS ONLY and silently omitted the rest -- including the recorded 262%
      // reader-wait ratio.
      //
      // readyWaitMs is issue-to-consume LATENCY, not blocked time: a chunk prefetched early accrues
      // it while sitting ready and the consumer computes, which is why it can exceed totalMs.
      // blockedMs is the real starvation signal (time parked in the chunk queue); budgetWaitMs is
      // time parked waiting for reduce budget.
      logInfo(s"[RESS_HANDOFF_SUMMARY] tid=$tid stream=$currentStreamId shuffle=$shuffleId " +
        s"part=[$startPartition,$endPartition) maps=[$startMapIndex,$endMapIndex) " +
        s"sources=$sourceCountAll batches=$batchesReturned rows=$totalRows " +
        s"bytes=$totalActualBytes maxBatchBytes=$maxActualBytes " +
        s"readyWaitMs=$totalReadyWaitMs blockedMs=$totalBlockedMs " +
        s"budgetWaitMs=$totalBudgetWaitMs stageMs=$totalStageMs getMs=$totalGetMs " +
        s"emitMs=$totalEmitMs driveMs=$totalDriveMs fillMs=$totalFillMs " +
        s"blockedFirstMs=$blockedFirstMs " +
        s"blockedNextMs=$blockedNextMs totalMs=$totalMs")
    }

    // One INDEPENDENT stream per source (local + each peer). Issue every source's fetchAndDecode up
    // front (all sources fetch concurrently server-side), then STREAM each assembled batch to the
    // consumer as it is produced -- NEVER accumulate the whole partition on the GPU (that filled the
    // pool and OOM'd the last assemble's 2x transient).
    type ReadyFuture =
      java.util.concurrent.CompletableFuture[com.nvidia.spark.rapids.ress.rpc.BatchReady]
    case class PendingReady(future: ReadyFuture, fromFetchNext: Boolean, issuedNs: Long,
                            sourceBytes: Long, sourceId: Int)

    val completedReady = new java.util.concurrent.LinkedBlockingQueue[PendingReady]()
    val activeReadyFutures = new java.util.concurrent.atomic.AtomicInteger(0)

    // Set once the scheduler and stream map exist (they are declared below). Scala forbids a
    // forward reference across an intervening `val`, so the arrival hook is installed rather than
    // called directly. No-op until installed, which is correct: nothing can arrive before then.
    var armOnArrival: (Int, Long) => Unit = (_, _) => ()

    def enqueueReady(
        future: ReadyFuture, fromFetchNext: Boolean, sourceBytes: Long, sourceId: Int): Unit = {
      val pending = PendingReady(future, fromFetchNext, System.nanoTime(), sourceBytes, sourceId)
      activeReadyFutures.incrementAndGet()
      future.whenComplete(new java.util.function.BiConsumer[
          com.nvidia.spark.rapids.ress.rpc.BatchReady, Throwable] {
        override def accept(
            ready: com.nvidia.spark.rapids.ress.rpc.BatchReady,
            err: Throwable): Unit = {
          // ORDER IS LOAD-BEARING: arm BEFORE publishing to the consumer. Publishing first lets
          // the task thread take this chunk and run onChunkReady before onChunkArrived runs for
          // the SAME chunk. onChunkReady would then see arrived==0, conclude the chunk did not
          // come from an arrival, and self-arm; the late onChunkArrived would arm a second time
          // and leave a phantom `arrived` that nothing ever pairs off. inFlight then drifts away
          // from the real outstanding futures forever, which strands the reader with a
          // non-zero inFlight and no future to wait on. That regressed q21 to 67.9s (from 18.4)
          // with 192s tasks and tripped the nothing-outstanding tripwire on a cluster run.
          // Arming first makes arrival strictly precede consumption for a given chunk, so the
          // pairing holds by construction rather than by scheduling luck.
          try {
            if (ready != null && err == null) armOnArrival(pending.sourceId, ready.streamId)
          } finally {
            // The consumer MUST see this chunk even if arming blew up, or the reader hangs.
            completedReady.put(pending)
          }
        }
      })
    }

    // Convert a read failure into a Spark FetchFailedException where possible (missing/lost source
    // -> recompute the map stage) or rethrow. Always releases budget + aborts the stream first.
    // Detect a dead / unreachable / timed-out source in the failure chain. If one is identified,
    // build a FetchFailedException against a map it owns so Spark recomputes that map stage
    // (a plain rethrow does NOT trigger shuffle failover -> the stage hangs on the wedged peer).
    def deadSourceFetchFailed(t: Throwable): Option[FetchFailedException] = {
      var cur: Throwable = t
      var depth = 0
      var srcHost: String = null
      var srcPort = -1
      var looksDead = false
      while (cur != null && depth < 16) {
        val cn = cur.getClass.getName
        if (cn.contains("TimeoutException") || cn.contains("ConnectException") ||
            cn.contains("ClosedChannelException") || cn.contains("IOException")) {
          looksDead = true
        }
        val msg = cur.getMessage
        if (msg != null) {
          if (msg.contains("stream chunk failed") || msg.contains("TimeoutException") ||
              msg.contains("Connection refused") || msg.contains("Connection reset") ||
              msg.contains("connection timed out")) {
            looksDead = true
          }
          if (srcHost == null) {
            deadSourceRe.findFirstMatchIn(msg).foreach { m =>
              srcHost = m.group(1)
              srcPort = m.group(2).toInt
            }
          }
        }
        cur = cur.getCause
        depth += 1
      }
      if (!looksDead) return None
      def hostMatches(a: String, b: String): Boolean =
        a == b || a.startsWith(b) || b.startsWith(a)
      val candidate: Option[RequestInputs] =
        if (srcHost != null) {
          perSource.find { ri =>
            ri.sourceHosts.nonEmpty && ri.sourcePorts.nonEmpty &&
              ri.sourcePorts(0) == srcPort && hostMatches(ri.sourceHosts(0), srcHost)
          }.orElse(perSource.find(ri => ri.sourcePorts.nonEmpty && ri.sourcePorts(0) == srcPort))
        } else {
          val remote = perSource.filter(_.mapIds.nonEmpty)
          if (remote.length == 1) remote.headOption else None
        }
      candidate.flatMap { ri =>
        val meta =
          try buildFetchMeta()
          catch { case _: Throwable => Map.empty[Long, (BlockManagerId, Int, Int)] }
        ri.mapIds.collectFirst { case mid if meta.contains(mid) => (mid, meta(mid)) }.map {
          case (mid, (bmId, mapIndex, reduceId)) =>
            val src = if (ri.sourceHosts.nonEmpty)
              s"${ri.sourceHosts(0)}:${ri.sourcePorts(0)}" else s"$srcHost:$srcPort"
            logWarning(s"[RESS_HANDOFF] dead source $src -> FetchFailed (recompute map stage) " +
              s"tid=$tid shuffle=$shuffleId map=$mid mapIndex=$mapIndex reduce=$reduceId " +
              s"source=$bmId err=${t.getClass.getSimpleName}")
            new FetchFailedException(bmId, shuffleId, mid, mapIndex, reduceId,
              s"[RESS] source unreachable/timeout; recompute: ${t.getMessage}", t)
        }
      }
    }

    def handleReadError(t: Throwable): Nothing = {
      logWarning(s"[RESS_HANDOFF_TRACE] reader-failed tid=$tid " +
        s"err=${t.getClass.getSimpleName} msg=${t.getMessage} " +
        s"totalMs=${(System.nanoTime() - readStartNs) / 1000000}")
      if (streamId > 0) {
        try { pushClient.abortBatch(streamId, 0L) } catch { case _: Throwable => }
      }
      missingMapOutputInfo(t) match {
        case Some((failShuffleId, failMapId)) =>
          val meta =
            try buildFetchMeta()
            catch { case _: Throwable => Map.empty[Long, (BlockManagerId, Int, Int)] }
          meta.get(failMapId) match {
            case Some((bmId, mapIndex, reduceId)) =>
              logWarning(s"[RESS_HANDOFF] missing map output -> FetchFailed (recompute map stage) " +
                s"tid=$tid shuffle=$failShuffleId map=$failMapId mapIndex=$mapIndex " +
                s"reduce=$reduceId source=$bmId")
              throw new FetchFailedException(bmId, failShuffleId, failMapId, mapIndex, reduceId,
                s"[RESS] map output missing on source; recompute: ${t.getMessage}", t)
            case None =>
              logWarning(s"[RESS_HANDOFF] missing map output map=$failMapId not in fetch meta; " +
                s"rethrowing original tid=$tid")
              throw t
          }
        case None =>
          // Dead/unreachable/timed-out source: raise FetchFailedException so Spark invalidates
          // that map output and recomputes the map stage on a healthy node. A plain rethrow does
          // NOT trigger shuffle failover -- the task fails, retries hit the same wedged peer, and
          // after 4 attempts the whole stage/app aborts (observed: q202 dead-peer hang).
          deadSourceFetchFailed(t) match {
            case Some(ff) => throw ff
            case None => throw t
          }
      }
    }

    // Demand-driven, budget-bounded issuance: issue source fetchAndDecode up to the claimed recv
    // budget (min(totalBytesAll, 4GB) -- what the GPU semaphore admitted). As each source's stream
    // fully drains (isLast, in fill()) its bytes are freed and the next source(s) that now fit are
    // issued. Bounds concurrent in-flight recv to ~the claimed budget instead of firing every source
    // at once (the recv-wire balloon). >=1 progress: always issue one source even if it alone exceeds
    // the budget (a >budget skew source then streams chunk-by-chunk via fetchNextChunk).
    // Fetch scheduling lives in RessFetchScheduler (sql-plugin, no Spark types) over an
    // executor-wide byte budget. The scheduler decides; this method performs and confirms. It
    // never counts work that was not actually issued -- a scheduler that counted proposals is
    // what previously stranded a source and hung the consumer in take().
    val recvBudget = RessReaderBudget.executorBudget(rapidsConf.ressReduceBudgetBytes)
    val partialAdmissionFloorBytes = rapidsConf.ressReducePartialAdmissionFloorBytes
    val schedSources = perSource.zipWithIndex.map { case (ri, i) =>
      com.nvidia.spark.rapids.ress.SourceRequest(i, ri.totalBytes)
    }.toSeq
    // Two-gate: until this task is admitted to the GPU, its scheduler sees the host budget capped
    // at preAdmissionFetchBytes for this task.
    // Only the next preAdmissionTasks tasks in admission order prefetch (up to
    // preAdmissionFetchBytes each); a task further back holds nothing it cannot consume soon.
    val gateWillAdmit = deviceGate.exists(g => !g.isAdmitted(tid))
    deviceGate.foreach { g =>
      if (gateWillAdmit) {
        g.registerWaiting(tid)
        val stageId = context.stageId()
        context.addTaskCompletionListener[Unit] { _ =>
          val footprint =
            try com.nvidia.spark.rapids.jni.RmmSpark.getMaxGpuTaskMemory(tid)
            catch { case _: Throwable => 0L }
          g.taskDone(tid, stageId, footprint, totalBytesAll)
          logInfo(s"[RESS_DEVICE_GATE] release tid=$tid stage=$stageId footprint=$footprint " +
            s"gateUsed=${g.usedBytes} waiters=${g.waiters}")
          ()
        }
      }
    }
    val preAdmissionTasks = rapidsConf.ressReaderPreAdmissionTasks
    val preAdmissionBytes = rapidsConf.ressReaderPreAdmissionFetchBytes
    // Prefetch-while-queued: the kick is installed once drive() exists (declared below).
    var queueKick: () => Unit = () => ()
    prefetchQueue.foreach { q =>
      q.register(tid, () => queueKick())
      context.addTaskCompletionListener[Unit] { _ => q.unregister(tid, preAdmissionTasks); () }
    }
    val schedBudget: com.nvidia.spark.rapids.ress.RessRecvBudget = deviceGate match {
      case Some(g) => new com.nvidia.spark.rapids.ress.PreAdmissionCappedBudget(
        recvBudget,
        () => if (g.prefetchRank(tid) < preAdmissionTasks) preAdmissionBytes else 0L,
        () => g.isAdmitted(tid))
      case None => prefetchQueue match {
        case Some(q) => new com.nvidia.spark.rapids.ress.PreAdmissionCappedBudget(
          recvBudget,
          () => if (q.rank(tid) < preAdmissionTasks) preAdmissionBytes else 0L,
          () => !q.isQueued(tid))
        case None => recvBudget
      }
    }
    val sched = new com.nvidia.spark.rapids.ress.RessFetchScheduler(
      // Depth comes from bytes owed against the single reduce budget (FR-046). targetBatchBytes is
      // the per-chunk estimate that converts owed bytes into requests.
      // Depth comes from bytes owed against the single reduce budget (FR-046). The estimate
      // converts owed bytes into requests: at targetBatchBytes (2GB default) every real source
      // yields depth 1, so each chunk boundary costs a full round trip. Measured mid-stream
      // waits are 41% of all blocked time (T095).
      schedSources, schedBudget, tid,
      chunkEstimateBytes =
        if (rapidsConf.ressReduceChunkEstimateBytes > 0L) rapidsConf.ressReduceChunkEstimateBytes
        else targetBatchBytes,
      // FR-056: bytes reserved before each chunk request, so no byte is ever requested unreserved
      // and `expand` cannot push `used` past the limit. Same value as the partial-admission floor:
      // both are "one server chunk", and admitting a task that cannot then reserve a chunk would
      // be pointless.
      // FR-057: reserve the WORST-CASE chunk, not the target one. A request must be covered by
      // the largest reply it could receive, because `expand` cannot refuse bytes already in host
      // memory. Reserving the 4MiB target instead took `used` to 9508494992 against an 8589934592
      // limit (110%) in application_1787842084579_0042 -- the gate was there, it was just sized to
      // the typical chunk rather than the biggest one, which bounds nothing.
      chunkReserveBytes = rapidsConf.ressServeMaxChunkBytes)

    // RELEASE THE BUDGET NO MATTER HOW THIS TASK ENDS -- registered HERE, before a single byte is
    // reserved, not inside the iterator body far below.
    //
    // The cleanup listener used to be registered only when the batch iterator was CONSTRUCTED,
    // which happens after `driveBlocking()` has already acquired budget. A task that acquired and
    // then died in between -- killed, failed, speculatively cancelled -- never registered anything,
    // and its reservation was held for the life of the executor.
    //
    // Measured 2026-08-27 (application_1787842084579_0052): the reduce budget reported 8 holders
    // and usedBytes=8589934592, exactly the limit, while EVERY live task thread on that executor
    // held nothing -- 12 parked at the first GPU acquire (RessShuffleReader:321, before any budget
    // call) and 3 waiting on the budget itself. The budget was owned entirely by tasks that no
    // longer existed. `discrepancyBytes` cannot see this: it checks `used == sum(held)`, which
    // stays 0 when the leak is a live map entry for a dead task.
    //
    // `close()` is idempotent, so the later listener remains harmless.
    context.addTaskCompletionListener[Unit] { _ =>
      try sched.synchronized(sched.close()) catch { case _: Throwable => () }
      ()
    }
    val streamIdOf = new java.util.concurrent.ConcurrentHashMap[Integer, java.lang.Long]()
    var issuedCount = 0

    /** Ask the scheduler what to do, reserve it, perform it, and roll back anything we could not
     *  actually do. Reserving before the I/O keeps the budget honest; aborting on failure keeps
     *  the scheduler from believing a request is outstanding when it is not. */
    /** Perform an action the scheduler has already RESERVED (via onIssued, onAdmitted, or a
     *  self-arm from onChunkReady). Rolling back on failure is what keeps the scheduler from
     *  believing a request is outstanding when it is not. */
    def performReserved(action: com.nvidia.spark.rapids.ress.FetchAction): Unit = {
      var performed = false
      try {
        action match {
          case com.nvidia.spark.rapids.ress.IssueSource(src) =>
            val ri = perSource(src.id)
            val fut = pushClient.fetchAndDecode(
              appId, execId, shuffleId, ri.mapIds, ri.reduceIds,
              /* batchFetchEnabled */ false, targetBatchBytes, maxConcurrent,
              tid, ri.sourceHosts, ri.sourcePorts)
            issuedCount += 1
            enqueueReady(fut, fromFetchNext = false, sourceBytes = ri.totalBytes, sourceId = src.id)
            performed = true
          case com.nvidia.spark.rapids.ress.FetchNext(sourceId) =>
            val sid = streamIdOf.get(Integer.valueOf(sourceId))
            // Never drop this silently. onIssueAborted un-reserves, so the scheduler would
            // re-propose the same FetchNext forever while the reader can never issue it:
            // nothing in flight, nothing pending, isDone false -- a livelock that presents
            // as a hang. If this ever fires it is a reader/scheduler disagreement.
            if (sid == null) {
              throw new IllegalStateException(
                s"RESS reduce reader: scheduler asked to continue source $sourceId but no " +
                s"stream is open for it. ${sched.synchronized(sched.stateSummary)}")
            }
            val next = pushClient.fetchNextChunk(sid.longValue())
            com.nvidia.spark.rapids.ress.metrics.RessGauges.incOutstandingChunks()
            enqueueReady(next, fromFetchNext = true,
              sourceBytes = perSource(sourceId).totalBytes, sourceId = sourceId)
            performed = true
        }
      } finally {
        if (!performed) sched.synchronized(sched.onIssueAborted(action))
      }
    }

    /**
     * A chunk landed: record its stream and issue the next fetch immediately (FR-053.3).
     *
     * <p>Runs on the network completion thread. Every fetch used to be issued from inside
     * `fill()`, i.e. from the task thread, so while the consumer computed -- measured at 89% of a
     * task's reduce time -- nothing was requested at all and the reduce byte budget sat untouched
     * (`budgetWaitMs` 0 on every task) while the transfer stalled. Compute must not block
     * transfer when budget is available.
     *
     * <p>The stream id is recorded FIRST: a continuation for a source with no known stream is
     * rejected, and that mistake previously threw across a whole cluster run.
     */
    armOnArrival = (sourceId: Int, streamId: Long) => {
      streamIdOf.put(Integer.valueOf(sourceId), java.lang.Long.valueOf(streamId))
      val armed = sched.synchronized(sched.onChunkArrived(sourceId))
      armed.foreach { a =>
        try performReserved(a)
        catch {
          case t: Throwable =>
            // Prefetch is an optimisation: never let it kill the fetch. fill() re-drives.
            logWarning(s"[RESS] arrival-time prefetch failed tid=$tid: ${t.getMessage}")
        }
      }
    }

    /** Ask the scheduler what to do, reserve it, and perform it. */
    def drive(): Unit = {
      val actions = sched.synchronized(sched.tick())
      actions.foreach { action =>
        // If onIssued refuses, budget was refused or the source drained underneath us. Nothing was
        // reserved, so there is nothing to roll back and the next tick decides again.
        if (sched.synchronized(sched.onIssued(action))) performReserved(action)
      }
    }

    /**
     * Guarantee this task has something outstanding before anything waits on the chunk queue.
     *
     * <p>With an executor-wide budget a task can be refused admission because another task holds
     * the budget. It then has nothing in flight and nothing to wait for, and `fill()`'s
     * `completedReady.take()` blocks forever -- that deadlocked two cluster runs. Waiting on the
     * BUDGET instead is well-founded: release()/taskDone() wake it.
     */
    def driveBlocking(): Unit = {
      sched.synchronized(sched.pendingHead).foreach { src =>
        val budgetWaitStartNs = System.nanoTime()
        // Partial admission (spec 009 FR-036). Reservation is an ESTIMATE of the whole source,
        // but delivery is per-chunk and RessFetchScheduler.onChunk expands the reservation as
        // chunks land, so starting with less than the estimate is already how this works once
        // the estimate is wrong. Insisting on the full amount up front is what deadlocked q58:
        // on 2026-08-27 two tasks each sat on 830145 bytes against 1962467470 free because a
        // 3313733561-byte request outranked them and could never be satisfied.
        //
        // Take what is free, down to one server chunk, and WAIT ONLY FOR THAT FLOOR.
        //
        // The first version of this fell back to `acquire(tid, src.totalBytes)` when no partial
        // grant was available, which reinstated the all-or-nothing wait and deadlocked exactly as
        // before: application_1787842084579_0035 hung with 13 task threads parked in that fallback.
        // A task must never block on the full amount. `expand()` takes the remainder as chunks
        // land, so the floor is genuinely all that is needed to start.
        // FR-057. The floor must cover the WORST-CASE chunk, not the target one. `onAdmitted`
        // issues the first request for a source without passing through the scheduler's reserve
        // gate, so whatever that first reply brings -- up to serveMaxChunkBytes -- must already be
        // reserved. A 4MiB floor admitted a task that then received ~1.9GB, which is exactly how
        // `used` reached 110-113% of the limit in 0039/0042.
        val floor = math.min(src.totalBytes,
          math.max(partialAdmissionFloorBytes, rapidsConf.ressServeMaxChunkBytes))
        // Two-gate: an admitted task never blocks on host budget. Pre-admission prefetchers hold
        // bytes until THEY are admitted; waiting on them is a cycle through the device gate.
        val granted =
          if (deviceGate.exists(_.isAdmitted(tid)) ||
              prefetchQueue.exists(q => !q.isQueued(tid))) {
            recvBudget.acquireNoBlock(tid, src.totalBytes, floor)
          } else {
            recvBudget.acquireAtLeast(tid, src.totalBytes, floor)
          }
        val reserved = granted
        if (granted < src.totalBytes) {
          logInfo(s"[RESS_BUDGET] partial admission tid=$tid source=${src.id} " +
            s"granted=${granted}B of ${src.totalBytes}B; the remainder is taken by expand() as " +
            s"chunks arrive")
        }
        totalBudgetWaitMs += (System.nanoTime() - budgetWaitStartNs) / 1000000
        sched.synchronized(sched.onAdmitted(src, reserved))
        performReserved(com.nvidia.spark.rapids.ress.IssueSource(src))
      }
    }

    val issueStartNs = System.nanoTime()
    drive()
    deviceGate.foreach { g =>
      // Fetches issued above are in flight while this task waits for GPU admission.
      val preIssued = issuedCount
      val gateStartNs = System.nanoTime()
      val gateNvtx = new NvtxRange(s"RESS:reduce:deviceGate[tid=$tid]", NvtxColor.YELLOW)
      // While waiting, keep issuing: the prefetch allowance opens when this task moves into the
      // next preAdmissionTasks, and drive() is what turns that into fetches.
      val reserved =
        try g.admit(tid, context.stageId(), totalBytesAll, () => drive(), 20L)
        finally gateNvtx.close()
      val gateMs = (System.nanoTime() - gateStartNs) / 1000000
      GpuSemaphore.acquireIfNecessary(context)
      markRessAdmitted()
      logInfo(s"acquired semaphore for $tid recv_budget=0 partition_bytes=$totalBytesAll " +
        s"deviceGateMs=$gateMs deviceGateBytes=$reserved preIssued=$preIssued " +
        s"admitIssued=$issuedCount heldHostBytes=${recvBudget.heldBy(tid)} " +
        s"gateUsed=${g.usedBytes} gateWaiters=${g.waiters}")
      drive()   // admitted: the pre-admission cap no longer applies
    }
    prefetchQueue.foreach { q =>
      // Blocked on the semaphore below; a task ahead leaving the queue runs this to start our
      // fetches once we are in the next preAdmissionTasks. driveLock serialises it with our own.
      val driveLock = new Object
      queueKick = () => driveLock.synchronized(drive())
      val preIssued = issuedCount
      val qStartNs = System.nanoTime()
      GpuSemaphore.acquireIfNecessary(context)
      markRessAdmitted()
      val queuedMs = (System.nanoTime() - qStartNs) / 1000000
      q.unregister(tid, preAdmissionTasks)
      driveLock.synchronized {
        logInfo(s"acquired semaphore for $tid recv_budget=0 " +
          s"partition_bytes=$totalBytesAll queuedMs=$queuedMs preIssued=$preIssued " +
          s"admitIssued=$issuedCount heldHostBytes=${recvBudget.heldBy(tid)}")
        drive()   // holding the GPU: the pre-admission cap no longer applies
      }
    }
    if (activeReadyFutures.get() <= 0) driveBlocking()
    logDebug(s"[RESS_HANDOFF_TRACE] reader-rpc-issued tid=$tid streams=$issuedCount " +
      s"pending=${schedSources.length - issuedCount} budgetBytes=${recvBudget.limitBytes} " +
      s"maps=$totalMapsAll issueMs=${(System.nanoTime() - issueStartNs) / 1000000}")

    // Lazy STREAMING iterator: assemble one batch on demand, hand it to the consumer, free it
    // (downstream) before assembling the next -- so only one prefetched + one in-flight batch is
    // live at a time, not the whole partition. Consumes whichever stream produces the next chunk
    // first (source-order consumption can deadlock the server ready window).
    // Accumulate decoded kudo blocks from many BatchReady chunks into ONE ~assembleCorpusBytes
    // device buffer, then assembleFromDeviceRaw ONCE per corpus (was: once per ~1 MB batch).
    val corpus = new ReduceCorpus(assembleCorpusBytes, totalBytesAll)
    val batchIter: Iterator[ColumnarBatch] = new Iterator[ColumnarBatch] {
      private var nextCb: ColumnarBatch = null
      private var finished = false
      // A BatchReady pulled but not yet staged because it would have overflowed the previous
      // corpus; staged first on the next fill() into a fresh corpus.
      private var carry: com.nvidia.spark.rapids.ress.rpc.BatchReady = null
      // Sticky: once the corpus arena is refused (device OOM), assemble the rest of this
      // reduce read one batch at a time (batch-sized buffers only), never the whole partition.
      private var perBatchMode = false

      // Finalize the current corpus into ONE assembled ColumnarBatch (assembleFromDeviceRaw once).
      private def emitCorpus(): Unit = {
        val emitStartNs = System.nanoTime()
        try emitCorpusInner() finally totalEmitMs += (System.nanoTime() - emitStartNs) / 1000000
      }

      private def emitCorpusInner(): Unit = {
        val cb = corpus.finish(dataTypes)
        nextCb = cb
        if (cb != null) { batchesReturned += 1; totalRows += cb.numRows().toLong }
      }

      // Stage `ready` into the corpus; if the corpus arena is refused under device pressure,
      // switch to (sticky) per-block mode and assemble THIS batch standalone. Returns true iff it
      // produced a batch into nextCb (caller must return), false to keep filling the corpus.
      private def stageOrEmit(ready: com.nvidia.spark.rapids.ress.rpc.BatchReady): Boolean = {
        if (!perBatchMode) {
          if (stageIntoCorpus(ready, corpus)) return false   // staged normally
          perBatchMode = true
          logWarning(s"[RESS_ALLOC] tid=${context.taskAttemptId()} corpus arena refused " +
            s"-> degrading remaining reduce read to per-block assemble")
        }
        nextCb = assembleOneBatchStandalone(ready)
        if (nextCb != null) { batchesReturned += 1; totalRows += nextCb.numRows().toLong; true }
        else false
      }

      // Free a prefetched-but-unconsumed batch and abort any open stream if the task ends early.
      context.addTaskCompletionListener[Unit] { _ =>
        sched.synchronized(sched.close())
        if (nextCb != null) {
          try { nextCb.close() } catch { case _: Throwable => }
          nextCb = null
        }
        try { corpus.close() } catch { case _: Throwable => }
        if (!finished && streamId > 0) {
          try { pushClient.abortBatch(streamId, 0L) } catch { case _: Throwable => }
        }
        ()
      }

      private def fill(): Unit = {
        val fillStartNs = System.nanoTime()
        try fillInner() finally totalFillMs += (System.nanoTime() - fillStartNs) / 1000000
      }

      private def fillInner(): Unit = {
        while (nextCb == null && !finished) {
          if (carry != null) {
            val c = carry; carry = null
            try { if (stageOrEmit(c)) return } catch { case t: Throwable => handleReadError(t) }
            if (corpus.atOrOverTarget) { emitCorpus(); return }
          }
          if (activeReadyFutures.get() <= 0) {
            if (!sched.synchronized(sched.isDone)) {
              // Nothing in flight, but the scheduler still has work. activeReadyFutures alone does
              // NOT capture leftover sources, so ask the scheduler rather than a local queue.
              // Nothing is being fetched, so the in-flight reservation is 0: admit the next
              // source(s) and keep going. Without this the reader finishes early and silently
              // drops the un-issued sources' data (Spark task ends too quickly).
              drive()
              // If that produced nothing we are waiting on BUDGET, not on a chunk. Reaching
              // take() with zero outstanding can never return -- that is the deadlock.
              if (activeReadyFutures.get() <= 0) driveBlocking()
            } else if (!corpus.isEmpty) {
              emitCorpus(); return
            } else {
              finished = true
              // Two-gate: the read is done, so the device reservation goes back to the gate. The
              // gate then bounds concurrent readers (as the semaphore's receive budget did) while
              // this task's compute and write overlap with the next reader. It stays admitted.
              if (rapidsConf.ressReaderDeviceGateReleaseAtReadEnd) {
                deviceGate.foreach(_.releaseEarly(tid))
              }
              logHandoffSummary(streamId)
              return
            }
          }
          require(activeReadyFutures.get() > 0,
            "RESS reduce reader would block with nothing outstanding: the scheduler has no work " +
            "in flight and none could be started. Blocking here could never return. " +
            sched.synchronized(sched.stateSummary))
          val blockStartNs = System.nanoTime()
          // UNTIMED, and correct (FR-050a: no timeouts). Liveness comes from FR-050b: a task
          // that holds budget never blocks acquiring more, so it always has work in flight to
          // complete, so a chunk always arrives.
          val pending = completedReady.take()
          val thisBlockMs = (System.nanoTime() - blockStartNs) / 1000000
          totalBlockedMs += thisBlockMs
          if (pending.fromFetchNext) blockedNextMs += thisBlockMs else blockedFirstMs += thisBlockMs
          activeReadyFutures.decrementAndGet()
          if (pending.fromFetchNext) {
            com.nvidia.spark.rapids.ress.metrics.RessGauges.decOutstandingChunks()
          }
          val waitMs = (System.nanoTime() - pending.issuedNs) / 1000000
          val nvtx = new NvtxRange(
            if (pending.fromFetchNext) s"RESS:reduce:awaitChunk[tid=$tid,prefetched=true]"
            else s"RESS:reduce:awaitFirstBatch[tid=$tid]", NvtxColor.RED)
          val getStartNs = System.nanoTime()
          val ready =
            try pending.future.get()
            catch { case t: Throwable => handleReadError(t) }
            finally { nvtx.close(); totalGetMs += (System.nanoTime() - getStartNs) / 1000000 }
          if (ready == null) {
            // Retire the source: nothing more will arrive on it. This releases its budget and
            // lets isDone eventually turn true instead of stranding the reader.
            sched.synchronized {
              sched.onChunkReady(pending.sourceId, 0L, isLast = true)   // returns Nil when isLast
            }
          }
          if (ready != null) {
            streamIdOf.put(Integer.valueOf(pending.sourceId),
              java.lang.Long.valueOf(ready.streamId))
            val armed = sched.synchronized {
              sched.onChunkReady(pending.sourceId, ready.actualBytes, ready.isLast)
            }
            // Perform the self-armed continuation BEFORE the consumer goes off to compute, so a
            // fetch stays in flight across the whole compute window (FR-040) and a fast source is
            // not gated behind a slow one (FR-041).
            armed.foreach(performReserved)
            val driveStartNs = System.nanoTime()
            drive()
            totalDriveMs += (System.nanoTime() - driveStartNs) / 1000000
            if (!ready.isLast) {
              // drive() above already re-armed this source
            } else {
              // Drained: onChunkReady returned its bytes to the executor-wide budget and drive()
              // has already started whatever now fits.
            }
            streamId = ready.streamId
            totalReadyWaitMs += waitMs
            totalActualBytes += ready.actualBytes
            maxActualBytes = Math.max(maxActualBytes, ready.actualBytes)
            // If this batch won't fit the current (non-empty) corpus, flush it first and carry
            // this batch over to start the next corpus. dataLen is an upper bound on real data.
            if (!perBatchMode && !corpus.isEmpty &&
                corpus.wouldOverflow(ready.actualBytes, ready.blockCount)) {
              carry = ready
              emitCorpus()
              return
            }
            val stageStartNs = System.nanoTime()
            try { if (stageOrEmit(ready)) { totalStageMs += (System.nanoTime() - stageStartNs) / 1000000; return } }
            catch { case t: Throwable => handleReadError(t) }
            totalStageMs += (System.nanoTime() - stageStartNs) / 1000000
            if (corpus.atOrOverTarget) { emitCorpus(); return }
          }
        }
      }

      override def hasNext: Boolean = {
        if (nextCb == null && !finished) fill()
        nextCb != null
      }

      override def next(): ColumnarBatch = {
        if (nextCb == null && !finished) fill()
        if (nextCb == null) throw new java.util.NoSuchElementException("RESS reduce stream end")
        val cb = nextCb
        nextCb = null
        cb
      }
    }

    val keyed = batchIter.map(cb => (null.asInstanceOf[K], cb.asInstanceOf[C]))
    val completion = CompletionIterator[(K, C), Iterator[(K, C)]](
      keyed.map { kv =>
        readMetrics.incRecordsRead(kv._2.asInstanceOf[ColumnarBatch].numRows().toLong)
        kv
      }, context.taskMetrics().mergeShuffleReadMetrics())
    new InterruptibleIterator[(K, C)](context, completion)
      .asInstanceOf[Iterator[Product2[K, C]]]
  }

  /** Decide the (sourceHost, sourcePort) tuple to send to the local NM:
   *  - empty/0 if the block is local (server uses its own state),
   *  - peer host/port otherwise (server proxies the fetch). */
  private def sourceForServer(bmId: BlockManagerId): (String, Int) = {
    localBmId match {
      case Some(local) if bmId.host == local.host && bmId.port == local.port =>
        ("", 0)
      case _ => (bmId.host, bmId.port)
    }
  }

  /**
   * Acquire the GPU semaphore, allocate a single device buffer of
   * {@code ready.actualBytes}, export it, ask RESS to H2D the pinned batch in,
   * then slice the device buffer into (data, offsets) and assemble a Table /
   * ColumnarBatch via {@link KudoGpuSerializer#assembleFromDeviceRaw}.
   */
  // Target byte size of the assemble corpus. We accumulate decoded kudo blocks from many
  // BatchReady chunks into ONE device buffer of ~this size, then call assembleFromDeviceRaw ONCE.
  // Assembling per-BatchReady (each ~1 MB) meant ~10k micro-assembles, each paying kudo's full
  // column-reconstruction fixed cost (concatenate/scatter/make_strings + two device syncs).
  private lazy val assembleCorpusBytes: Long = {
    val conf = Option(org.apache.spark.SparkEnv.get).map(_.conf)
    // Default the corpus size to the standard GPU batch-size knob (spark.rapids.sql.batchSizeBytes,
    // itself 1 GiB by default) so the existing heap-relief lever ALSO caps the reduce-side assemble
    // batch. A hardcoded 1 GiB corpus otherwise ignores that knob: setting batchSizeBytes=256m for
    // heap relief would still build 1 GiB reduce batches and re-inflate on-heap pressure.
    // getSizeAsBytes, NOT getLong. Both of these are SIZE confs and are routinely set with a
    // unit suffix -- the benchmark runs with spark.rapids.sql.batchSizeBytes=1g, and
    // RapidsConf declares it as a size conf whose own default is "1g". SparkConf.getLong
    // parses with java.lang.Long.parseLong, which throws NumberFormatException on "1g", so
    // every reduce task on this path died before reading a single byte. getSizeAsBytes is the
    // standard Spark parser for "1g"/"512m" and accepts a bare integer too, so a numeric
    // value keeps working.
    val defaultCorpusBytes = 1L * 1024L * 1024L * 1024L
    val batchSize = conf
      .map(_.getSizeAsBytes("spark.rapids.sql.batchSizeBytes", defaultCorpusBytes))
      .getOrElse(defaultCorpusBytes)
    conf.map(_.getSizeAsBytes("spark.rapids.ress.reduce.assembleCorpusBytes", batchSize))
      .getOrElse(batchSize)
  }

  // Diagnostic: device + pinned memory state, for before/after logging around every sizeable
  // allocation on the reduce path. A "[RESS_ALLOC] before" line with no matching "after" line
  // pinpoints the exact allocation the thread froze inside (device<->pinned spill deadlock).
  private def gpuMemState(): String = {
    try {
      val info = ai.rapids.cudf.Cuda.memGetInfo()
      val rmm = ai.rapids.cudf.Rmm.getTotalBytesAllocated
      // TODO: PinnedMemoryPool.getAllocatedSize is not in cudf; -1 until it is.
      val pinUsed = -1L // ai.rapids.cudf.PinnedMemoryPool.getAllocatedSize
      val pinTot = ai.rapids.cudf.PinnedMemoryPool.getTotalPoolSizeBytes
      s"devFreeMiB=${info.free >> 20} devTotalMiB=${info.total >> 20} " +
        s"rmmMiB=${rmm >> 20} pinnedMiB=${pinUsed >> 20}/${pinTot >> 20}"
    } catch { case t: Throwable => s"memState-err=${t.getClass.getSimpleName}" }
  }

  /**
   * Accept ONE BatchReady by having the server stream+decode it DIRECTLY into the corpus arena at
   * the running offset (ZERO-COPY: no per-batch scratch device buffer, no scratch->arena D2D),
   * read its small offsets table back to host, and record its shifted block starts. Does NOT
   * assemble. Accepts into one arena MUST stay serialized -- each overwrites the previous tail.
   *
   * <p>What ENFORCES that today (spec 008 research R9): the corpus is constructed per reader
   * invocation and staging is reached only from stageOrEmit on the single Iterator created
   * alongside it, driven by hasNext/next. One task, one thread, one arena -- there is no
   * interleaving to prevent. This is stated because it is a STRUCTURAL guarantee, not a defended
   * one: moving staging onto a pool thread, or sharing a corpus across tasks, would silently
   * reintroduce the tail race with nothing to catch it.
   */
  private def stageIntoCorpus(
      ready: com.nvidia.spark.rapids.ress.rpc.BatchReady,
      corpus: ReduceCorpus): Boolean = {
    val tid = context.taskAttemptId()
    if (ready.actualBytes == 0L) return true
    val offsetsLen = validateBatchReady(ready, tid)
    // Lazy GPU-semaphore acquire (first chunk).
    val semNvtx = new NvtxRange(s"RESS:reduce:gpuAcquire[tid=$tid]", NvtxColor.YELLOW)
    try GpuSemaphore.acquireIfNecessary(context) finally semNvtx.close()
    // ensureArena guarantees room for this batch's FULL write (data+pad+offsets = actualBytes)
    // past the data.
    if (!corpus.tryEnsureArena(ready.actualBytes, ready.blockCount)) return false
    // The server writes into a batch-sized buffer exported for this batch alone, which is then
    // copied D2D into the arena at the running offset. This matches the write path, where the
    // NodeManager imports one batch-sized allocation per request: it no longer imports the whole
    // corpus arena (~2.1 GiB) once per batch.
    val destOffset = corpus.writeOffset
    var staged = false
    // Address of the batch-sized buffer exported to the NodeManager for this batch; logged when it
    // is freed so the NM's [RESS_IPC_IMPORT]/[RESS_IPC_FREE] lines can be ordered against it.
    var exportedPtr = 0L
    try {
      // Under the retry framework: this batch-sized buffer is allocated ON TOP of the corpus arena,
      // so for ~1 GB chunks it is where device memory runs out. A bare allocate let GpuRetryOOM
      // escape and fail the task (nf23 job 58, 2026-11-12: 6 task failures in stage 26.0); the
      // retry framework spills and retries instead.
      withResource(RmmRapidsRetryIterator.withRetryNoSplit[DeviceMemoryBuffer] {
        DeviceMemoryBuffer.allocate(ready.actualBytes)
      }) { batchBuf =>
        val base = batchBuf.getAddress
        exportedPtr = base
        logDebug(s"[RESS_ALLOC] tid=$tid before acceptInto->batch bytes=${ready.actualBytes} " +
          s"base=0x${java.lang.Long.toHexString(base)} arenaOff=$destOffset ${gpuMemState()}")
        val nvtx = new NvtxRange(
          s"RESS:reduce:acceptInto[tid=$tid,stream=${ready.streamId},bytes=${ready.actualBytes}]",
          NvtxColor.GREEN)
        val delivered =
          try {
            pushClient.acceptInto(appId, execId, ready.streamId, ready.batchId,
              ready.actualBytes, base, 0L).get()
          } finally nvtx.close()
        delivered.status match {
          case com.nvidia.spark.rapids.ress.rpc.BatchDelivered.Status.OK =>  // good
          case other =>
            throw new IllegalStateException(
              s"[RESS_HANDOFF] AcceptInto failed for batch=${ready.batchId} " +
                s"status=$other msg=${delivered.errorMessage}")
        }
        // [data|pad|offsets] lands at the same arena offsets the server used to write directly.
        corpus.copyIntoArena(destOffset, batchBuf, ready.actualBytes)
        Cuda.DEFAULT_STREAM.sync()
      }
      logDebug(s"[RESS_ALLOC] tid=$tid after  acceptInto->arena bytes=${ready.actualBytes} " +
        s"${gpuMemState()}")
      // Ordering with the server's write is the SERVER's obligation, discharged before it replies
      // OK -- see the delivery barrier in RessFetchHandler.doAcceptInto. acceptInto(...).get()
      // above is blocking, so by this line the bytes are visible and no sync is needed here.
      //
      // The previous comment here claimed the server's H2D "is NOT ordered against THIS thread's
      // default stream" and a deviceSynchronize() was needed. That diagnosis was WRONG (spec 008
      // research R8). The real defect was that the server's source buffer could silently be
      // PAGEABLE -- HostMemoryBuffer.allocate falls back when the pinned pool is exhausted -- and a
      // pageable-source cudaMemcpy H2D returns before the DMA lands. A device-wide sync here masked
      // that at the cost of stalling the whole reduce path, which is why it is now forbidden
      // (spec 008 FR-019). Fixed at the producer instead.
      // Read the
      // (blockCount+1)-long offsets table (at dest+dataLen) back to host BEFORE the NEXT accept
      // overwrites that tail; the block DATA is already in place in the arena at [dataBytes..).
      val blocks = ready.blockCount
      val hostOffsets = new Array[Long](blocks + 1)
      withResource(HostMemoryBuffer.allocate(offsetsLen)) { hostOff =>
        withResource(corpus.offsetsSlice(ready.dataLen, offsetsLen)) { offSlice =>
          hostOff.copyFromDeviceBuffer(offSlice)
        }
        var i = 0
        while (i <= blocks) { hostOffsets(i) = hostOff.getLong(i.toLong * 8L); i += 1 }
      }
      val realDataLen = hostOffsets(blocks)   // end of last block == unpadded data length
      corpus.recordBatch(realDataLen, hostOffsets, blocks)
      staged = true
    } finally {
      if (exportedPtr != 0L) {
        logInfo(s"[RESS_IPC_EXPORT_FREE] tid=$tid stream=${ready.streamId} " +
          s"batch=${ready.batchId} ptr=0x${java.lang.Long.toHexString(exportedPtr)} staged=$staged")
      }
      if (!staged) {
        try { pushClient.abortBatch(ready.streamId, ready.batchId) }
        catch { case t: Throwable =>
          logWarning(s"[RESS_ALLOC] tid=$tid abortBatch threw (surfaced): " +
            s"${t.getClass.getSimpleName}: ${t.getMessage}") }
      }
    }
    true
  }

  /** DEGRADED per-block path: assemble ONE BatchReady standalone into a ColumnarBatch using only a
   *  batch-sized device buffer (never the whole-partition corpus arena). Used when the corpus arena
   *  is refused by tryEnsureArena under device-memory pressure. Returns null for an empty batch. */
  private def assembleOneBatchStandalone(
      ready: com.nvidia.spark.rapids.ress.rpc.BatchReady): ColumnarBatch = {
    val tid = context.taskAttemptId()
    if (ready.actualBytes == 0L) return null
    val offsetsLen = validateBatchReady(ready, tid)
    val semNvtx = new NvtxRange(s"RESS:reduce:gpuAcquire[tid=$tid]", NvtxColor.YELLOW)
    try GpuSemaphore.acquireIfNecessary(context) finally semNvtx.close()
    // Batch-sized dest (data+pad+offsets == actualBytes) -- fits when the full-partition arena did not.
    // Under the retry framework for the same reason as stageIntoCorpus's batch buffer.
    withResource(RmmRapidsRetryIterator.withRetryNoSplit[DeviceMemoryBuffer] {
      DeviceMemoryBuffer.allocate(ready.actualBytes)
    }) { buf =>
      val dest = buf.getAddress
      logDebug(s"[RESS_ALLOC] tid=$tid before per-block accept bytes=${ready.actualBytes} " +
        s"dest=0x${java.lang.Long.toHexString(dest)} ${gpuMemState()}")
      var ok = false
      try {
        val nvtx = new NvtxRange(
          s"RESS:reduce:acceptIntoPerBlock[tid=$tid,stream=${ready.streamId}," +
            s"bytes=${ready.actualBytes}]", NvtxColor.GREEN)
        val delivered =
          // Fresh per-batch allocation, so dest is already an allocation base: offset 0.
          try pushClient.acceptInto(appId, execId, ready.streamId, ready.batchId,
            ready.actualBytes, dest, 0L).get()
          finally nvtx.close()
        delivered.status match {
          case com.nvidia.spark.rapids.ress.rpc.BatchDelivered.Status.OK =>
          case other =>
            throw new IllegalStateException(
              s"[RESS_HANDOFF] per-block AcceptInto failed for batch=${ready.batchId} " +
                s"status=$other msg=${delivered.errorMessage}")
        }
        // Server wrote [data|pad|offsets]: block data in [0,dataLen); (blockCount+1)-long offsets
        // table at [dataLen, dataLen+offsetsLen). assembleFromDeviceRaw reads block bounds from the
        // offsets, so a padded dataSlice is fine. No per-batch scratch beyond this one buffer.
        val schema = GpuColumnVector.from(dataTypes)
        val table =
          withResource(buf.slice(0L, ready.dataLen)) { dataSlice =>
            withResource(buf.slice(ready.dataLen, offsetsLen)) { offsetsSlice =>
              val t = KudoGpuSerializer.assembleFromDeviceRaw(schema, dataSlice, offsetsSlice)
              Cuda.DEFAULT_STREAM.sync()
              t
            }
          }
        val out = try GpuColumnVector.from(table, dataTypes) finally table.close()
        ok = true
        logDebug(s"[RESS_ALLOC] tid=$tid after  per-block assemble bytes=${ready.actualBytes} " +
          s"rows=${out.numRows()} ${gpuMemState()}")
        out
      } finally {
        if (!ok) {
          try pushClient.abortBatch(ready.streamId, ready.batchId) catch { case _: Throwable => }
        }
      }
    }
  }

  /**
   * Accumulates decoded kudo blocks from multiple BatchReady chunks into ONE contiguous device
   * buffer (the "corpus") plus a merged offsets table, so KudoGpuSerializer.assembleFromDeviceRaw
   * runs ONCE per ~assembleCorpusBytes instead of once per (tiny) BatchReady. Each staged batch's
   * block data is D2D-copied TIGHT against the previous batch's last block (matching the classic
   * GpuShuffleCoalesceExec kudo concatenation -- no inter-block alignment), and its per-batch
   * offsets are shifted by the running data offset into one global table written after all data.
   */
  private final class ReduceCorpus(val targetBytes: Long, val partitionBytes: Long) {
    private var arena: DeviceMemoryBuffer = null   // [ concatenated block data | merged offsets ]
    private var arenaCap: Long = 0L
    private var dataBytes: Long = 0L               // running end of concatenated block data
    // Block data recorded across every corpus of this read. Not reset by finish.
    private var recordedBytes: Long = 0L
    private val globalOffsets = new scala.collection.mutable.ArrayBuffer[Long]()  // block starts

    def isEmpty: Boolean = dataBytes == 0L && globalOffsets.isEmpty
    def atOrOverTarget: Boolean = dataBytes >= targetBytes

    /** Would the server's FULL write of `batchActualBytes` (data+pad+offsets) at the current
     *  offset, plus the eventual merged offsets table, overflow the arena? */
    def wouldOverflow(batchActualBytes: Long, extraBlocks: Int): Boolean = {
      if (arena == null) false
      else {
        val needed = dataBytes + batchActualBytes +
          8L * (globalOffsets.length.toLong + extraBlocks.toLong + 1L)
        needed > arenaCap
      }
    }

    /** Allocate the arena on first stage, sized to hold the target (or this batch, if bigger) plus
     *  slack for one more batch's data and the offsets table. */
    /** MUST match kudo's split_align (shuffle_split_detail.hpp) and the server-side
     *  DirectWireDecoder.KUDO_PARTITION_ALIGNMENT. Every kudo partition must START on this
     *  boundary or the GPU assemble faults with cudaErrorMisalignedAddress. */
    private val KUDO_PARTITION_ALIGNMENT = 64L

    def tryEnsureArena(minData: Long, blocksHint: Int): Boolean = {
      if (arena != null) return true
      val slack = 128L * 1024L * 1024L
      val offsetsRoom = 8L * 1024L * 1024L + 8L * (blocksHint.toLong + 1L)
      // Size the arena to what this read still has to deliver, not to the fixed target: a
      // partition's tail corpus held a full target-sized arena for a fraction of its bytes
      // (800096 run u: 96675200 data bytes in a 2290091696-byte arena). partitionBytes comes from
      // the map-output sizes, which are an estimate (HighlyCompressedMapStatus reports averages
      // for small blocks), so once the read has recorded that many bytes fall back to the target.
      val remaining = partitionBytes - recordedBytes
      val sizeFor = if (remaining > 0L) Math.min(targetBytes, remaining) else targetBytes
      val cap = (Math.max(sizeFor, minData) + slack + offsetsRoom + 7L) & ~7L
      //logInfo(s"[RESS_ALLOC] before corpus-arena dev-alloc bytes=$cap ${gpuMemState()}")
      com.nvidia.spark.rapids.RessCorpusArena.tryAllocate(cap)(DeviceMemoryBuffer.allocate)
      match {
        case Some(buf) =>
          arena = buf
          arenaCap = cap
          Cuda.DEFAULT_STREAM.sync()
          //logInfo(s"[RESS_ALLOC] after  corpus-arena dev-alloc bytes=$cap ${gpuMemState()}")
          true
        case None =>
          arena = null; arenaCap = 0L
          logWarning(s"[RESS_ALLOC] corpus-arena dev-alloc REFUSED bytes=$cap ${gpuMemState()} " +
            s"-> per-block degrade")
          false
      }
    }

    /** Base address of the arena allocation. cudaMemPoolExportPointer only accepts an
     *  allocation base, so this is what gets exported; the offset travels separately. */
    def arenaBase: Long = arena.getAddress

    /** D2D-copy `length` bytes of `src` into the arena at `offset` on this thread's stream. */
    def copyIntoArena(offset: Long, src: DeviceMemoryBuffer, length: Long): Unit =
      arena.copyFromDeviceBufferAsync(offset, src, 0L, length, Cuda.DEFAULT_STREAM)

    /** Running byte offset into the arena at which the server writes the NEXT batch. */
    def writeOffset: Long = dataBytes

    /** Device address the server should write the NEXT batch into: arena base + running offset. */
    def writeDest: Long = arena.getAddress + dataBytes

    /** Slice the batch's offsets table, which the server wrote at (writeDest + batchDataLen). Must
     *  be read before the next accept overwrites that tail. */
    def offsetsSlice(batchDataLen: Long, batchOffsetsLen: Long): DeviceMemoryBuffer =
      arena.slice(dataBytes + batchDataLen, batchOffsetsLen)

    /** Record a batch the server already wrote at [dataBytes, dataBytes+realDataLen): append its
     *  block starts (shifted by dataBytes) to the merged offsets table and advance. NO copy -- the
     *  block data is already in place; the server's pad+offsets tail is overwritten by the next
     *  accept (its offsets were captured above). */
    def recordBatch(realDataLen: Long, srcOffsets: Array[Long], batchBlocks: Int): Unit = {
      var k = 0
      while (k < batchBlocks) { globalOffsets += (dataBytes + srcOffsets(k)); k += 1 }
      recordedBytes += realDataLen
      // Advance to the next 64-BYTE BOUNDARY, not just past the data (spec 008 FR-007).
      //
      // realDataLen is the UNPADDED end of the last block. The server aligns blocks to 64 bytes
      // WITHIN a batch (DirectWireDecoder.computeLayout: alignUp(rawEnd, KUDO_PARTITION_ALIGNMENT)),
      // but this concatenation across batches used the unpadded length, so batch N+1's first block
      // started at an arbitrary offset. kudo's split_align is 64 and the GPU assemble requires every
      // partition to START 64-byte aligned, or int64/bitmask column buffers land at misaligned
      // absolute device addresses -> cudaErrorMisalignedAddress in the assemble reduce
      // (DirectWireDecoder.java:81-86, CudaJni.cpp:314). That is the q202 failure on 2026-08-27.
      //
      // Only reachable with MORE THAN ONE batch in a corpus, which is why it tracked the large
      // fan-in queries. The arena carries 128MiB of slack (tryEnsureArena), so <=63 bytes of
      // padding per batch is amply covered.
      dataBytes = (dataBytes + realDataLen + (KUDO_PARTITION_ALIGNMENT - 1L)) & ~(KUDO_PARTITION_ALIGNMENT - 1L)
    }

    /** Write the merged offsets table after the data, slice, and assembleFromDeviceRaw ONCE.
     *  Hands the arena to the spill framework; resets this corpus for reuse. */
    def finish(dataTypes: Array[org.apache.spark.sql.types.DataType]): ColumnarBatch = {
      val nBlocks = globalOffsets.length
      val offLen = 8L * (nBlocks.toLong + 1L)
      withResource(HostMemoryBuffer.allocate(offLen)) { hostOff =>
        var i = 0
        while (i < nBlocks) { hostOff.setLong(i.toLong * 8L, globalOffsets(i)); i += 1 }
        hostOff.setLong(nBlocks.toLong * 8L, dataBytes)   // terminator = total data length
        // The zero-copy accepts wrote into this arena via a raw device pointer; sync so all of
        // them (and any pending/sticky CUDA error) are settled before this offsets H2D, and log
        // the exact args -- a cudaErrorInvalidValue here means a bad arena ptr / OOB, not a size fit.
        logInfo(s"[RESS_CORPUS] finish arena=0x${java.lang.Long.toHexString(arena.getAddress)} " +
          s"arenaCap=$arenaCap dataBytes=$dataBytes offLen=$offLen nBlocks=$nBlocks " +
          s"recordedBytes=$recordedBytes partitionBytes=$partitionBytes")
        // Settle the accepts that produced dataBytes BEFORE asserting over it (spec 008 FR-005).
        // This check used to run ahead of the sync below, so it could evaluate against a dataBytes
        // derived from a read that had not yet settled -- making the assertion itself unreliable,
        // and reporting an arena-capacity fault for what was really a stale read upstream.
        Cuda.DEFAULT_STREAM.sync()
        require(dataBytes + offLen <= arenaCap,
          s"[RESS_CORPUS] offsets OOB dataBytes=$dataBytes offLen=$offLen arenaCap=$arenaCap")
        arena.copyFromHostBuffer(dataBytes, hostOff, 0L, offLen)
      }
      // Drain all the async D2D copies + the offsets H2D before assemble reads the arena.
      Cuda.DEFAULT_STREAM.sync()
      val dataLen = dataBytes
      val combined = arena
      arena = null; arenaCap = 0L; dataBytes = 0L; globalOffsets.clear()
      logInfo(s"[RESS_ALLOC] before assemble dataLen=$dataLen offLen=$offLen " +
        s"nBlocks=$nBlocks ${gpuMemState()}")
      val spillable = SpillableBuffer(combined, SpillPriorities.ACTIVE_ON_DECK_PRIORITY)
      val table = RmmRapidsRetryIterator.withRetryNoSplit(spillable) { sb =>
        withResource(sb.getDeviceBuffer()) { dev =>
          withResource(dev.slice(0L, dataLen)) { dataSlice =>
            withResource(dev.slice(dataLen, offLen)) { offsetsSlice =>
              val schema = GpuColumnVector.from(dataTypes)
              val assembled =
                KudoGpuSerializer.assembleFromDeviceRaw(schema, dataSlice, offsetsSlice)
              Cuda.DEFAULT_STREAM.sync()
              assembled
            }
          }
        }
      }
      val out = try GpuColumnVector.from(table, dataTypes) finally table.close()
      logInfo(s"[RESS_ALLOC] after  assemble dataLen=$dataLen rows=${out.numRows()} " +
        s"${gpuMemState()}")
      out
    }

    def close(): Unit = {
      if (arena != null) {
        try arena.close()
        catch { case t: Throwable =>
          logWarning(s"[RESS_ALLOC] corpus arena.close threw (surfaced): " +
            s"${t.getClass.getSimpleName}: ${t.getMessage}") }
        arena = null
      }
      globalOffsets.clear(); dataBytes = 0L; arenaCap = 0L
    }
  }

  private def validateBatchReady(
      ready: com.nvidia.spark.rapids.ress.rpc.BatchReady,
      tid: Long): Long = {
    val offsetsLen = ready.offsetsLen()
    val overflow = ready.dataLen > Long.MaxValue - offsetsLen
    val expectedBytes = if (overflow) Long.MinValue else ready.dataLen + offsetsLen
    if (ready.actualBytes < 0L || ready.dataLen < 0L || ready.blockCount < 0 ||
        offsetsLen <= 0L || (ready.dataLen & 7L) != 0L || (offsetsLen & 7L) != 0L ||
        overflow || expectedBytes != ready.actualBytes) {
      throw new IllegalStateException(
        s"[RESS_HANDOFF] invalid BatchReady metadata tid=$tid " +
          s"stream=${ready.streamId} batch=${ready.batchId} " +
          s"actualBytes=${ready.actualBytes} dataLen=${ready.dataLen} " +
          s"offsetsLen=$offsetsLen blockCount=${ready.blockCount} " +
          s"expectedBytes=$expectedBytes overflow=$overflow isLast=${ready.isLast}")
    }
    offsetsLen
  }
}