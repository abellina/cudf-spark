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

import java.io.OutputStream
import java.util.Optional
import java.util.concurrent.{CompletableFuture, ConcurrentHashMap, ConcurrentLinkedQueue, TimeUnit}

import scala.collection.JavaConverters._

import ai.rapids.cudf.{DeviceMemoryBuffer, NvtxColor, NvtxRange}
import com.nvidia.spark.rapids.ress.{RessClient, RessSupersededAttemptException}
import com.nvidia.spark.rapids.ress.rpc.IpcCopyAck
import org.apache.spark.TaskKilledException
import org.apache.spark.internal.Logging
import org.apache.spark.shuffle.api.{ShuffleMapOutputWriter, ShufflePartitionWriter, WritableByteChannelWrapper}
import org.apache.spark.shuffle.api.metadata.MapOutputCommitMessage

/**
 * GPU mempool IPC ShuffleMapOutputWriter for RESS.
 *
 * Per GPU batch: pass the device pointer to RessClient, which exports the
 * cudaMemPoolPtrExportData and sends IpcCopyRequest. RESS imports the pointer,
 * drains via D2H into pinned host memory, frees, acks. The writer is reused
 * across all GPU batches for one mapId; per-batch state is keyed by batchIndex.
 */
class RessShuffleMapOutputWriter(
                                  shuffleId: Int,
                                  mapId: Long,
                                  attemptId: Long,
                                  numPartitions: Int,
                                  ressClient: RessClient,
                                  components: RessShuffleExecutorComponents)
    extends ShuffleMapOutputWriter with Logging {

  // IPC: each data batch's device buffer is RETAINED (incRefCount) and held here until the server
  // acks the D2H, then the ack callback close()s it. commitViaIpc waits for that ack before it
  // returns, so a task holds at most one un-acked batch. The upstream partitioner still close()s the
  // carrier on the next pull -> the retained ref keeps the buffer alive until BOTH that close and
  // the ack-callback close run (refcount -> 0).
  /** Retained source buffer -> the batchIndex it was exported for, so a buffer whose ack
   *  never arrives can be named in an IpcReleaseRequest instead of being leaked. */
  private val pendingIpcBuffers = new ConcurrentHashMap[DeviceMemoryBuffer, Integer]()
  private val pendingAcks =
    new ConcurrentLinkedQueue[CompletableFuture[IpcCopyAck]]()

  private def registerPendingAck(
      fut: CompletableFuture[IpcCopyAck], buff: DeviceMemoryBuffer): Unit = {
    pendingAcks.add(fut)
    // The ack body carries only shuffleId and mapId, so there is nothing in it to inspect;
    // the server reports failure through callback.onFailure, which arrives as `err` below.
    fut.whenComplete((_: IpcCopyAck, err: Throwable) => {
      pendingIpcBuffers.remove(buff)
      try buff.close() catch {
        case _: Throwable => ()
      }
      if (err != null) {
        logWarning(s"[RESS] ipc ack failed shuffle=$shuffleId map=$mapId batch=$buff", err)
      }
    })
  }

  /** Durability barrier: wait for every outstanding IPC ack (server has D2H'd and registered the
   *  batch; it compresses and seals later) and ensure
   *  every retained device buffer is closed, before MapStatus is reported / on abort. Idempotent —
   *  a second call after the queue is drained is a no-op. MUST be invoked on the RESS write path
   *  (see RessShuffleWriter.consumeCarriers), which finalizes via consumeCarriers rather than
   *  commitAllPartitions; otherwise the task completes while async ingests are still reading the
   *  producer's (retained) source buffers, which then get reclaimed at task teardown -> the
   *  in-executor ress-ipc-ingest thread's cudaMemcpy faults (SEGV_ACCERR) on freed source memory. */
  private def awaitAndDrainPending(): Unit = {
    // Capture the FIRST ingest failure but keep draining so every retained buffer is closed; then
    // rethrow. Swallowing here let a batch whose async IPC ingest failed vanish silently while the
    // map still reported MapStatus=success -> reducers hang on a partition that never landed.
    var firstErr: Throwable = null
    // BOUNDED WAIT (spec 008 FR-008, Constitution II). This was an untimed f.get(). When server-side
    // ingest parked -- as it did on 2026-08-27, behind a raw-admission gate that had no deadline of
    // its own -- the writer parked behind it forever. One query needed a manual cancel after 11
    // minutes and another was killed by an external 120% cutoff; both showed exactly this frame. A
    // wait whose only termination is another party that has already failed is not a wait, it is a
    // deadlock.
    firstErr = RessShuffleMapOutputWriter.drainAcksWithDeadline(
      pendingAcks, ressClient.durableCommitTimeoutMs, shuffleId, mapId)
    // Do NOT close retained buffers here.
    //
    // These buffers are SHARED: the server has imported the device pointer and may still be
    // holding it -- queued behind the ingest budget, which has been observed stalling a borrow
    // for 125 s. The ack is the server telling us it is finished: it calls ipcFreePointer and
    // only then completes the callback, on both the success and the failure path. So the ack
    // callback in registerPendingAck is the only place allowed to close.
    //
    // Closing them here on "we stopped waiting" released memory the server was still reading.
    // It returns to the RMM pool, a later allocation lands on the same address, and that
    // allocation's FIRST peer copy fails with cudaErrorInvalidValue while the pointer still
    // reports cudaMemoryTypeDevice -- the exact signature seen in one cluster run, and the one
    // a producer-side use-after-free reproduces in isolation. One premature close poisons an
    // address and cascades: 804 failures grew from a handful of real ones.
    //
    // A buffer whose ack never arrives stays retained until task teardown. That costs device
    // memory; closing it early corrupts another task's data.
    // Anything still held here had no ack inside the deadline. Leaving it retained was a leak:
    // registerPendingAck only closes from fut.whenComplete, so a future that never completes is
    // a device buffer nothing ever frees -- 23 of them on one executor in that run, with
    // 224 of 228 device-allocation failures reporting "Device store spilled 0 bytes" because the
    // pool was full of memory the spill framework does not own.
    //
    // Closing them unilaterally is the other failure: a queued ingest would read freed memory.
    // So ask the server to release each one; its ack means no server thread will touch that
    // pointer again, and the close is safe. releaseIpc's future also completes exceptionally
    // when the request cannot be sent, which carries the same guarantee -- a server we cannot
    // reach cannot be reading the pointer either.
    releaseRetainedBuffers()
    if (firstErr != null) {
      if (RessSupersededAttemptException.isSuperseded(firstErr)) {
        // Another attempt of this map is authoritative, so this attempt's output was discarded
        // and there is nothing truthful for it to report. Spark resolves this the same way --
        // TaskSetManager turns an attempt that finishes after losing into TaskKilled, not a
        // failure -- and a killed task registers no MapStatus and does not count toward
        // maxFailures. Failing it instead aborted that run under speculation.
        throw new TaskKilledException(
          s"[RESS] map attempt superseded by another attempt that committed first " +
            s"shuffle=$shuffleId map=$mapId attempt=$attemptId: ${firstErr.getMessage}")
      }
      throw new java.io.IOException(
        s"[RESS] durable-commit barrier: an IPC handoff/ingest failed (map output incomplete) " +
          s"shuffle=$shuffleId map=$mapId -- failing task for clean recompute", firstErr)
    }
  }

  /** Block until every batch sent via commitBatch has been durably ingested by the server
   *  (server-side D2H complete + BypassMapState created; sealing happens after compression). MUST
   *  run before the map task
   *  reports MapStatus: otherwise write() returns while async IPC ingests are still in flight, so
   *  the driver can advertise a "finished" map whose state never landed on the owner and reducers
   *  fail non-recoverably with "[RESS] no map output state". The empty-input path already gets this
   *  barrier via commitAllPartitions. */
  /**
   * Release every buffer whose IpcCopyAck never arrived, then close it.
   *
   * Bounded like the ack drain it follows: a release that is itself not answered must not park
   * the task forever. On that timeout the buffer stays retained -- the one case where leaking is
   * correct, because we still have no statement from the server that it has stopped reading.
   */
  private def releaseRetainedBuffers(): Unit = {
    val held = pendingIpcBuffers.entrySet().asScala.toSeq
    if (held.isEmpty) return

    logWarning(s"[RESS] durable-commit barrier finished with ${held.size} retained buffer(s) " +
      s"whose ack never arrived shuffle=$shuffleId map=$mapId -- asking the server to release " +
      s"the exported pointer(s) before closing")

    val releases = held.map { e =>
      val buf = e.getKey
      ressClient.releaseIpc(shuffleId, mapId, e.getValue.intValue(), attemptId)
        .whenComplete { (ack, err) =>
          // Both outcomes mean the server is done with the pointer; see the call site.
          if (pendingIpcBuffers.remove(buf) != null) {
            try buf.close() catch { case _: Throwable => () }
          }
          if (err != null) {
            logWarning(s"[RESS] ipc release failed shuffle=$shuffleId map=$mapId " +
              s"batch=${e.getValue} -- closed the retained buffer anyway, the server cannot " +
              s"reach it either", err)
          }
        }
    }

    releases.foreach { f =>
      try f.get(ressClient.durableCommitTimeoutMs, TimeUnit.MILLISECONDS)
      catch {
        case _: Throwable => ()  // handled in whenComplete; the warning below reports the residue
      }
    }

    val stillHeld = pendingIpcBuffers.size()
    if (stillHeld > 0) {
      logWarning(s"[RESS] $stillHeld buffer(s) still retained after the release barrier " +
        s"shuffle=$shuffleId map=$mapId -- the server never confirmed it stopped reading them, " +
        s"so they are kept rather than closed")
    }
  }

  def awaitDurableCommit(): Unit = awaitAndDrainPending()

  /**
   * Whether the server already knows this map's batch count: a commitViaIpc call carried
   * isFinalBatch=true (set upstream by GpuCoalesceBatches / GpuSortExec), or sealMap ran. When
   * false after the batch loop, sealMap sends a SealMapRequest.
   */
  @volatile private var sentFinalIpc: Boolean = false

  /**
   * Index of the last batch sent to RESS. Sent batches are numbered densely 0, 1, 2, ... in
   * send order; batches with no rows are not sent and take no index. RESS seals a map once
   * batches 0..n-1 are all present, so a skipped index would keep the map from ever sealing.
   */
  @volatile private var lastIpcBatchIndex: Int = -1


  /**
   * Tell RESS the map is complete: its output is the batches sent so far, 0..lastIpcBatchIndex
   * (none if every batch had no rows). `numPartitions` is the batches' partition count.
   *
   * Needed because the partitioner iterator (see `RessShuffleWriter.consumeCarriers`) cannot
   * call `records.hasNext` mid-batch: the upstream `GpuShuffleExchangeExecBase.partNextBatch`
   * closes the previously yielded batch on the next pull, so the writer learns the last batch
   * only after the loop.
   *
   * No-op if a batch tagged final already told RESS (`sentFinalIpc=true`).
   */
  def sealMap(numPartitions: Int): Unit = {
    if (sentFinalIpc) return
    val numBatches = lastIpcBatchIndex + 1
    val tag = s"s=${shuffleId},m=${mapId},batches=${numBatches},seal"
    val fut = {
      NvtxRange.pushRange(s"RESS_IPC[$tag]:rpc-send", NvtxColor.DARK_GREEN)
      try {
        ressClient.sealMap(shuffleId, mapId, attemptId, numBatches, numPartitions)
      } finally NvtxRange.popRange()
    }
    fut.get()
    sentFinalIpc = true
  }

  def commitBatch(
      batchId: Int,
      data: DeviceMemoryBuffer,
      partitionByteOffsets: Array[Long],
      hasRows: Array[Boolean],
      isFinalBatch: Boolean): Array[Long] = {
    val totalBytes = data.getLength
    // A batch where no partition has rows carries nothing to serve: the kudo payload is a bare
    // header (36 bytes in practice). Handing it over IPC costs an exportPointer, a device-wide
    // synchronize, an RPC, an importPointer, a memcpy and a cudaFree -- per map -- to move zero
    // rows.
    //
    // It is also where the failures concentrate. In that run, shuffle=1 emitted 3000 of
    // these out of 8142 exports, all 36 bytes; the pool serves them from the bottom of its
    // address space and recycles the same addresses immediately, and every observed D2H failure
    // sat in that 128MB-936MB band on the FIRST use of a recycled offset. Skipping the handoff
    // removes both the cost and that churn. The skipped batch takes no IPC index, and the map is
    // still sealed by sealMap.
    if (!hasRows.exists(identity)) {
      logDebug(s"[RESS] commitBatch skipping IPC for an empty batch shuffle=$shuffleId " +
        s"map=$mapId batch=$batchId totalBytes=$totalBytes")
      computeBatchLengths(partitionByteOffsets, hasRows)
    } else {
      commitViaIpc(batchId, data.getAddress, totalBytes,
        partitionByteOffsets, hasRows, isFinalBatch, retainBuf = data)
      computeBatchLengths(partitionByteOffsets, hasRows)
    }
  }

  /**
   * IPC path: send IpcCopyRequest with the supplied isFinalBatch flag and wait
   * for the ack. RessClient owns the CUDA pointer export + stream sync. RPC
   * is sent eagerly so RESS starts importing + D2H'ing while the caller keeps
   * producing the next batch. Ack returns after RESS's memcpy(D2H) completes;
   * only then is it safe for the caller's withResource to close the device
   * buffer.
   *
   * isFinalBatch is supplied by the caller (driven by
   * GpuColumnVector.isTaggedAsFinalBatch on the upstream ColumnarBatch).
   * When true, this RPC carries the data and tells RESS it is the map's last
   * batch, so no SealMapRequest follows.
   */
  private def commitViaIpc(batchId: Int, devicePtr: Long, totalBytes: Long,
                           partitionByteOffsets: Array[Long], hasRows: Array[Boolean],
                           isFinalBatch: Boolean, retainBuf: DeviceMemoryBuffer): Unit = {
    components.bootstrapIpcOnce()
    // Dense index among sent batches; batchId also counts batches that were not sent.
    val ipcIndex = lastIpcBatchIndex + 1

    val tag = s"s=${shuffleId},m=${mapId},b=${ipcIndex},sz=${totalBytes}" +
      (if (isFinalBatch) ",final" else "")

    // RETAIN BEFORE PUBLISH. This used to call writeBatch first and incRefCount after, which is a
    // use-after-free window: in local mode writeBatch hands the request straight to directIpcCopy,
    // which submits to ipcIngestExecutor, so the ingest thread can be reading devicePtr BEFORE the
    // refcount is raised. The upstream owner is free to close the carrier in that window --
    // GpuShuffleExchangeExecBase.partNextBatch eagerly closes the previous `partitioned` array,
    // which is precisely the hazard the loop comment in RessShuffleWriter warns about.
    //
    // When it fires, the server ingests a buffer that no longer belongs to this batch: its length
    // stops matching the partitionByteOffsets computed moments earlier. Both are derived from
    // data.getLength (RessShuffleWriter.readPartitionByteOffsets sets offsets(numParts)=totalBytes),
    // so they CANNOT disagree unless the buffer changed underneath -- and the server throws
    //   "slab does not span the whole batch: ... offsets=[0..X] slabBytes=Y"
    // On 2026-08-27 those were ~200MB batches differing by ~1.3MB in BOTH directions, which is the
    // signature of another in-flight batch's buffer rather than of truncation.
    //
    // Same shape as the T121 "arm before publishing" fix: never hand a reference to an async
    // consumer before the reference is owned.
    if (retainBuf != null) {
      retainBuf.incRefCount()
      pendingIpcBuffers.put(retainBuf, Integer.valueOf(ipcIndex))
    }
    val fut = try {
      NvtxRange.pushRange(s"RESS_IPC[$tag]:rpc-send", NvtxColor.DARK_GREEN)
      try {
        ressClient.writeBatch(shuffleId, mapId, attemptId,
          ipcIndex, isFinalBatch, totalBytes, devicePtr,
          partitionByteOffsets, hasRows)
      } finally NvtxRange.popRange()
    } catch {
      case t: Throwable =>
        // Undo the retain ONLY when the request cannot have reached the server. writeBatch
        // exports the pointer and then sends the RPC; a throw after the send means the server
        // may already hold the imported pointer, and closing here is the same premature release
        // the durability barrier used to do. RessClient.writeBatch throws before sendRpc for
        // argument/connection errors (IllegalArgumentException, IllegalStateException,
        // IOException from getOrCreateConnection); anything else is treated as "may have been
        // published" and the buffer stays retained until an ack arrives or the task tears down.
        val publishedMaybe = !(t.isInstanceOf[IllegalArgumentException] ||
          t.isInstanceOf[IllegalStateException] ||
          t.isInstanceOf[java.io.IOException] || t.isInstanceOf[InterruptedException])
        if (retainBuf != null && !publishedMaybe && pendingIpcBuffers.containsKey(retainBuf)) {
          pendingIpcBuffers.remove(retainBuf)
          try retainBuf.close() catch { case _: Throwable => () }
        } else if (retainBuf != null) {
          logWarning(s"[RESS] writeBatch threw after the request may have been published " +
            s"shuffle=$shuffleId map=$mapId batch=$ipcIndex -- keeping the buffer retained " +
            s"rather than closing one the server may still hold", t)
        }
        throw t
    }
    registerPendingAck(fut, retainBuf)
    // Wait for this batch's ack before producing the next one. Un-acked batches are device memory
    // the spill framework does not own; when server ingest falls behind (its host budget held by
    // batches still compressing), a task that does not wait keeps producing and retains every
    // batch the server has queued, until the GPU pool is full of them. The ack outcome is not
    // handled here: the future stays in pendingAcks and awaitAndDrainPending reports a failure
    // or a timeout at commit, as it does for every batch.
    RessShuffleMapOutputWriter.awaitAck(fut, ressClient.durableCommitTimeoutMs)

    if (isFinalBatch) sentFinalIpc = true
    lastIpcBatchIndex = ipcIndex
  }

  /**
   * Per-partition byte lengths for one batch's output. Empty partitions
   * (`!hasRows(i)`) report 0 so reducers skip the fetch.
   */
  private def computeBatchLengths(
      partitionByteOffsets: Array[Long],
      hasRows: Array[Boolean]): Array[Long] = {
    val maxI = math.min(numPartitions, partitionByteOffsets.length - 1)
    if (maxI < numPartitions) {
      // numPartitions is spark.sql.shuffle.partitions. AQE coalesces the shuffle below that, so
      // a batch carries offsets for the coalesced count and the partitions above it do not exist.
      logDebug(s"[RESS] commitBatch offsets.length=${partitionByteOffsets.length} covers " +
        s"$maxI of numPartitions=$numPartitions shuffle=$shuffleId map=$mapId; " +
        s"partitions $maxI..${numPartitions - 1} report 0 bytes.")
    }
    val out = new Array[Long](numPartitions)
    var i = 0
    while (i < maxI) {
      out(i) = if (hasRows != null && !hasRows(i)) {
        0L
      } else {
        partitionByteOffsets(i + 1) - partitionByteOffsets(i)
      }
      i += 1
    }
    out
  }

  /** No-op partition writer — data is already in the pool slice via D2H. */
  override def getPartitionWriter(reducePartitionId: Int): ShufflePartitionWriter = {
    new ShufflePartitionWriter {
      override def openStream(): OutputStream = new OutputStream {
        override def write(b: Int): Unit = {}
        override def write(b: Array[Byte], off: Int, len: Int): Unit = {}
      }
      override def openChannelWrapper(): Optional[WritableByteChannelWrapper] = Optional.empty()
      override def getNumBytesWritten: Long = 0L
    }
  }

  /** Required ShuffleMapOutputWriter override. The live RESS path
   *  (RessShuffleWriter.consumeCarriers) builds MapStatus lengths inline via commitBatch and
   *  never reaches this method — it is only invoked for the empty-input case, which has no
   *  batches to report. Drains any pending IPC acks and returns zero lengths.
   */
  override def commitAllPartitions(checksums: Array[Long]): MapOutputCommitMessage = {
    // Barrier: all async IPC pushes must be acked (server D2H'd + registered) and their device
    // buffers closed before we report MapStatus.
    awaitAndDrainPending()
    MapOutputCommitMessage.of(new Array[Long](numPartitions))
  }

  override def abort(error: Throwable): Unit = {
    awaitAndDrainPending()
  }
}

object RessShuffleMapOutputWriter {
  /** Waits until `fut` completes or `timeoutMs` passes (no limit when `timeoutMs` <= 0), without
   *  inspecting the outcome. */
  def awaitAck(fut: java.util.concurrent.Future[_], timeoutMs: Long): Unit = {
    try {
      if (timeoutMs > 0L) {
        fut.get(timeoutMs, java.util.concurrent.TimeUnit.MILLISECONDS)
      } else {
        fut.get()
      }
    } catch {
      case _: java.util.concurrent.TimeoutException => ()
      case _: java.util.concurrent.ExecutionException => ()
    }
  }

  /**
   * Drain every pending acknowledgement, bounded by `timeoutMs` overall, returning the FIRST error
   * or null. Extracted from awaitAndDrainPending so the bound is testable without a live
   * RessClient -- before spec 008 this path had no test at all, and its untimed `f.get()` is what
   * parked two queries on 2026-08-27 (both showed this exact frame).
   *
   * Keeps draining after the first failure so every retained buffer is still released; swallowing
   * instead would let a batch whose ingest failed vanish while the map reported success.
   *
   * timeoutMs <= 0 restores the old unbounded behaviour and is only for reproducing it in tests.
   *
   * Public because RessDurableCommitSuite lives outside this package; it is a pure function over a
   * queue of futures and holds no writer state.
   */
  def drainAcksWithDeadline(
      acks: java.util.Queue[_ <: java.util.concurrent.Future[_]],
      timeoutMs: Long,
      shuffleId: Int,
      mapId: Long): Throwable = {
    var firstErr: Throwable = null
    val deadlineNs = System.nanoTime() + timeoutMs * 1000000L
    var f = acks.poll()
    while (f != null) {
      try {
        if (timeoutMs > 0L) {
          val remainingMs = math.max(1L, (deadlineNs - System.nanoTime()) / 1000000L)
          f.get(remainingMs, java.util.concurrent.TimeUnit.MILLISECONDS)
        } else {
          f.get()
        }
      } catch {
        case t: java.util.concurrent.TimeoutException =>
          if (firstErr == null) {
            firstErr = new java.io.IOException(
              s"[RESS] durable-commit barrier timed out after ${timeoutMs}ms waiting for an IPC " +
                s"ingest acknowledgement shuffle=$shuffleId map=$mapId -- the server-side ingest " +
                s"is not making progress; failing the task rather than parking forever", t)
          }
        case t: Throwable => if (firstErr == null) firstErr = t
      }
      f = acks.poll()
    }
    firstErr
  }

}
