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

import ai.rapids.cudf.{Cuda, HostMemoryBuffer}
import com.nvidia.spark.rapids.{GpuKudoSerializedPartitionedColumn, GpuSemaphore, NvtxRegistry}
import com.nvidia.spark.rapids.Arm.closeOnExcept

import org.apache.spark.TaskContext
import org.apache.spark.shuffle.ShuffleWriteMetricsReporter
import org.apache.spark.shuffle.api.ShuffleExecutorComponents
import org.apache.spark.shuffle.sort.io.RessShuffleMapOutputWriter
import org.apache.spark.sql.execution.metric.SQLMetric
import org.apache.spark.sql.rapids.{RapidsShuffleWriter, ShuffleHandleWithMetrics}
import org.apache.spark.sql.rapids.execution.GpuShuffleExchangeExecBase.{METRIC_DATA_SIZE,
  METRIC_RESS_WRITE_IPC_ACK_TIME}
import org.apache.spark.sql.vectorized.ColumnarBatch
import org.apache.spark.storage.BlockManagerId

/**
 * Writer used when `spark.rapids.ress.enabled` is true. Records arriving here are
 * single-column [[ColumnarBatch]] carriers wrapping a
 * [[GpuKudoSerializedPartitionedColumn]] — the producer ([[com.nvidia.spark.rapids.GpuPartitioning]])
 * runs the GPU kudo split-and-serialize kernel and emits one carrier per upstream
 * batch with sentinel partitionId=0. This writer:
 *
 *   - extracts the device buffers + per-partition row mask from each carrier,
 *   - D2Hs the small per-partition byte-offsets buffer to build the host-side
 *     `partitionByteOffsets` array,
 *   - hands everything to [[RessShuffleMapOutputWriter.commitBatch]], which
 *     fires the IPC commit + seal RPC,
 *   - accumulates per-partition byte lengths inline and packs them into the
 *     [[MapStatus]].
 *
 * Distinct from [[RapidsShuffleThreadedWriter]] (the classic non-RESS multithreaded
 * writer): no merger threads, no SpillablePartialFileHandle, no per-partition slots,
 * no Spark shuffle file — the writer just consumes carriers and lets the RESS server
 * track everything.
 */
class RessShuffleWriter[K, V](
    handle: ShuffleHandleWithMetrics[K, V, V],
    mapId: Long,
    writeMetrics: ShuffleWriteMetricsReporter,
    shuffleExecutorComponents: ShuffleExecutorComponents,
    ressBlockManagerId: BlockManagerId)
    extends RapidsShuffleWriter[K, V] {

  private val dep = handle.dependency
  private val shuffleId = dep.shuffleId
  private val numPartitions = dep.partitioner.numPartitions

  // dataSize SQL metric on the GpuShuffleExchangeExec (uncompressed/in-memory bytes
  // shipped via this exchange). The non-RESS path bumps this in
  // GpuColumnarBatchSerializer when serializing batches; the RESS path bypasses that
  // serializer (data is already kudo-serialized on the GPU and shipped via IPC), so
  // we must bump it here. Without it BroadcastExchange.computeStats() reports
  // sizeInBytes=0 and AQE happily promotes outer joins to BHJ on builds that are
  // actually GBs.
  private val dataSizeMetric: Option[SQLMetric] = handle.metrics.get(METRIC_DATA_SIZE)

  // The executor's share of the RESS write is the handoff: D2H, the IPC commit, and the wait for
  // the server's IpcCopyAck. The ack fires once the server has D2H'd and registered the batch,
  // before it compresses, so compression is the server's to report and is not in this number.
  private val ipcAckTimeMetric: Option[SQLMetric] =
    handle.metrics.get(METRIC_RESS_WRITE_IPC_ACK_TIME)

  // Per-partition byte lengths produced by the last write() call. Spark's
  // ShuffleWriter#getPartitionLengths is called after write() to populate
  // MapStatus tracking.
  private var partitionLengths: Array[Long] = Array.emptyLongArray

  override def write(records: Iterator[Product2[K, V]]): Unit = {
    // RapidsShuffleThreadedWriter reports both of these on the non-RESS path; without them a RESS
    // trace carries no write range and the shuffle-write time reads 0.0 s. This covers the
    // executor's work only -- consuming carriers, the D2H, the IPC commits and the durability
    // barrier. The server compresses after it acks, and reports that itself.
    val writeStartNs = System.nanoTime()
    try {
      NvtxRegistry.RESS_WRITER_WRITE {
        writeInternal(records)
      }
    } finally {
      writeMetrics.incWriteTime(System.nanoTime() - writeStartNs)
    }
  }

  private def writeInternal(records: Iterator[Product2[K, V]]): Unit = {
    val mapOutputWriter = shuffleExecutorComponents.createMapOutputWriter(
      shuffleId, mapId, numPartitions)
    mapOutputWriters += mapOutputWriter

    val ressWriter = mapOutputWriter match {
      case w: RessShuffleMapOutputWriter => w
      case other =>
        throw new IllegalStateException(
          s"RessShuffleWriter requires a RessShuffleMapOutputWriter, " +
            s"got ${other.getClass.getName}")
    }

    val partLengths = if (!records.hasNext) {
      // Empty input — produce empty MapStatus lengths.
      ressWriter.commitAllPartitions(Array.emptyLongArray).getPartitionLengths
    } else {
      consumeCarriers(records, ressWriter)
    }

    partitionLengths = partLengths
    myMapStatus = Some(getMapStatus(ressBlockManagerId, partLengths, mapId))
  }

  override def getPartitionLengths(): Array[Long] = partitionLengths

  /**
   * Iterate carrier records; for each, extract the device pointers + offsets +
   * has-rows mask, D2H the small offsets buffer, and call
   * [[RessShuffleMapOutputWriter.commitBatch]] (one call per batch — the writer
   * fires the IPC commit, optional seal RPC, and returns per-partition byte
   * lengths).
   *
   * Per-partition lengths are accumulated inline into a single `partLengths`
   * array — no intermediate per-batch buffer — and `dataSizeMetric` is bumped
   * per batch so AQE sees real bytes shipped instead of zero.
   *
   * `isFinal` is `carrier.isFinalBatch || !records.hasNext`: if upstream tagged
   * the batch we trust it; otherwise we fall back to the iterator state. Not
   * every upstream operator sets the tag (only `GpuCoalesceBatches` /
   * `GpuSortExec` do), and `records.hasNext` may force the upstream to
   * materialize the next item — see refactor_requests.md for follow-up work.
   */
  private def consumeCarriers(
      records: Iterator[Product2[K, V]],
      ressWriter: RessShuffleMapOutputWriter): Array[Long] = {
    val partLengths = new Array[Long](numPartitions)
    var batchId = 0
    // Partition count of the batches, for the post-loop sealMap (the batches can carry fewer
    // partitions than numPartitions when AQE coalesced the shuffle).
    var batchPartitions = -1

    while (records.hasNext) {
      val record = records.next()
      val batch = record._2.asInstanceOf[ColumnarBatch]
      // The upstream `Iterator[Product2[Int, ColumnarBatch]]` (in
      // GpuShuffleExchangeExecBase.partNextBatch) owns the batch lifecycle:
      // it closes the previously yielded `partitioned` array's batches on the
      // NEXT pull. Closing the batch here would double-close the carrier's
      // DeviceMemoryBuffers. Only close on exception so we don't leak if
      // commitBatch throws.
      //
      // Important: do NOT call `records.hasNext` inside the body. Upstream's
      // partNextBatch eagerly closes the current `partitioned` array on the
      // next hasNext call, which kills the carrier's data/offsets buffers
      // mid-flight. So the writer learns the last batch only after the loop and
      // seals the map with the post-loop `sealMap`. (A batch tagged final by
      // GpuCoalesceBatches/GpuSortExec tells RESS directly, and sealMap is then a
      // no-op.)
      closeOnExcept(batch) { _ =>
        require(batch.numCols() == 1,
          s"RESS carrier batch must have exactly 1 column, got ${batch.numCols()}")
        val carrier = batch.column(0).asInstanceOf[GpuKudoSerializedPartitionedColumn]
        val partitionByteOffsets = readPartitionByteOffsets(
          carrier.data.getLength, carrier.offsets, carrier.numPartitions)
        val lengths = ressWriter.commitBatch(batchId, carrier.data,
          partitionByteOffsets, carrier.hasRows, carrier.isFinalBatch)
        accumulateLengths(partLengths, lengths)
        batchPartitions = partitionByteOffsets.length - 1
        batchId += 1
      }
      // Drop the GPU semaphore so other tasks can run while we wait for the next upstream
      // batch — the next records.next() re-enters the partitioner, which re-acquires.
      //
      // commitBatch is non-blocking: it pushes the batch and returns, so the server's ack has
      // NOT necessarily arrived here and the D2H may still be in flight. What bounds that is
      // the durability barrier below — awaitAndDrainPending() blocks on every outstanding ack
      // before MapStatus is reported — not this release. Moving the release into the ack
      // callback would tie GPU occupancy to server-side D2H latency; that trade has not been
      // measured (refactor_requests.md).
      GpuSemaphore.releaseIfNecessary(TaskContext.get())
      // Two-gate admission: the task's reads are done and this batch is committed, so its device
      // reservation goes back to the gate (no-op when the gate is off).
      if (RessShuffleWriter.releaseGateAtWrite) {
        com.nvidia.spark.rapids.ress.RessDeviceGate.releaseEarly(TaskContext.get().taskAttemptId())
      }
    }

    if (batchId > 0) {
      ressWriter.sealMap(batchPartitions)
    }

    // DURABILITY BARRIER: block until the server has D2H'd + registered EVERY batch before
    // this map returns and reports MapStatus. commitBatch pushes each batch non-blocking, so without
    // this the writer can finish while async ingests are still in flight -> the driver marks the map
    // "finished" while its BypassMapState was never created on the owner, and reducers then fail with
    // "[RESS] no map output state" (non-recoverable, see RessShuffleReader FetchFailed conversion).
    val ackStartNs = System.nanoTime()
    try {
      ressWriter.awaitDurableCommit()
    } finally {
      ipcAckTimeMetric.foreach(_ += System.nanoTime() - ackStartNs)
    }

    partLengths
  }

  /**
   * Add a per-batch byte-length array into the running per-partition total and
   * bump the dataSize metric by the batch's total bytes.
   */
  private def accumulateLengths(partLengths: Array[Long], batchLengths: Array[Long]): Unit = {
    var batchTotal = 0L
    var i = 0
    val n = math.min(batchLengths.length, partLengths.length)
    while (i < n) {
      val v = batchLengths(i)
      partLengths(i) += v
      batchTotal += v
      i += 1
    }
    dataSizeMetric.foreach(_ += batchTotal)
    // Spark's shuffle-write byte metric. The RESS path ships the payload via IPC
    // (no shuffle file), so nothing else counts these bytes -- without this the
    // UI/task "shuffle bytes written" shows only base map-output metadata (KiB)
    // while reducers read the full payload (GBs). batchTotal is the same
    // per-partition byte sum that builds MapStatus, so write bytes now match the
    // reported partition lengths (and the shuffle-read side).
    writeMetrics.incBytesWritten(batchTotal)
  }

  /**
   * D2H the small per-partition byte-offsets buffer into a host-side array.
   * The buffer is `(numPartitions + 1)` longs; the last entry is `totalBytes`,
   * the others are kudo-table starts inside the concatenated `data` buffer.
   * For `numPartitions == 1` we don't need to read the buffer at all.
   */
  private def readPartitionByteOffsets(
      totalBytes: Long,
      offsetsDevice: ai.rapids.cudf.DeviceMemoryBuffer,
      numParts: Int): Array[Long] = {
    val partitionByteOffsets = new Array[Long](numParts + 1)
    partitionByteOffsets(numParts) = totalBytes
    if (numParts > 1) {
      val hostBuf = HostMemoryBuffer.allocate(offsetsDevice.getLength)
      try {
        hostBuf.copyFromDeviceBufferAsync(offsetsDevice, Cuda.DEFAULT_STREAM)
        Cuda.DEFAULT_STREAM.sync()
        val elemSize = hostBuf.getLength / (numParts + 1)
        var i = 1
        while (i < numParts) {
          partitionByteOffsets(i) = hostBuf.getLong(i * elemSize)
          i += 1
        }
      } finally {
        hostBuf.close()
      }
    }
    partitionByteOffsets
  }
}

object RessShuffleWriter {
  /** spark.rapids.ress.reader.deviceGateReleaseAtWrite (read once per executor). */
  lazy val releaseGateAtWrite: Boolean =
    new com.nvidia.spark.rapids.RapidsConf(org.apache.spark.SparkEnv.get.conf)
      .ressReaderDeviceGateReleaseAtWrite
}
