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

package com.nvidia.spark.rapids.ress.store

import java.util.{ArrayList => JArrayList}

import ai.rapids.cudf.HostMemoryBuffer
import com.nvidia.spark.rapids.ress.RessShuffleService
import com.nvidia.spark.rapids.ress.memory.MultiTierManagedBuffer
import org.scalatest.BeforeAndAfterEach
import org.scalatest.funsuite.AnyFunSuite

/** Serving one (partition, batch) block from the tier that has it: the raw slab while the batch
 *  compresses, then compressed memory. Compress-done publishes compressed memory before it
 *  unpublishes the raw slab, so a serve racing it finds one of the two. A block that eviction
 *  takes while a serve references it stays valid until the serve releases it. */
class MapOutputServeTierSuite extends AnyFunSuite with BeforeAndAfterEach {

  // MapOutput.HandoffAlgo reads the service conf once, on first use, for the whole JVM. Use the
  // stock-reader setting the suites that start the service expect.
  override def beforeEach(): Unit = {
    val conf = new java.util.HashMap[String, String]()
    conf.put("spark.rapids.ress.reader.defaultApi", "true")
    RessShuffleService.initConfForTests(conf)
  }

  override def afterEach(): Unit = {
    MapOutput.handoffTierGapForTests = null
  }

  /** A map with one batch holding one 8-byte partition, its raw slab published. */
  private def oneBlockMap(): (MapOutput, MapOutputBatch, HostMemoryBuffer) = {
    val map = new MapOutput(null, null, new MapOutputId("app", 214, 29705L), "exec", 1L, 1)
    val batch = map.addBatch(0, Array(0L, 8L), null)
    val slab = HostMemoryBuffer.allocate(8)
    batch.rawSlab = slab
    (map, batch, slab)
  }

  /** Compress-done as MapOutputBatchWrite runs it: publish the compressed block, then
   *  unpublish and release the raw slab. */
  private def compressDone(batch: MapOutputBatch, slab: HostMemoryBuffer): HostMemoryBuffer = {
    val comp = HostMemoryBuffer.allocate(8)
    batch.publishCompressed(0, comp, 8)
    batch.rawSlab = null
    slab.close()
    comp
  }

  test("compress-done landing between the tier reads still serves the block") {
    val (map, batch, slab) = oneBlockMap()
    var comp: HostMemoryBuffer = null
    MapOutput.handoffTierGapForTests = () => { comp = compressDone(batch, slab) }
    val chunks = new JArrayList[MultiTierManagedBuffer.BodyChunk]()
    map.appendHandoffBlock(0, 0, chunks, null)
    assert(chunks.size == 1)
    assert(comp != null && comp.getRefCount == 2, "the compressed tier must be the one served")
    MultiTierManagedBuffer.releaseUnservedChunks(chunks)
    assert(comp.getRefCount == 1)
    assert(slab.getRefCount == 0, "the raw slab must be freed once the serve drops its pin")
    comp.close()
  }

  test("the raw tier is served while compression is still running") {
    val (map, _, slab) = oneBlockMap()
    val chunks = new JArrayList[MultiTierManagedBuffer.BodyChunk]()
    map.appendHandoffBlock(0, 0, chunks, null)
    assert(chunks.size == 1)
    assert(slab.getRefCount == 2, "the raw chunk must hold its own reference on the slab")
    MultiTierManagedBuffer.releaseUnservedChunks(chunks)
    assert(slab.getRefCount == 1)
    slab.close()
  }

  test("the compressed tier is served after compress-done and the raw pin is dropped") {
    val (map, batch, slab) = oneBlockMap()
    val comp = compressDone(batch, slab)
    val chunks = new JArrayList[MultiTierManagedBuffer.BodyChunk]()
    map.appendHandoffBlock(0, 0, chunks, null)
    assert(chunks.size == 1)
    assert(comp.getRefCount == 2)
    MultiTierManagedBuffer.releaseUnservedChunks(chunks)
    assert(comp.getRefCount == 1)
    comp.close()
  }

  test("a block evicted while a serve references it stays valid until the serve releases it") {
    val (map, batch, slab) = oneBlockMap()
    val comp = compressDone(batch, slab)
    comp.setByte(0, 42.toByte)
    val chunks = new JArrayList[MultiTierManagedBuffer.BodyChunk]()
    map.appendHandoffBlock(0, 0, chunks, null)
    assert(comp.getRefCount == 2)

    // Eviction takes the block and releases the slot's reference.
    val taken = batch.takeBlock(0)
    assert(taken eq comp)
    taken.close()
    assert(!batch.isResident(0))
    assert(comp.getRefCount == 1, "the serve's reference keeps the block")
    assert(comp.getByte(0) == 42.toByte)

    // A later serve finds the block in no tier.
    val later = new JArrayList[MultiTierManagedBuffer.BodyChunk]()
    intercept[IllegalStateException](map.appendHandoffBlock(0, 0, later, null))

    MultiTierManagedBuffer.releaseUnservedChunks(chunks)
    assert(comp.getRefCount == 0)
  }

  test("a range waiter completes when the last block of the range is published") {
    val map = new MapOutput(null, null, new MapOutputId("app", 214, 29706L), "exec", 1L, 2)
    val batch = map.addBatch(0, Array(0L, 8L, 16L), null)
    map.recordNumBatches(1)
    val waiter = map.registerRangeWaiter(0, 2)
    assert(!waiter.isDone)
    val c0 = HostMemoryBuffer.allocate(8)
    batch.publishCompressed(0, c0, 8)
    map.signalRangeWaiters(0)
    assert(!waiter.isDone, "partition 1 is not published yet")
    val c1 = HostMemoryBuffer.allocate(8)
    batch.publishCompressed(1, c1, 8)
    map.signalRangeWaiters(1)
    assert(waiter.isDone && !waiter.isCompletedExceptionally)
    Seq(batch.takeBlock(0), batch.takeBlock(1)).foreach(_.close())
  }

  test("tear-down fails a pending range waiter") {
    val map = new MapOutput(null, null, new MapOutputId("app", 214, 29707L), "exec", 1L, 1)
    map.addBatch(0, Array(0L, 8L), null)
    map.recordNumBatches(1)
    val waiter = map.registerRangeWaiter(0, 1)
    map.failAllRangeWaiters(new IllegalStateException("removed"))
    assert(waiter.isCompletedExceptionally)
  }

  test("an uncompressed block is sized at the codec bound, a compressed one at its length") {
    // The serve plans chunk boundaries before the blocks are built. A block still in the raw
    // slab may be served raw or, if compression lands first, compressed; and compression can
    // make a block larger than its raw size. Either way it must not be counted as 0 bytes.
    val (map, batch, slab) = oneBlockMap()
    val bound = MapOutput.uncompressedBlockBound(8L)
    assert(bound >= 8L, "the bound must cover serving the raw bytes")
    assert(map.rangeCompressedBytes(0, 1) >= bound)
    val plan = new JArrayList[RessMapOutputServe.SplitBlockRef]()
    map.appendBlockPlan(0, 1, plan)
    assert(plan.size == 1 && plan.get(0).wireBytes >= bound)

    compressDone(batch, slab)
    assert(map.rangeCompressedBytes(0, 1) == 8L, "a compressed block counts its exact length")
    // The slot holds the only reference to the compressed block.
    batch.takeBlock(0).close()
  }
}
