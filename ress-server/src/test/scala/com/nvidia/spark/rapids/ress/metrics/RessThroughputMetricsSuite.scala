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

package com.nvidia.spark.rapids.ress.metrics

import scala.collection.JavaConverters._
import scala.collection.mutable

import com.codahale.metrics.{Counter, Gauge, Meter, MetricRegistry}
import org.apache.hadoop.metrics2.{AbstractMetric, MetricsCollector, MetricsInfo, MetricsRecordBuilder, MetricsTag}
import org.scalatest.funsuite.AnyFunSuite

/**
 * Spec 010 US4 (T043): RESS throughput counters live in one Dropwizard registry, are cumulative and counted
 * with NVTX off, and every reader (NVTX sampler, metrics2, Spark Source) reads that registry.
 */
class RessThroughputMetricsSuite extends AnyFunSuite {

  private def count(name: String): Long =
    RessThroughputMetrics.registry().getMetrics.get(name) match {
      case m: Meter => m.getCount
      case c: Counter => c.getCount
      case g: Gauge[_] => g.getValue.asInstanceOf[Number].longValue()
      case other => fail(s"$name not registered (got $other)")
    }

  test("byte counters count with NVTX disabled and are never reset by a read") {
    val names = Seq("ingestRawBytes", "compressRawBytes", "drainCompBytes", "fetchCompBytes",
      "decompressRawBytes", "decompressCompBytes")
    val before = names.map(n => n -> count(n)).toMap
    RessGauges.addIngest(10L)
    RessGauges.addCompress(20L)
    RessGauges.addDrain(30L)
    RessGauges.addFetch(40L)
    RessGauges.addDecompress(50L, 60L)
    val expect = Map("ingestRawBytes" -> 10L, "compressRawBytes" -> 20L, "drainCompBytes" -> 30L,
      "fetchCompBytes" -> 40L, "decompressRawBytes" -> 50L, "decompressCompBytes" -> 60L)
    names.foreach { n => assert(count(n) - before(n) === expect(n), n) }
    // A second read sees the same cumulative value.
    names.foreach { n => assert(count(n) - before(n) === expect(n), n) }
  }

  test("non-positive amounts are ignored") {
    val b = count("compressRawBytes")
    RessGauges.addCompress(0L)
    RessGauges.addCompress(-5L)
    assert(count("compressRawBytes") === b)
  }

  test("codec and disk-write per-thread bytes/nanos totals") {
    val b0 = count("compressCodecBytes"); val n0 = count("compressCodecNanos")
    val w0 = count("diskWriteBytes"); val wn0 = count("diskWriteNanos")
    RessGauges.addCompressCodec(1000L, 2000L)
    RessGauges.addDiskWrite(300L, 400L)
    assert(count("compressCodecBytes") - b0 === 1000L)
    assert(count("compressCodecNanos") - n0 === 2000L)
    assert(count("diskWriteBytes") - w0 === 300L)
    assert(count("diskWriteNanos") - wn0 === 400L)
  }

  test("ingest wait, waiters and outstanding chunks") {
    val ms0 = count("ingestWaitMs"); val w0 = count("ingestWaiters")
    val c0 = count("outstandingChunks")
    RessGauges.addIngestWaitMs(7L)
    RessGauges.incIngestWait()
    RessGauges.incOutstandingChunks()
    assert(count("ingestWaitMs") - ms0 === 7L)
    assert(count("ingestWaiters") - w0 === 1L)
    assert(count("outstandingChunks") - c0 === 1L)
    RessGauges.decIngestWait()
    RessGauges.decOutstandingChunks()
    assert(count("ingestWaiters") === w0)
    assert(count("outstandingChunks") === c0)
  }

  test("CountDelta returns bytes added since the previous read, from the cumulative count") {
    val m = new Meter()
    m.mark(5L)
    val d = new RessThroughputMetrics.CountDelta(m)
    assert(d.next() === 0L) // starts at the count current when created
    m.mark(100L)
    assert(d.next() === 100L)
    assert(d.next() === 0L)
    m.mark(1L); m.mark(2L)
    assert(d.next() === 3L)
    assert(m.getCount === 108L) // the meter itself is never reset
  }

  test("per-thread rate delta sums each thread's bytes/second over the interval") {
    val acc = new RessThroughputMetrics.PerThreadBytesNanos()
    val d = acc.newRateDelta()
    // Thread A: 2 MB in 1 ms codec time = 2000 MB/s; thread B: 1 MB in 1 ms = 1000 MB/s.
    val ta = new Thread(() => acc.add(2000000L, 1000000L))
    val tb = new Thread(() => acc.add(1000000L, 1000000L))
    ta.start(); tb.start(); ta.join(); tb.join()
    assert(math.abs(d.nextSumMBs() - 3000.0) < 1e-6)
    assert(d.nextSumMBs() === 0.0) // nothing since the last read
    assert(acc.totalBytes() === 3000000L)
    assert(acc.totalNanos() === 2000000L)
  }

  test("every throughput metric is registered before anything is counted") {
    val names = RessThroughputMetrics.registry().getNames.asScala
    Seq("ingestRawBytes", "compressRawBytes", "compressCodecBytes", "compressCodecNanos",
      "diskWriteBytes", "diskWriteNanos", "drainCompBytes", "fetchCompBytes",
      "decompressRawBytes", "decompressCompBytes", "ingestWaitMs", "ingestWaiters",
      "outstandingChunks", "importedDeviceBytes", "importedDeviceBytesPeak",
      "serveCompBytes", "fetchWireBytes", "fetchWireNanos", "fetchGateNanos",
      "decompressCodecBytes", "decompressCodecNanos", "h2dBytes", "h2dNanos", "acceptNanos",
      "serveNotReady", "serveProduceNanos", "serveWriteBytes", "serveWriteNanos",
      "fetchNotReadyRetries", "serveTierMemBytes", "serveTierDiskBytes", "serveTierRawBytes",
      "readBufPoolHits", "readBufPoolMisses", "readBufAllocNanos", "readBufPoolFull")
      .foreach(n => assert(names.contains(n), n))
  }

  test("read side: serve and fetch are separate counters, so a byte is counted once on each side") {
    val s0 = count("serveCompBytes"); val f0 = count("fetchCompBytes")
    RessGauges.addServe(100L)
    assert(count("serveCompBytes") - s0 === 100L)
    assert(count("fetchCompBytes") === f0)
    RessGauges.addFetch(100L)
    assert(count("fetchCompBytes") - f0 === 100L)
    assert(count("serveCompBytes") - s0 === 100L)
  }

  test("serve side: not-ready replies, produce and write time, tier bytes; reader retries") {
    val nr = count("serveNotReady"); val pn = count("serveProduceNanos")
    val wb = count("serveWriteBytes"); val wn = count("serveWriteNanos")
    val rr = count("fetchNotReadyRetries")
    val tm = count("serveTierMemBytes"); val td = count("serveTierDiskBytes")
    val tr = count("serveTierRawBytes")
    RessGauges.incServeNotReady()
    RessGauges.addServeProduce(23L)
    RessGauges.addServeWrite(2048L, 29L)
    RessGauges.incFetchNotReadyRetry()
    RessMetrics.recordTierMemHit(100L)
    RessMetrics.recordTierDiskHit(200L)
    RessMetrics.recordTierRawHit(300L)
    assert(count("serveNotReady") - nr === 1L)
    assert(count("serveProduceNanos") - pn === 23L)
    assert(count("serveWriteBytes") - wb === 2048L)
    assert(count("serveWriteNanos") - wn === 29L)
    assert(count("fetchNotReadyRetries") - rr === 1L)
    assert(count("serveTierMemBytes") - tm === 100L)
    assert(count("serveTierDiskBytes") - td === 200L)
    assert(count("serveTierRawBytes") - tr === 300L)
  }

  test("read side: wire bytes with gate and wire nanos, decode codec per thread, accept") {
    val wb = count("fetchWireBytes"); val wn = count("fetchWireNanos"); val gn = count("fetchGateNanos")
    val db = count("decompressCodecBytes"); val dn = count("decompressCodecNanos")
    val hb = count("h2dBytes"); val hn = count("h2dNanos"); val an = count("acceptNanos")
    RessGauges.addFetchWire(4096L, 7L, 11L)
    RessGauges.addDecompressCodec(8192L, 13L)
    RessGauges.addAccept(512L, 17L, 19L)
    assert(count("fetchWireBytes") - wb === 4096L)
    assert(count("fetchGateNanos") - gn === 7L)
    assert(count("fetchWireNanos") - wn === 11L)
    assert(count("decompressCodecBytes") - db === 8192L)
    assert(count("decompressCodecNanos") - dn === 13L)
    assert(count("h2dBytes") - hb === 512L)
    assert(count("h2dNanos") - hn === 17L)
    assert(count("acceptNanos") - an === 19L)
    // Non-positive parts are ignored independently.
    RessGauges.addFetchWire(0L, 0L, -1L)
    RessGauges.addDecompressCodec(10L, 0L)
    RessGauges.addAccept(0L, 0L, 0L)
    assert(count("fetchWireBytes") - wb === 4096L)
    assert(count("fetchWireNanos") - wn === 11L)
    assert(count("decompressCodecBytes") - db === 8192L)
    assert(count("acceptNanos") - an === 19L)
  }

  test("supplier gauges are registered when the supplier is set and read it") {
    RessGauges.setIpcBudgetGauges(() => 11L, () => 22L, () => 0)
    assert(count("ipcBudgetUsedMB") === 11L)
    assert(count("ipcBudgetTotalMB") === 22L)
    RessGauges.setIpcBudgetGauges(() => 33L, () => 44L, () => 0) // re-set replaces, does not throw
    assert(count("ipcBudgetUsedMB") === 33L)
  }

  test("metrics2 adapter emits every metric of the registry, including zeros") {
    val reg = new MetricRegistry()
    reg.meter("m").mark(9L)
    reg.counter("c").inc(4L)
    reg.register("g", new Gauge[Long] { override def getValue: Long = 0L })
    val src = new RessMetrics2Source("ressShuffleService", reg)
    val collector = new RecordingCollector()
    src.getMetrics(collector, true)
    assert(collector.records.map(_.name) === Seq("ressShuffleService"))
    val vals = collector.records.head.values.toMap
    assert(vals("m_count") === 9.0)
    assert(vals.contains("m_rate1"))
    assert(vals.contains("m_rateMean"))
    assert(vals("c") === 4.0)
    assert(vals("g") === 0.0)
  }

  /** A record written to {@link RecordingCollector}: its name and each (metric, value). */
  private class RecordedMetrics(val name: String) {
    val values: mutable.Buffer[(String, Double)] = mutable.Buffer.empty
  }

  /** A metrics2 collector that keeps what a source writes, through the public builder API
   *  only, as Spark's YarnShuffleServiceMetricsSuite does with a mocked builder. */
  private class RecordingCollector extends MetricsCollector {
    val records: mutable.Buffer[RecordedMetrics] = mutable.Buffer.empty

    override def addRecord(name: String): MetricsRecordBuilder = {
      val rec = new RecordedMetrics(name)
      records += rec
      new RecordingBuilder(this, rec)
    }

    override def addRecord(info: MetricsInfo): MetricsRecordBuilder = addRecord(info.name())
  }

  private class RecordingBuilder(collector: MetricsCollector, rec: RecordedMetrics)
      extends MetricsRecordBuilder {
    private def put(name: String, v: Double): MetricsRecordBuilder = {
      rec.values += (name -> v)
      this
    }

    private def put(info: MetricsInfo, v: Double): MetricsRecordBuilder = put(info.name(), v)

    override def tag(info: MetricsInfo, value: String): MetricsRecordBuilder = this
    override def add(tag: MetricsTag): MetricsRecordBuilder = this
    override def add(metric: AbstractMetric): MetricsRecordBuilder =
      put(metric.name(), metric.value().doubleValue())
    override def setContext(value: String): MetricsRecordBuilder = this
    override def addCounter(info: MetricsInfo, value: Int): MetricsRecordBuilder =
      put(info, value)
    override def addCounter(info: MetricsInfo, value: Long): MetricsRecordBuilder =
      put(info, value.toDouble)
    override def addGauge(info: MetricsInfo, value: Int): MetricsRecordBuilder = put(info, value)
    override def addGauge(info: MetricsInfo, value: Long): MetricsRecordBuilder =
      put(info, value.toDouble)
    override def addGauge(info: MetricsInfo, value: Float): MetricsRecordBuilder =
      put(info, value.toDouble)
    override def addGauge(info: MetricsInfo, value: Double): MetricsRecordBuilder =
      put(info, value)
    override def parent(): MetricsCollector = collector
  }

}
