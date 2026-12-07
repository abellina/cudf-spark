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

package com.nvidia.spark.rapids.ress.codec

import java.io.{ByteArrayInputStream, ByteArrayOutputStream}
import java.nio.ByteBuffer
import java.util.Random

import com.nvidia.spark.rapids.ress.RessConf
import org.apache.spark.SparkConf
import org.apache.spark.io.{CompressionCodec, LZ4CompressionCodec, ZStdCompressionCodec}
import org.apache.spark.network.util.JavaUtils
import org.scalatest.funsuite.AnyFunSuite

/**
 * RESS blocks are decompressed on the executor by Spark's own codec
 * (spark.io.compression.codec, through SerializerManager.wrapStream). These tests check the
 * RESS codecs against Spark's org.apache.spark.io codecs directly.
 */
class RessCodecSparkCompatSuite extends AnyFunSuite {

  private val sparkConf = new SparkConf(false)

  private def emptyRessConf(): RessConf = new RessConf(new java.util.HashMap[String, String]())

  private def ressConf(kv: (String, String)*): RessConf = {
    val m = new java.util.HashMap[String, String]()
    kv.foreach { case (k, v) => m.put(k, v) }
    new RessConf(m)
  }

  private def sparkPrivateInt(codec: AnyRef, field: String): Int = {
    val f = codec.getClass.getDeclaredField(field)
    f.setAccessible(true)
    f.getInt(codec)
  }

  /** Default of Spark's IO_COMPRESSION_LZ4_BLOCKSIZE config entry (private[spark]). */
  private def sparkLz4DefaultBlockSize(): Int = {
    val pkg = Class.forName("org.apache.spark.internal.config.package$")
    val module = pkg.getField("MODULE$").get(null)
    val entry = pkg.getMethod("IO_COMPRESSION_LZ4_BLOCKSIZE").invoke(module)
    val default = entry.getClass.getMethod("defaultValueString").invoke(entry).asInstanceOf[String]
    JavaUtils.byteStringAsBytes(default).toInt
  }

  /** Inputs: tiny, around the 32k block boundary, multi-block, and incompressible. */
  private def payloads(blockSize: Int): Seq[(String, Array[Byte])] = {
    val rnd = new Random(42)
    val incompressible = new Array[Byte](100 * 1024)
    rnd.nextBytes(incompressible)
    Seq(
      "1 byte" -> compressible(1),
      "1000 bytes" -> compressible(1000),
      "blockSize-1" -> compressible(blockSize - 1),
      "blockSize" -> compressible(blockSize),
      "blockSize+1" -> compressible(blockSize + 1),
      "3*blockSize+5" -> compressible(3 * blockSize + 5),
      "4MiB+17" -> compressible(4 * 1024 * 1024 + 17),
      "incompressible 100KiB" -> incompressible)
  }

  private def compressible(n: Int): Array[Byte] = {
    val out = new Array[Byte](n)
    var i = 0
    while (i < n) {
      out(i) = if ((i & 7) == 0) ((i * 31 + (i >>> 7)) & 0xff).toByte else (i & 0x3f).toByte
      i += 1
    }
    out
  }

  private def ressCompress(codec: RessCodec, raw: Array[Byte]): Array[Byte] = {
    val src = ByteBuffer.allocateDirect(math.max(1, raw.length))
    src.put(raw)
    val cap = codec.maxCompressedLength(raw.length)
    val dst = ByteBuffer.allocateDirect(math.max(1, cap))
    val written = codec.compress(src, 0, raw.length, dst, 0, cap)
    assert(written <= cap)
    val out = new Array[Byte](written)
    dst.position(0)
    dst.get(out)
    out
  }

  private def sparkCompress(codec: CompressionCodec, raw: Array[Byte]): Array[Byte] = {
    val bos = new ByteArrayOutputStream()
    val os = codec.compressedOutputStream(bos)
    os.write(raw)
    os.close()
    bos.toByteArray
  }

  private def sparkDecompress(codec: CompressionCodec, bytes: Array[Byte]): Array[Byte] = {
    val in = codec.compressedInputStream(new ByteArrayInputStream(bytes))
    try {
      val bos = new ByteArrayOutputStream()
      val buf = new Array[Byte](64 * 1024)
      var n = in.read(buf)
      while (n >= 0) {
        bos.write(buf, 0, n)
        n = in.read(buf)
      }
      bos.toByteArray
    } finally {
      in.close()
    }
  }

  test("lz4: seed and block size equal Spark's LZ4CompressionCodec") {
    val spark = new LZ4CompressionCodec(sparkConf)
    val ress = RessCodec.fromConf(emptyRessConf()).asInstanceOf[RessLz4Codec]
    assert(ress.seed() === sparkPrivateInt(spark, "defaultSeed"))
    assert(ress.blockSize() === sparkLz4DefaultBlockSize())
  }

  test("lz4: output is byte-identical to Spark's compressedOutputStream") {
    val spark = new LZ4CompressionCodec(sparkConf)
    val ress = RessCodec.fromConf(emptyRessConf())
    payloads(sparkLz4DefaultBlockSize()).foreach { case (name, raw) =>
      assert(ressCompress(ress, raw).sameElements(sparkCompress(spark, raw)), name)
    }
  }

  test("lz4: Spark's compressedInputStream decodes RESS output") {
    val spark = new LZ4CompressionCodec(sparkConf)
    val ress = RessCodec.fromConf(emptyRessConf())
    payloads(sparkLz4DefaultBlockSize()).foreach { case (name, raw) =>
      assert(sparkDecompress(spark, ressCompress(ress, raw)).sameElements(raw), name)
    }
  }

  test("lz4: RessLz4Codec.decompress decodes RESS and Spark LZ4Block streams") {
    // The handoff read path (DirectWireDecoder) decodes each block with this method, not with
    // Spark's stream; the input is the framed LZ4Block stream, not one raw lz4 block.
    val spark = new LZ4CompressionCodec(sparkConf)
    val ress = RessCodec.fromConf(emptyRessConf())
    payloads(sparkLz4DefaultBlockSize()).foreach { case (name, raw) =>
      Seq("ress" -> ressCompress(ress, raw), "spark" -> sparkCompress(spark, raw)).foreach {
        case (who, comp) =>
          val off = 7
          val src = ByteBuffer.allocateDirect(off + comp.length)
          src.position(off)
          src.put(comp)
          val dst = ByteBuffer.allocateDirect(off + math.max(1, raw.length))
          RessLz4Codec.decodeStream(src, off, comp.length, dst, off, raw.length)
          val out = new Array[Byte](raw.length)
          dst.position(off)
          dst.get(out)
          assert(out.sameElements(raw), s"$name ($who)")
      }
    }
  }

  test("lz4: RessLz4Codec.decompress decodes a stream split across ByteBuf fragments") {
    // Fragmented network buffers: frames straddle component boundaries, and components may be
    // heap or direct. Decoding must not go through heap byte[] JNI (GCLocker, sparkh f71c).
    val ress = RessCodec.fromConf(emptyRessConf())
    payloads(sparkLz4DefaultBlockSize()).foreach { case (name, raw) =>
      val comp = ressCompress(ress, raw)
      Seq(1, 2, 7, 64).foreach { parts =>
        Seq(true, false).foreach { directParts =>
          val cb = io.netty.buffer.Unpooled.compositeBuffer(parts + 1)
          val step = math.max(1, comp.length / parts)
          var off = 0
          while (off < comp.length) {
            val n = math.min(step, comp.length - off)
            val c = if (directParts) io.netty.buffer.Unpooled.directBuffer(n)
              else io.netty.buffer.Unpooled.buffer(n)
            c.writeBytes(comp, off, n)
            cb.addComponent(true, c)
            off += n
          }
          try {
            val dst = ByteBuffer.allocateDirect(math.max(1, raw.length))
            RessLz4Codec.decodeStream(cb, 0, comp.length, dst, raw.length)
            val out = new Array[Byte](raw.length)
            dst.clear()
            dst.get(out)
            assert(out.sameElements(raw), s"$name parts=$parts direct=$directParts")
          } finally cb.release()
        }
      }
    }
  }

  test("lz4: RessLz4Codec.decompress rejects a stream whose length does not match") {
    val ress = RessCodec.fromConf(emptyRessConf())
    val raw = compressible(70000)
    val comp = ressCompress(ress, raw)
    val src = ByteBuffer.allocateDirect(comp.length)
    src.put(comp)
    intercept[java.io.IOException] {
      RessLz4Codec.decodeStream(src, 0, comp.length, ByteBuffer.allocateDirect(raw.length + 1), 0,
        raw.length + 1)
    }
  }

  test("lz4: a non-default block size matches Spark's codec at that block size") {
    val spark = new LZ4CompressionCodec(
      new SparkConf(false).set("spark.io.compression.lz4.blockSize", "64k"))
    val ress = RessCodec.fromConf(ressConf("spark.rapids.ress.compress.lz4BlockSize" -> "64k"))
    payloads(64 * 1024).foreach { case (name, raw) =>
      assert(ressCompress(ress, raw).sameElements(sparkCompress(spark, raw)), name)
    }
  }

  test("zstd: Spark's compressedInputStream decodes RESS output") {
    val spark = new ZStdCompressionCodec(sparkConf)
    val ress = RessCodec.fromConf(ressConf("spark.rapids.ress.compress.algo" -> "zstd"))
    assert(ress.isInstanceOf[RessZstdCodec])
    payloads(32 * 1024).foreach { case (name, raw) =>
      assert(sparkDecompress(spark, ressCompress(ress, raw)).sameElements(raw), name)
    }
  }

  test("zstd: negative (fast) levels are accepted and Spark's stream decodes them") {
    val spark = new ZStdCompressionCodec(sparkConf)
    Seq("-1", "-3").foreach { lvl =>
      val ress = RessCodec.fromConf(ressConf("spark.rapids.ress.compress.algo" -> "zstd",
        "spark.rapids.ress.compress.zstdLevel" -> lvl))
      assert(ress.asInstanceOf[RessZstdCodec].level() == lvl.toInt)
      payloads(32 * 1024).foreach { case (name, raw) =>
        assert(sparkDecompress(spark, ressCompress(ress, raw)).sameElements(raw), s"$lvl $name")
      }
    }
  }

  test("zstd: level 0 and out-of-range levels are rejected") {
    Seq("0", "23", "-200", "x").foreach { lvl =>
      intercept[IllegalArgumentException] { new RessZstdCodec(lvl) }
    }
  }

  test("concatenated blocks (one per batch) decode as one stream with Spark's codec") {
    Seq("lz4" -> new LZ4CompressionCodec(sparkConf),
        "zstd" -> new ZStdCompressionCodec(sparkConf)).foreach { case (algo, spark) =>
      val ress = RessCodec.fromConf(ressConf("spark.rapids.ress.compress.algo" -> algo))
      val parts = Seq(compressible(10), compressible(70000), compressible(1), compressible(33000))
      val joined = parts.map(p => ressCompress(ress, p)).reduce(_ ++ _)
      assert(sparkDecompress(spark, joined).sameElements(parts.reduce(_ ++ _)), algo)
    }
  }

  test("none: compress.algo=none copies bytes unchanged") {
    val ress = RessCodec.fromConf(ressConf("spark.rapids.ress.compress.algo" -> "none"))
    assert(ress.isInstanceOf[RessNoneCodec])
    val raw = compressible(5000)
    assert(ressCompress(ress, raw).sameElements(raw))
  }

  test("an unsupported codec is rejected") {
    intercept[IllegalArgumentException] {
      RessCodec.fromConf(ressConf("spark.rapids.ress.compress.algo" -> "snappy"))
    }
  }
}
