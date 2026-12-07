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

package com.nvidia.spark.rapids.ress.handoff

import java.nio.ByteBuffer

import com.github.luben.zstd.Zstd
import com.nvidia.spark.rapids.ress.codec.{RessCompressor, RessLz4Codec}
import com.nvidia.spark.rapids.ress.RessShuffleService
import io.netty.buffer.{ByteBuf, Unpooled}
import org.scalatest.BeforeAndAfterAll
import org.scalatest.funsuite.AnyFunSuite

/** One-shot decode of a block held in a (possibly fragmented) ByteBuf region. */
class DirectWireDecoderBlockSuite extends AnyFunSuite with BeforeAndAfterAll {

  // DirectWireDecoder's statics read the service conf.
  override def beforeAll(): Unit =
    RessShuffleService.initConfForTests(new java.util.HashMap[String, String]())

  private def payload(n: Int): Array[Byte] = Array.tabulate(n)(i => ((i * 31) % 251).toByte)

  private def direct(bytes: Array[Byte]): ByteBuf = {
    val b = Unpooled.directBuffer(bytes.length); b.writeBytes(bytes); b
  }

  private def decode(comp: ByteBuf, off: Int, compLen: Int, rawLen: Int,
      algo: Byte = RessCompressor.ALGO_ZSTD): Array[Byte] = {
    val dst = ByteBuffer.allocateDirect(rawLen)
    DirectWireDecoder.decodeBlockFromByteBuf(dst, comp, off, compLen, rawLen, algo)
    dst.clear(); val out = new Array[Byte](rawLen); dst.get(out); out
  }

  test("zstd block inside one fragment") {
    val raw = payload(5000); val z = Zstd.compress(raw)
    val prefix = Array.fill[Byte](7)(1)
    val comp = direct(prefix ++ z)
    try assert(decode(comp, 7, z.length, raw.length).sameElements(raw)) finally comp.release()
  }

  test("zstd block split across two fragments") {
    val raw = payload(5000); val z = Zstd.compress(raw)
    val cut = z.length / 2
    val comp = Unpooled.compositeBuffer()
    comp.addComponent(true, direct(z.take(cut)))
    comp.addComponent(true, direct(z.drop(cut)))
    try assert(decode(comp, 0, z.length, raw.length).sameElements(raw)) finally comp.release()
  }

  test("zstd block larger than the scratch cap split across fragments") {
    val noisy = Array.tabulate(3 << 20)(i => (scala.util.hashing.MurmurHash3.stringHash(i.toString) & 0xff).toByte)
    val z2 = Zstd.compress(noisy, 1)   // incompressible -> compLen above the cap
    val cut = z2.length / 3
    val comp = Unpooled.compositeBuffer()
    comp.addComponent(true, direct(z2.take(cut)))
    comp.addComponent(true, direct(z2.drop(cut)))
    try assert(decode(comp, 0, z2.length, noisy.length).sameElements(noisy)) finally comp.release()
  }

  test("zstd block above 1 MiB split across fragments decodes one-shot with a raised scratch cap") {
    val noisy = Array.tabulate(3 << 20)(i =>
      (scala.util.hashing.MurmurHash3.stringHash(i.toString) & 0xff).toByte)
    val z = Zstd.compress(noisy, 1)
    assert(z.length > (1 << 20))
    val comp = Unpooled.compositeBuffer()
    var o = 0
    while (o < z.length) {   // 64 KiB fragments, as the proxy client's socket reads deliver them
      val n = math.min(64 << 10, z.length - o)
      comp.addComponent(true, direct(z.slice(o, o + n))); o += n
    }
    try {
      val dst = ByteBuffer.allocateDirect(noisy.length)
      DirectWireDecoder.decodeBlockFromByteBuf(dst, comp, 0, z.length, noisy.length,
        RessCompressor.ALGO_ZSTD, 32 << 20)
      dst.clear(); val out = new Array[Byte](noisy.length); dst.get(out)
      assert(out.sameElements(noisy))
    } finally comp.release()
  }

  test("oneShotScratchMaxBytes defaults to 1 MiB and is configurable") {
    val c = new com.nvidia.spark.rapids.ress.RessConf(new java.util.HashMap[String, String]())
    assert(c.handoffOneShotScratchMaxBytes() == (1 << 20))
    val m = new java.util.HashMap[String, String]()
    m.put("spark.rapids.ress.handoff.oneShotScratchMaxBytes", "32m")
    assert(new com.nvidia.spark.rapids.ress.RessConf(m).handoffOneShotScratchMaxBytes() == (32 << 20))
  }

  // RESS lz4 blocks are LZ4Block streams (RessLz4Codec.compress), as Spark's LZ4CompressionCodec
  // writes them.
  private def lz4(raw: Array[Byte]): Array[Byte] = {
    val codec = new RessLz4Codec(32 * 1024)
    val src = ByteBuffer.allocateDirect(raw.length); src.put(raw)
    val cap = codec.maxCompressedLength(raw.length)
    val dst = ByteBuffer.allocateDirect(cap)
    val n = codec.compress(src, 0, raw.length, dst, 0, cap)
    val out = new Array[Byte](n); dst.position(0); dst.get(out); out
  }

  test("lz4 block inside one fragment") {
    val raw = payload(100000); val z = lz4(raw)
    val comp = direct(Array.fill[Byte](7)(1) ++ z)
    try {
      assert(decode(comp, 7, z.length, raw.length, RessCompressor.ALGO_LZ4).sameElements(raw))
    } finally comp.release()
  }

  test("lz4 block split across two fragments") {
    val raw = payload(100000); val z = lz4(raw)
    val cut = z.length / 2
    val comp = Unpooled.compositeBuffer()
    comp.addComponent(true, direct(z.take(cut)))
    comp.addComponent(true, direct(z.drop(cut)))
    try {
      assert(decode(comp, 0, z.length, raw.length, RessCompressor.ALGO_LZ4).sameElements(raw))
    } finally comp.release()
  }

  test("lz4 block larger than the scratch cap split across fragments") {
    val noisy = Array.tabulate(3 << 20)(i =>
      (scala.util.hashing.MurmurHash3.stringHash(i.toString) & 0xff).toByte)
    val z = lz4(noisy)
    val cut = z.length / 3
    val comp = Unpooled.compositeBuffer()
    comp.addComponent(true, direct(z.take(cut)))
    comp.addComponent(true, direct(z.drop(cut)))
    try {
      assert(decode(comp, 0, z.length, noisy.length, RessCompressor.ALGO_LZ4).sameElements(noisy))
    } finally comp.release()
  }
}
