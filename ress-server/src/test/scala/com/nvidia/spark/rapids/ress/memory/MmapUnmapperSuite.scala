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

package com.nvidia.spark.rapids.ress.memory

import java.io.{File, RandomAccessFile}
import java.nio.channels.FileChannel
import java.nio.file.{Files, Paths}

import scala.collection.JavaConverters._

import org.scalatest.funsuite.AnyFunSuite

class MmapUnmapperSuite extends AnyFunSuite {

  private def mappingsOf(f: File): Int = {
    val maps = Paths.get("/proc/self/maps")
    if (!Files.exists(maps)) {
      -1
    } else {
      val path = f.getCanonicalPath
      Files.readAllLines(maps).asScala.count(_.endsWith(path))
    }
  }

  test("unmap releases the mapping immediately") {
    assume(new File("/proc/self/maps").exists(), "needs /proc/self/maps")
    assert(MmapUnmapper.isSupported)
    val f = File.createTempFile("ress-mmap-unmap", ".bin")
    f.deleteOnExit()
    val raf = new RandomAccessFile(f, "rw")
    try {
      raf.setLength(1 << 20)
      val ch = raf.getChannel
      val mapped = ch.map(FileChannel.MapMode.READ_ONLY, 4096, 64 * 1024)
      ch.close()
      assert(mapped.get(0) == 0)
      assert(mappingsOf(f) == 1)
      MmapUnmapper.unmap(mapped)
      assert(mappingsOf(f) == 0)
    } finally {
      raf.close()
    }
  }

  test("unmap of null is a no-op") {
    MmapUnmapper.unmap(null)
  }
}
