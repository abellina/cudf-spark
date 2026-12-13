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

import java.io.File
import java.nio.file.Files

import scala.collection.mutable.ArrayBuffer

import org.scalatest.funsuite.AnyFunSuite

class RessFileManagerSuite extends AnyFunSuite {

  private def withDir(f: File => Unit): Unit = {
    val root = Files.createTempDirectory("ress-fm").toFile
    try f(root) finally {
      def rm(x: File): Unit = { Option(x.listFiles()).foreach(_.foreach(rm)); x.delete() }
      rm(root)
    }
  }

  private def resolver(dir: File, asked: ArrayBuffer[String]): RessFileManager.FileResolver =
    new RessFileManager.FileResolver {
      override def getFile(filename: String): File = {
        asked.synchronized(asked += filename)
        new File(dir, filename)
      }
    }

  test("cdata path comes from the executor's resolver and RESS creates no directory") {
    withDir { root =>
      val asked = ArrayBuffer[String]()
      val fm = new RessFileManager()
      fm.registerExecutorFileResolver("app", "1", resolver(root, asked))
      val f = fm.partFileCompressedBatch("app", "1", 3, 7L, 11L, 2)
      assert(f == new File(root, "shuffle_3_7_a11_b2.cdata"))
      assert(asked == ArrayBuffer("shuffle_3_7_a11_b2.cdata"))
      assert(Option(root.listFiles()).forall(_.isEmpty))
    }
  }

  test("unlinkBypassFiles deletes the file the resolver returned") {
    withDir { root =>
      val fm = new RessFileManager()
      fm.registerExecutorFileResolver("app", "1", resolver(root, ArrayBuffer[String]()))
      val f = fm.partFileCompressedBatch("app", "1", 3, 7L, 11L, 2)
      assert(f.createNewFile())
      val other = fm.partFileCompressedBatch("app", "1", 3, 7L, 12L, 2)
      assert(other.createNewFile())
      fm.unlinkCdataFiles("app", "1", 3, 7L, 11L, Array(2))
      assert(!f.exists())
      // Another attempt of the same map keeps its file.
      assert(other.exists())
    }
  }

  test("an unregistered executor fails") {
    val fm = new RessFileManager()
    intercept[IllegalStateException](fm.partFileCompressedBatch("app", "9", 0, 0L, 0L, 0))
  }
}
