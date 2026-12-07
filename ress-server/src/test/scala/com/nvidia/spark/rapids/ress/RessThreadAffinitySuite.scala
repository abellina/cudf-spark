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

package com.nvidia.spark.rapids.ress

import java.io.File
import java.nio.file.Files

import scala.collection.JavaConverters._

import org.scalatest.funsuite.AnyFunSuite

class RessThreadAffinitySuite extends AnyFunSuite {
  private def fakeProc(threads: Map[Long, String]): File = {
    val root = Files.createTempDirectory("proc").toFile
    threads.foreach { case (tid, comm) =>
      val d = new File(root, s"task/$tid"); d.mkdirs()
      Files.write(new File(d, "comm").toPath, (comm + "\n").getBytes("UTF-8"))
    }
    new File(root, "task/notatid").mkdirs()
    root
  }

  test("matches codec threads by their 15-byte comm prefix only") {
    val p = fakeProc(Map(10L -> "ress-codec-deco", 11L -> "ress-codec-comp",
      12L -> "Executor task l", 13L -> "ress-codec-deco"))
    assert(RessThreadAffinity.matchingTids(p, RessThreadAffinity.DECOMPRESS_COMM).asScala.toSet ==
      Set(10L, 13L))
    assert(RessThreadAffinity.matchingTids(p, RessThreadAffinity.COMPRESS_COMM).asScala.toSet ==
      Set(11L))
  }

  test("pins each thread once with the given cpu list") {
    val p = fakeProc(Map(10L -> "ress-codec-deco", 13L -> "ress-codec-deco"))
    val done = java.util.concurrent.ConcurrentHashMap.newKeySet[java.lang.Long]()
    val pinned = new java.util.concurrent.ConcurrentLinkedQueue[(Long, String)]()
    val pin = new java.util.function.BiConsumer[java.lang.Long, String] {
      override def accept(t: java.lang.Long, c: String): Unit = pinned.add((t.longValue(), c))
    }
    assert(RessThreadAffinity.pinOnce(p, RessThreadAffinity.DECOMPRESS_COMM, "32-63,96-127",
      done.asInstanceOf[java.util.Set[java.lang.Long]], pin) == 2)
    assert(RessThreadAffinity.pinOnce(p, RessThreadAffinity.DECOMPRESS_COMM, "32-63,96-127",
      done.asInstanceOf[java.util.Set[java.lang.Long]], pin) == 0, "already pinned")
    assert(pinned.asScala.toSet == Set((10L, "32-63,96-127"), (13L, "32-63,96-127")))
  }

  test("codecCompressNice defaults to 0 and is configurable") {
    assert(new RessConf(new java.util.HashMap[String, String]()).codecCompressNice() == 0)
    val m = new java.util.HashMap[String, String]()
    m.put("spark.rapids.ress.codecCompressNice", "10")
    assert(new RessConf(m).codecCompressNice() == 10)
  }

  test("renice command lowers one thread's priority") {
    assert(RessThreadAffinity.reniceCommand(1234L, 10).asScala.toList ==
      List("renice", "-n", "10", "-p", "1234"))
  }

  test("a live compress-named thread is reniced through the comm scan") {
    val started = new java.util.concurrent.CountDownLatch(1)
    val stop = new java.util.concurrent.CountDownLatch(1)
    val t = new Thread(new Runnable {
      override def run(): Unit = { started.countDown(); stop.await() }
    }, "ress-codec-comp-test")
    t.setDaemon(true); t.start(); started.await()
    try {
      val self = new File("/proc/self")
      val done = java.util.concurrent.ConcurrentHashMap.newKeySet[java.lang.Long]()
      val n = RessThreadAffinity.pinOnce(self, RessThreadAffinity.COMPRESS_COMM, "7",
        done.asInstanceOf[java.util.Set[java.lang.Long]],
        new java.util.function.BiConsumer[java.lang.Long, String] {
          override def accept(tid: java.lang.Long, nice: String): Unit =
            RessThreadAffinity.renice(tid, nice)
        })
      assert(n >= 1)
      val tids = RessThreadAffinity.matchingTids(self, RessThreadAffinity.COMPRESS_COMM).asScala
      val nices = tids.map { tid =>
        val st = new String(Files.readAllBytes(new File(s"/proc/self/task/$tid/stat").toPath), "UTF-8")
        st.substring(st.lastIndexOf(')') + 2).split(" ")(16).toInt   // field 19: nice
      }
      assert(nices.forall(_ == 7), s"nice values $nices")
    } finally stop.countDown()
  }
}
