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

import java.util.concurrent.{CountDownLatch, TimeUnit}
import java.util.concurrent.atomic.AtomicInteger

import org.scalatest.funsuite.AnyFunSuite

/** ImportedIpcPool: no imports after close, destroy after the last free, and a failed
 *  destroy retried until it succeeds or the timeout passes. */
class ImportedIpcPoolSuite extends AnyFunSuite {

  /** Records calls; destroyPool fails the first `failDestroys` times. */
  private class FakeOps(failDestroys: Int = 0, failFree: Boolean = false)
      extends ImportedIpcPool.DriverOps {
    val imports = new AtomicInteger(0)
    val frees = new AtomicInteger(0)
    val destroyAttempts = new AtomicInteger(0)
    val destroyed = new CountDownLatch(1)
    override def importPointer(pool: Long, exportData: Array[Byte]): Long = {
      imports.incrementAndGet()
      0x1000L
    }
    override def freePointer(devPtr: Long): Unit = {
      frees.incrementAndGet()
      if (failFree) throw new RuntimeException("free failed")
    }
    override def destroyPool(pool: Long, cudaDeviceId: Int): Unit = {
      if (destroyAttempts.incrementAndGet() <= failDestroys) {
        throw new RuntimeException("cudaErrorInvalidValue invalid argument")
      }
      destroyed.countDown()
    }
  }

  private def withRetryExecutor(f: java.util.concurrent.ScheduledExecutorService => Unit): Unit = {
    val exec = RessPools.newScheduled("importedIpcPoolSuite", "imported-ipc-pool-suite")
    try f(exec) finally exec.shutdownNow()
  }

  test("close with no live import destroys the pool once") {
    withRetryExecutor { exec =>
      val ops = new FakeOps()
      val pool = new ImportedIpcPool("app/1", 0x10L, 0, ops, exec)
      pool.close()
      pool.close()
      assert(pool.isDestroyed)
      assert(ops.destroyAttempts.get() == 1)
    }
  }

  test("close with a live import defers the destroy to the last free") {
    withRetryExecutor { exec =>
      val ops = new FakeOps()
      val pool = new ImportedIpcPool("app/1", 0x10L, 0, ops, exec)
      val p1 = pool.importPointer(Array[Byte](1))
      val p2 = pool.importPointer(Array[Byte](2))
      pool.close()
      assert(ops.destroyAttempts.get() == 0)
      pool.freePointer(p1)
      assert(ops.destroyAttempts.get() == 0)
      pool.freePointer(p2)
      assert(pool.isDestroyed)
      assert(ops.destroyAttempts.get() == 1)
    }
  }

  test("import after close is refused and does not touch the driver") {
    withRetryExecutor { exec =>
      val ops = new FakeOps()
      val pool = new ImportedIpcPool("app/1", 0x10L, 0, ops, exec)
      pool.close()
      intercept[IllegalStateException] { pool.importPointer(Array[Byte](1)) }
      assert(ops.imports.get() == 0)
      assert(pool.liveImports() == 0)
    }
  }

  test("a failed destroy is retried until it succeeds") {
    withRetryExecutor { exec =>
      val ops = new FakeOps(failDestroys = 3)
      val pool = new ImportedIpcPool("app/1", 0x10L, 0, ops, exec, 5000L, 10L)
      pool.close()
      assert(ops.destroyed.await(5, TimeUnit.SECONDS))
      assert(pool.isDestroyed)
      assert(ops.destroyAttempts.get() == 4)
    }
  }

  test("a destroy that keeps failing stops retrying at the timeout") {
    withRetryExecutor { exec =>
      val ops = new FakeOps(failDestroys = Int.MaxValue)
      val pool = new ImportedIpcPool("app/1", 0x10L, 0, ops, exec, 300L, 20L)
      pool.close()
      Thread.sleep(1000L)
      val attempts = ops.destroyAttempts.get()
      assert(!pool.isDestroyed)
      assert(attempts >= 2 && attempts <= 16, s"attempts=$attempts")
      Thread.sleep(300L)
      assert(ops.destroyAttempts.get() == attempts, "retries continued past the timeout")
    }
  }

  test("a free that throws still releases the import, so the destroy runs") {
    withRetryExecutor { exec =>
      val ops = new FakeOps(failFree = true)
      val pool = new ImportedIpcPool("app/1", 0x10L, 0, ops, exec)
      val p = pool.importPointer(Array[Byte](1))
      pool.close()
      intercept[RuntimeException] { pool.freePointer(p) }
      assert(pool.liveImports() == 0)
      assert(pool.isDestroyed)
    }
  }
}
