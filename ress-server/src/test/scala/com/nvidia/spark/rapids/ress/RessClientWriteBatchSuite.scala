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

import org.scalatest.funsuite.AnyFunSuite

/**
 * `RessClient.writeBatch` carries data only; sealing a map without data is `sealMap`.
 * A data batch with no bytes or no device pointer is rejected before anything is sent.
 */
class RessClientWriteBatchSuite extends AnyFunSuite {

  private def withClient(f: RessClient => Unit): Unit = {
    val client = RessTestClients.unreachable()
    try f(client) finally client.close()
  }

  private val offsets = Array(0L, 0L)

  test("writeBatch rejects totalBytes == 0") {
    withClient { c =>
      intercept[IllegalArgumentException] {
        c.writeBatch(0, 0L, 0L, 0, true, 0L, 0L, offsets, null)
      }
    }
  }

  test("writeBatch rejects a negative totalBytes") {
    withClient { c =>
      intercept[IllegalArgumentException] {
        c.writeBatch(0, 0L, 0L, 0, false, -1L, 0x1000L, offsets, null)
      }
    }
  }

  test("writeBatch rejects devicePtr == 0 with bytes") {
    withClient { c =>
      intercept[IllegalArgumentException] {
        c.writeBatch(0, 0L, 0L, 0, false, 64L, 0L, offsets, null)
      }
    }
  }
}
