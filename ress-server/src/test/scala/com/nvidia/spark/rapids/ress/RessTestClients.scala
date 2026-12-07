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

import java.net.ServerSocket
import java.util.{HashMap => JHashMap}

/** RessClients for tests that need no running service. */
object RessTestClients {
  /** A client pointed at a free local port nothing listens on, with no connect retries. */
  def unreachable(): RessClient = {
    val port = { val ss = new ServerSocket(0); try ss.getLocalPort finally ss.close() }
    val conf = new JHashMap[String, String]()
    conf.put("spark.shuffle.io.clientThreads", "1")
    conf.put("spark.shuffle.io.maxRetries", "0")
    new RessClient("127.0.0.1", port, "app", "1", conf)
  }
}
