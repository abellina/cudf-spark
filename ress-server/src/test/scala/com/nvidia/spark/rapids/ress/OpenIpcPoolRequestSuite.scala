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

import com.nvidia.spark.rapids.ress.rpc.{OpenIpcPoolAck, OpenIpcPoolRequest}
import org.scalatest.funsuite.AnyFunSuite

class OpenIpcPoolRequestSuite extends AnyFunSuite {

  test("OpenIpcPoolRequest round-trips every field, including the container id") {
    val req = new OpenIpcPoolRequest("app-1", "exec-7", 2, "container_1_0001_01_000003")
    val got = OpenIpcPoolRequest.decode(req.encode())
    assert(got.appId === "app-1")
    assert(got.execId === "exec-7")
    assert(got.cudaDeviceId === 2)
    assert(got.containerId === "container_1_0001_01_000003")
  }

  test("a null container id encodes and decodes as empty") {
    val got = OpenIpcPoolRequest.decode(new OpenIpcPoolRequest("a", "e", 0, null).encode())
    assert(got.containerId === "")
  }

  test("OpenIpcPoolAck round-trips the nonce and the socket path") {
    val nonce = Array.tabulate[Byte](16)(i => (i * 17).toByte)
    val got = OpenIpcPoolAck.decode(new OpenIpcPoolAck(nonce, "/tmp/ress-ipc-7337.sock").encode())
    assert(got.nonce.sameElements(nonce))
    assert(got.socketPath === "/tmp/ress-ipc-7337.sock")
  }
}
