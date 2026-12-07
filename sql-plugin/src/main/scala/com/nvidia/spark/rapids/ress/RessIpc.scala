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

import com.nvidia.spark.rapids.jni.IpcMemUtils

/**
 * Sends the executor's exported pool file descriptor to the RESS server over a Unix domain
 * socket (`IpcMemUtils.sendFdAndClose`). The pool and pointer export calls are in cuDF
 * (`ai.rapids.cudf.Cuda.memPoolExportToPosixFd`, `memPoolExportPointer`).
 */
object RessIpc {

  /** Send `fd` to the socket RESS bound at `path`, then close `fd`. */
  def sendFdToPath(path: String, fd: Int): Unit = IpcMemUtils.sendFdAndClose(path, fd)
}
