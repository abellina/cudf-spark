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

package com.nvidia.spark.rapids.ress.memory;

import java.lang.reflect.Field;
import java.lang.reflect.Method;
import java.nio.ByteBuffer;
import java.nio.MappedByteBuffer;
import java.util.logging.Level;
import java.util.logging.Logger;

/**
 * Unmaps a {@link MappedByteBuffer} immediately instead of waiting for GC to collect it.
 * Each live mapping counts against vm.max_map_count; once that limit is reached,
 * FileChannel.map fails with "Map failed".
 *
 * Uses sun.misc.Unsafe.invokeCleaner (Java 9+). ress-server compiles with --release 8,
 * where that method does not exist, so it is looked up reflectively once. If the lookup
 * fails, {@link #unmap} does nothing and the mapping is released by GC as before.
 */
public final class MmapUnmapper {
  private static final Logger LOG = Logger.getLogger(MmapUnmapper.class.getName());
  private static final Object UNSAFE;
  private static final Method INVOKE_CLEANER;

  static {
    Object unsafe = null;
    Method invokeCleaner = null;
    try {
      Class<?> c = Class.forName("sun.misc.Unsafe");
      Field f = c.getDeclaredField("theUnsafe");
      f.setAccessible(true);
      unsafe = f.get(null);
      invokeCleaner = c.getMethod("invokeCleaner", ByteBuffer.class);
    } catch (Throwable t) {
      LOG.log(Level.WARNING,
          "[RESS] sun.misc.Unsafe.invokeCleaner unavailable; mmaps are released by GC only", t);
      unsafe = null;
      invokeCleaner = null;
    }
    UNSAFE = unsafe;
    INVOKE_CLEANER = invokeCleaner;
  }

  private MmapUnmapper() { }

  /** True when {@link #unmap} releases the mapping immediately. */
  public static boolean isSupported() {
    return INVOKE_CLEANER != null;
  }

  /**
   * Unmaps {@code buf}. It must be the buffer FileChannel.map returned (not a slice or
   * duplicate), and nothing may read it, or any view of it, afterwards.
   */
  public static void unmap(MappedByteBuffer buf) {
    if (buf == null || INVOKE_CLEANER == null) {
      return;
    }
    try {
      INVOKE_CLEANER.invoke(UNSAFE, buf);
    } catch (Throwable t) {
      LOG.log(Level.WARNING, "[RESS] failed to unmap mmap of " + buf.capacity() + " bytes", t);
    }
  }
}
