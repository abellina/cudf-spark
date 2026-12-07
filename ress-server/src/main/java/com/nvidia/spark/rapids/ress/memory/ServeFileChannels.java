/*
 * Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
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

import java.io.File;
import java.io.IOException;
import java.nio.channels.FileChannel;
import java.nio.file.StandardOpenOption;
import java.util.HashMap;
import java.util.Map;
import java.util.concurrent.Semaphore;
import java.util.logging.Logger;

/**
 * Bounds concurrently-open {@code .cdata} {@link FileChannel}s on the serve path and shares one
 * fd per file across every {@code DiskChunk} referencing it (all reduce partitions of a batch
 * read the same file). Fds are opened lazily on first read; sharing is safe because positional
 * reads and {@code transferTo} do not move the channel position. A fair {@link Semaphore} sized
 * by {@code spark.rapids.ress.serve.maxOpenFiles} blocks openers at the cap; an open that still
 * hits EMFILE (non-serve fds) returns its permit and retries a bounded number of times.
 * Thread-safe.
 */
public final class ServeFileChannels {
  private static final Logger LOG = Logger.getLogger(ServeFileChannels.class.getName());

  /** A shared open channel plus the number of live {@code DiskChunk} references to it. */
  private static final class RefCountedChannel {
    final FileChannel ch;
    int refCount;
    RefCountedChannel(FileChannel ch) { this.ch = ch; }
  }

  private static final int EMFILE_RETRIES = 8;
  private static final long EMFILE_BACKOFF_MS = 25L;

  private final Object lock = new Object();
  private final Map<String, RefCountedChannel> open = new HashMap<>();
  /** Fair permit pool: FIFO backpressure. */
  private final Semaphore budget;
  private final int maxOpen;

  /** @param maxOpenFiles {@code spark.rapids.ress.serve.maxOpenFiles} */
  public ServeFileChannels(int maxOpenFiles) {
    this.maxOpen = maxOpenFiles;
    this.budget = new Semaphore(maxOpenFiles, true);
    LOG.info("[RESS] serve open-file budget = " + maxOpenFiles + " (fair semaphore)");
  }

  /** Open-file cap. */
  public int maxOpen() { return maxOpen; }

  /**
   * Acquire a shared refcounted channel for {@code file}, opening it under the fd budget on first
   * reference (blocks while the budget is exhausted). Each successful call must be balanced by
   * exactly one {@link #release(File)}.
   */
  public FileChannel acquire(File file) throws IOException {
    final String key = file.getPath();
    synchronized (lock) {
      RefCountedChannel e = open.get(key);
      if (e != null) { e.refCount++; return e.ch; }
    }
    // Budget acquire + open outside the lock so a wait on one file does not stall other files.
    final Semaphore b = budget;
    final FileChannel opened = openUnderBudget(b, file);
    synchronized (lock) {
      RefCountedChannel e = open.get(key);
      if (e != null) {
        // Lost the open race: discard ours and share the existing channel.
        closeQuietly(opened);
        b.release();
        e.refCount++;
        return e.ch;
      }
      RefCountedChannel ne = new RefCountedChannel(opened);
      ne.refCount = 1;
      open.put(key, ne);
      return opened;
    }
  }

  /** Release one {@link #acquire(File)} reference; the last one closes the fd and frees its permit. */
  public void release(File file) {
    final String key = file.getPath();
    FileChannel toClose = null;
    synchronized (lock) {
      RefCountedChannel e = open.get(key);
      if (e == null) return;
      if (--e.refCount <= 0) {
        open.remove(key);
        toClose = e.ch;
      }
    }
    if (toClose != null) {
      closeQuietly(toClose);
      budget.release();
    }
  }

  private FileChannel openUnderBudget(Semaphore b, File file) throws IOException {
    int attempt = 0;
    while (true) {
      b.acquireUninterruptibly();
      try {
        return FileChannel.open(file.toPath(), StandardOpenOption.READ);
      } catch (IOException ioe) {
        b.release();
        if (!isTooManyOpenFiles(ioe) || attempt++ >= EMFILE_RETRIES) {
          throw ioe;
        }
        // EMFILE with a free permit: non-serve fds oversubscribe the process; wait and retry.
        try {
          Thread.sleep(EMFILE_BACKOFF_MS);
        } catch (InterruptedException ie) {
          Thread.currentThread().interrupt();
          throw ioe;
        }
      }
    }
  }

  private static boolean isTooManyOpenFiles(Throwable t) {
    for (Throwable c = t; c != null; c = c.getCause()) {
      String m = c.getMessage();
      if (m != null && m.contains("Too many open files")) return true;
    }
    return false;
  }

  private static void closeQuietly(FileChannel ch) {
    try { ch.close(); } catch (IOException ignored) { /* ok */ }
  }
}
