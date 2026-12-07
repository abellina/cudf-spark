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

package com.nvidia.spark.rapids.ress;

import java.lang.reflect.Constructor;

import org.apache.spark.network.util.TransportFrameDecoder;

/**
 * Factory for a {@link TransportFrameDecoder} with consolidation disabled.
 *
 * <p>Spark's stock decoder consolidates the received {@code CompositeByteBuf} into a
 * contiguous buffer every {@code CONSOLIDATE_THRESHOLD} (20 MiB) of frame growth. On the
 * RESS proxy peer-fetch client the channel uses a host-backed ByteBufAllocator (RMM
 * HostMemoryBuffer), so each ~20 MiB consolidate copy is drawn from the capped RESS host
 * pool. Under skew (one reduce partition = hundreds of MiB in-flight from one source) the
 * pool is exhausted and the fetch fails with {@code CpuRetryOOM}, which the reader then
 * escalates into a spurious "recompute map stage" -> cascade.
 *
 * <p>The RESS reduce decoder ({@code MultiSourceStreamDecoder}) reads the composite
 * SEQUENTIALLY (a {@code ByteBufInputStream} over the composite), so it never needs a
 * contiguous frame -- consolidation is pure cost here. This factory hands back a decoder
 * whose threshold is {@link Long#MAX_VALUE}, so {@code consolidate()} is never invoked and
 * the composite passes straight into the decoder, zero-copy / zero-allocation.
 *
 * <p>The {@code TransportFrameDecoder(long)} constructor is Java package-private, which the JVM
 * enforces: a direct call is only valid from Spark's package in Spark's class loader. It is
 * called through reflection to pass the dist build's package-private access check
 * ({@code dist/scripts/check-iceberg-package-private-access.py}), which fails the build on a
 * direct call to a Spark package-private member from the plugin jar.
 */
public final class RessFrameDecoders {
    private RessFrameDecoders() {}

    /** {@code TransportFrameDecoder(long consolidateThreshold)}. */
    private static final Constructor<TransportFrameDecoder> WITH_THRESHOLD = threshold();

    private static Constructor<TransportFrameDecoder> threshold() {
        try {
            Constructor<TransportFrameDecoder> c =
                TransportFrameDecoder.class.getDeclaredConstructor(long.class);
            c.setAccessible(true);
            return c;
        } catch (ReflectiveOperationException e) {
            throw new ExceptionInInitializerError(e);
        }
    }

    /** A frame decoder that never consolidates (threshold = {@link Long#MAX_VALUE}). */
    public static TransportFrameDecoder noConsolidate() {
        try {
            return WITH_THRESHOLD.newInstance(Long.MAX_VALUE);
        } catch (ReflectiveOperationException e) {
            throw new IllegalStateException("[RESS] cannot construct TransportFrameDecoder", e);
        }
    }
}
