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

package org.apache.spark.sql.rapids

import com.codahale.metrics.MetricRegistry
import com.nvidia.spark.rapids.ress.metrics.RessThroughputMetrics

import org.apache.spark.metrics.source.Source

/**
 * Spec 010 US4 (T043): exposes the RESS counter registry to Spark's MetricsSystem in local mode
 * (RESS inside the executor JVM), the way Spark's ShuffleMetricsSource exposes the shuffle
 * client's metrics. Same registry object the NVTX sampler and the NodeManager metrics2 source
 * read; this class adds no counters of its own.
 */
class RessMetricsSource extends Source {
  override val sourceName: String = "RESS"
  override val metricRegistry: MetricRegistry = RessThroughputMetrics.registry()
}
