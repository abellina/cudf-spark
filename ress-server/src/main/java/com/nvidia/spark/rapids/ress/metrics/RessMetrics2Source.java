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

package com.nvidia.spark.rapids.ress.metrics;

import com.codahale.metrics.Counter;
import com.codahale.metrics.Gauge;
import com.codahale.metrics.Meter;
import com.codahale.metrics.Metric;
import com.codahale.metrics.MetricRegistry;
import org.apache.hadoop.metrics2.MetricsCollector;
import org.apache.hadoop.metrics2.MetricsInfo;
import org.apache.hadoop.metrics2.MetricsRecordBuilder;
import org.apache.hadoop.metrics2.MetricsSource;

import java.util.Map;

/**
 * Forwards {@link RessThroughputMetrics#registry()} to the NodeManager's Hadoop metrics2 system,
 * the way Spark's {@code YarnShuffleServiceMetrics} forwards {@code ExternalBlockHandler
 * .ShuffleMetrics} (spec 010 US4, T043). The NodeManager then exposes it over JMX and to any configured
 * metrics2 sink. Meter -> {@code <name>_count} counter plus rate gauges; Counter and Gauge ->
 * gauge. Every metric is emitted on every snapshot, including zeros.
 */
public final class RessMetrics2Source implements MetricsSource {
    private final String recordName;
    private final MetricRegistry registry;

    public RessMetrics2Source(String recordName, MetricRegistry registry) {
        this.recordName = recordName;
        this.registry = registry;
    }

    @Override
    public void getMetrics(MetricsCollector collector, boolean all) {
        MetricsRecordBuilder rb = collector.addRecord(recordName);
        for (Map.Entry<String, Metric> e : registry.getMetrics().entrySet()) {
            collect(rb, e.getKey(), e.getValue());
        }
    }

    private static void collect(MetricsRecordBuilder rb, String name, Metric metric) {
        if (metric instanceof Meter) {
            Meter m = (Meter) metric;
            rb.addCounter(info(name + "_count", "Count of meter " + name), m.getCount())
              .addGauge(info(name + "_rate1", "1 minute rate of meter " + name),
                  m.getOneMinuteRate())
              .addGauge(info(name + "_rate5", "5 minute rate of meter " + name),
                  m.getFiveMinuteRate())
              .addGauge(info(name + "_rateMean", "Mean rate of meter " + name),
                  m.getMeanRate());
        } else if (metric instanceof Counter) {
            rb.addGauge(info(name, "Value of counter " + name), ((Counter) metric).getCount());
        } else if (metric instanceof Gauge) {
            Object v = ((Gauge<?>) metric).getValue();
            MetricsInfo i = info(name, "Value of gauge " + name);
            if (v instanceof Integer) {
                rb.addGauge(i, (Integer) v);
            } else if (v instanceof Long) {
                rb.addGauge(i, (Long) v);
            } else if (v instanceof Float) {
                rb.addGauge(i, (Float) v);
            } else if (v instanceof Double) {
                rb.addGauge(i, (Double) v);
            } else {
                throw new IllegalStateException(
                    "[RESS] unsupported gauge value type for " + name + ": " + v);
            }
        } else {
            throw new IllegalStateException(
                "[RESS] unsupported metric type for " + name + ": " + metric.getClass());
        }
    }

    private static MetricsInfo info(String name, String description) {
        return new MetricsInfo() {
            @Override public String name() { return name; }
            @Override public String description() { return description; }
            @Override public String toString() { return name; }
        };
    }
}
