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

import java.nio.ByteBuffer;
import java.util.HashMap;
import java.util.Map;
import java.util.logging.Logger;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

import org.apache.hadoop.conf.Configuration;
import org.apache.hadoop.metrics2.lib.DefaultMetricsSystem;
import org.apache.hadoop.yarn.server.api.ApplicationInitializationContext;
import org.apache.hadoop.yarn.server.api.ApplicationTerminationContext;
import org.apache.hadoop.yarn.server.api.AuxiliaryService;
import org.apache.hadoop.yarn.server.api.ContainerInitializationContext;
import org.apache.hadoop.yarn.server.api.ContainerTerminationContext;
import org.apache.spark.network.server.RpcHandler;
import org.apache.spark.network.util.JavaUtils;

import com.nvidia.spark.rapids.ress.metrics.RessMetrics2Source;
import com.nvidia.spark.rapids.ress.metrics.RessThroughputMetrics;

/**
 * YARN AuxiliaryService wrapper around {@link RessShuffleService}, running RESS inside the
 * NodeManager like Spark's {@code YarnShuffleService}. Executors find it via
 * {@code spark.shuffle.service.enabled=true} and {@code spark.shuffle.service.port}.
 *
 * <p>Register in yarn-site.xml: add {@code ress} to {@code yarn.nodemanager.aux-services} and
 * set {@code yarn.nodemanager.aux-services.ress.class} to this class. {@code spark.rapids.ress.*}
 * keys are set there as plain properties and passed to {@link RessShuffleService#start}.
 *
 * <p>Bind port: {@code spark.rapids.ress.port}, else {@code spark.shuffle.service.port}, else
 * 7337. It must match the executor's {@code spark.rapids.ress.port} (handoff) and
 * {@code spark.shuffle.service.port} (fetch).
 *
 * <p>The shaded rapids-ress-server jar must be on the NodeManager classpath.
 */
public class RessYarnAuxiliaryService extends AuxiliaryService {

    private static final Logger LOG =
        Logger.getLogger(RessYarnAuxiliaryService.class.getName());

    /** Default port when no port key is configured; matches RapidsConf.RESS_PORT's default. */
    public static final int DEFAULT_PORT = 7337;

    private final RessShuffleService inner = new RessShuffleService();

    /** metrics2 source and record names (JMX: Hadoop:service=NodeManager,name=RessShuffleService). */
    static final String METRICS_SOURCE = "RessShuffleService";
    static final String METRICS_RECORD = "ressShuffleService";

    public RessYarnAuxiliaryService() {
        // Only feeds NM logs; the aux-services key is authoritative.
        super("ress");
    }

    @Override
    protected void serviceInit(Configuration conf) throws Exception {
        super.serviceInit(conf);

        // Pass the whole Hadoop config through; unused keys are ignored.
        Map<String, String> ressConf = new HashMap<>();
        for (Map.Entry<String, String> e : conf) {
            ressConf.put(e.getKey(), e.getValue());
        }

        int port = new RessConf(ressConf).port(DEFAULT_PORT);
        LOG.info(String.format(
            "[RESS-aux] starting RessShuffleService on port=%d (%d config keys)",
            port, ressConf.size()));

        inner.start(ressConf, port);
        inner.startPoolFdReceiver();

        LOG.info(String.format(
            "[RESS-aux] RessShuffleService bound on port %d", inner.getPort()));

        // Spec 010 US4 (T043): expose the RESS counters through the NodeManager's metrics2 system, as
        // Spark's YarnShuffleService does for ExternalBlockHandler.ShuffleMetrics.
        try {
            DefaultMetricsSystem.instance().register(METRICS_SOURCE, "RESS shuffle service",
                new RessMetrics2Source(METRICS_RECORD, RessThroughputMetrics.registry()));
            LOG.info("[RESS-aux] registered metrics2 source " + METRICS_SOURCE);
        } catch (Throwable t) {
            LOG.warning("[RESS-aux] metrics2 source registration FAILED, RESS counters are not "
                + "exported to JMX/metrics2 sinks: " + t);
        }
    }

    @Override
    protected void serviceStop() throws Exception {
        try {
            try {
                DefaultMetricsSystem.instance().unregisterSource(METRICS_SOURCE);
            } catch (Throwable ignored) {
                // never registered, or the metrics system is already shut down
            }
            inner.stop();
        } finally {
            super.serviceStop();
        }
    }

    /**
     * Record the app's secret for authentication. Spark's ExecutorRunnable sends it as the
     * service data of the aux service named by {@code spark.shuffle.service.name}, so that must
     * name this service. The data is the secret itself, or, with
     * {@code spark.yarn.shuffle.server.recovery.disabled}, a JSON object with a "secret" field.
     */
    @Override
    public void initializeApplication(ApplicationInitializationContext context) {
        String appId = context.getApplicationId().toString();
        LOG.info("[RESS-aux] initializeApplication " + appId);
        try {
            String secret = appSecret(context.getApplicationDataForService());
            if (secret != null) {
                inner.registerAppSecret(appId, secret);
            }
        } catch (Throwable t) {
            LOG.warning("[RESS-aux] registering the secret failed for " + appId
                + ": " + t.getMessage());
        }
    }

    private static final Pattern JSON_SECRET =
        Pattern.compile("\"secret\"\\s*:\\s*\"([^\"]*)\"");

    /** The secret in {@code serviceData}, or null when there is none (authentication off). */
    static String appSecret(ByteBuffer serviceData) {
        if (serviceData == null || !serviceData.hasRemaining()) {
            return null;
        }
        String payload = JavaUtils.bytesToString(serviceData.duplicate());
        if (!payload.startsWith("{")) {
            return payload;
        }
        Matcher m = JSON_SECRET.matcher(payload);
        return m.find() ? m.group(1) : null;
    }

    /** Drop map outputs and imported peer mempools for the app. Idempotent. */
    @Override
    public void stopApplication(ApplicationTerminationContext context) {
        String appId = context.getApplicationId().toString();
        LOG.info("[RESS-aux] stopApplication " + appId);
        try {
            inner.removeApp(appId);
        } catch (Throwable t) {
            LOG.warning("[RESS-aux] removeApp failed for " + appId
                + ": " + t.getMessage());
        }
        // Executors killed ungracefully leave imported mempool handles alive in this JVM,
        // pinning their GPU pages; destroy them here.
        try {
            RpcHandler h = inner.getActiveHandler();
            if (h instanceof RessBlockHandler) {
                ((RessBlockHandler) h).destroyPeerPoolsForApp(appId);
            }
        } catch (Throwable t) {
            LOG.warning("[RESS-aux] destroyPeerPoolsForApp failed for " + appId
                + ": " + t.getMessage());
        }
        inner.unregisterAppSecret(appId);
    }

    @Override
    public void initializeContainer(ContainerInitializationContext context) {
        // No-op.
    }

    /** Destroy the imported peer mempool of the executor that ran in this container. Map
     *  outputs it wrote stay served until stopApplication. */
    @Override
    public void stopContainer(ContainerTerminationContext context) {
        String containerId = context.getContainerId().toString();
        String appId = context.getContainerId().getApplicationAttemptId().getApplicationId()
            .toString();
        try {
            RpcHandler h = inner.getActiveHandler();
            if (h instanceof RessBlockHandler
                    && ((RessBlockHandler) h).destroyPeerPoolForContainer(appId, containerId)) {
                LOG.info("[RESS-aux] stopContainer " + containerId + ": imported pool closed");
            }
        } catch (Throwable t) {
            LOG.warning("[RESS-aux] destroyPeerPoolForContainer failed for " + containerId
                + ": " + t.getMessage());
        }
    }

    /** Empty, like YarnShuffleService: executors read the port from their own conf. */
    @Override
    public ByteBuffer getMetaData() {
        return ByteBuffer.allocate(0);
    }
}
