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

package com.nvidia.spark.rapids.ress.handoff;

import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.ConcurrentHashMap;

import org.apache.spark.network.TransportContext;
import org.apache.spark.network.client.TransportClientBootstrap;
import org.apache.spark.network.client.TransportClientFactory;
import org.apache.spark.network.crypto.AuthClientBootstrap;
import org.apache.spark.network.sasl.SecretKeyHolder;
import org.apache.spark.network.util.TransportConf;

/**
 * Client factories for fetches from peer RESS servers. Without authentication one factory serves
 * every app. With it, a connection authenticates as one app and a peer serves it only that app's
 * blocks, so each app gets its own factory and connection pool, closed at stopApplication.
 */
public final class RessPeerClients implements AutoCloseable {

    private final TransportConf conf;
    private final TransportContext context;
    private final TransportClientBootstrap channelBootstrap;
    private final SecretKeyHolder secretHolder;
    private final TransportClientFactory shared;
    private final ConcurrentHashMap<String, TransportClientFactory> byApp =
        new ConcurrentHashMap<>();

    /**
     * @param channelBootstrap runs on every new connection
     * @param secretHolder the apps' secrets, or null when authentication is off
     */
    public RessPeerClients(TransportConf conf, TransportContext context,
                           TransportClientBootstrap channelBootstrap,
                           SecretKeyHolder secretHolder) {
        this.conf = conf;
        this.context = context;
        this.channelBootstrap = channelBootstrap;
        this.secretHolder = secretHolder;
        this.shared = secretHolder == null ? newFactory(null) : null;
    }

    /** The factory for connections that fetch {@code appId}'s blocks. */
    public TransportClientFactory forApp(String appId) {
        if (shared != null) {
            return shared;
        }
        return byApp.computeIfAbsent(appId, this::newFactory);
    }

    /** Close {@code appId}'s connections. No-op without authentication. */
    public void removeApp(String appId) {
        TransportClientFactory f = byApp.remove(appId);
        if (f != null) {
            f.close();
        }
    }

    @Override
    public void close() {
        if (shared != null) {
            shared.close();
        }
        for (String appId : new ArrayList<>(byApp.keySet())) {
            removeApp(appId);
        }
    }

    private TransportClientFactory newFactory(String appId) {
        List<TransportClientBootstrap> bootstraps = new ArrayList<>();
        if (appId != null) {
            bootstraps.add(new AuthClientBootstrap(conf, appId, secretHolder));
        }
        bootstraps.add(channelBootstrap);
        return context.createClientFactory(bootstraps);
    }
}
