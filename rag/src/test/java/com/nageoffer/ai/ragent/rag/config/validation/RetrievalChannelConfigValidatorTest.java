/*
 * Licensed to the Apache Software Foundation (ASF) under one or more
 * contributor license agreements.  See the NOTICE file distributed with
 * this work for additional information regarding copyright ownership.
 * The ASF licenses this file to You under the Apache License, Version 2.0
 * (the "License"); you may not use this file except in compliance with
 * the License.  You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

package com.nageoffer.ai.ragent.rag.config.validation;

import org.junit.jupiter.api.Test;

import java.util.List;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * 验证配置校验器同时认可以 ES 与本地 Lucene 作为关键词检索后端
 */
class RetrievalChannelConfigValidatorTest {

    private static final String TYPE_KEY = "rag.keyword.type";
    private static final String ENABLED_KEY = "rag.search.channels.keyword.enabled";

    @Test
    void luceneBackendShouldPassChannelConsistencyValidation() {
        Map<String, String> types = Map.of(TYPE_KEY, "lucene");
        List<RetrievalChannelConfigValidator.Violation> violations =
                RetrievalChannelConfigValidator.validate(types::get, key -> ENABLED_KEY.equals(key));

        assertTrue(violations.isEmpty(), "type=lucene 且开启关键词通道属于合法配置，不应误报");
    }

    @Test
    void noneBackendWithEnabledChannelShouldStillBeRejected() {
        Map<String, String> types = Map.of(TYPE_KEY, "none");
        List<RetrievalChannelConfigValidator.Violation> violations =
                RetrievalChannelConfigValidator.validate(types::get, key -> ENABLED_KEY.equals(key));

        assertEquals(1, violations.size());
        assertEquals(TYPE_KEY, violations.get(0).typeKey());
    }
}
