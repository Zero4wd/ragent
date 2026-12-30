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

package com.nageoffer.ai.ragent.infra.chat;

import com.google.gson.JsonObject;
import com.nageoffer.ai.ragent.framework.convention.ChatMessage;
import com.nageoffer.ai.ragent.framework.convention.ChatRequest;
import com.nageoffer.ai.ragent.infra.config.AIModelProperties;
import com.nageoffer.ai.ragent.infra.model.ModelTarget;
import org.junit.jupiter.api.Test;

import java.util.List;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

class VolcengineChatClientTest {

    private final VolcengineChatClient client = new VolcengineChatClient();

    @Test
    void providerIdShouldBeVolcengine() {
        assertEquals("volcengine", client.provider());
    }

    @Test
    void nonThinkingModelShouldOmitThinkingDialectAndNonStandardFields() {
        JsonObject body = client.buildRequestBody(request(Boolean.FALSE, 2), target(false), false);
        assertFalse(body.has("enable_thinking"));
        assertFalse(body.has("thinking"));
        assertFalse(body.has("top_k"));
        assertEquals("test-model", body.get("model").getAsString());
    }

    @Test
    void thinkingCapableCandidateShouldCarryThinkingObjectMatchingRequest() {
        JsonObject off = client.buildRequestBody(request(Boolean.FALSE, null), target(true), false);
        assertEquals("disabled", off.getAsJsonObject("thinking").get("type").getAsString());
        assertFalse(off.has("enable_thinking"));

        JsonObject on = client.buildRequestBody(request(Boolean.TRUE, null), target(true), true);
        assertEquals("enabled", on.getAsJsonObject("thinking").get("type").getAsString());
        assertTrue(on.get("stream").getAsBoolean());
    }

    private ChatRequest request(Boolean thinking, Integer topK) {
        return ChatRequest.builder()
                .messages(List.of(ChatMessage.user("你好")))
                .temperature(0D)
                .topK(topK)
                .thinking(thinking)
                .build();
    }

    private ModelTarget target(boolean supportsThinking) {
        AIModelProperties.ModelCandidate candidate = new AIModelProperties.ModelCandidate();
        candidate.setModel("test-model");
        candidate.setSupportsThinking(supportsThinking);
        return new ModelTarget("test-id", candidate, new AIModelProperties.ProviderConfig(), null);
    }
}
