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
import com.nageoffer.ai.ragent.framework.convention.ChatRequest;
import com.nageoffer.ai.ragent.framework.trace.RagTraceNode;
import com.nageoffer.ai.ragent.infra.enums.ModelProvider;
import com.nageoffer.ai.ragent.infra.model.ModelTarget;
import org.springframework.stereotype.Service;

/**
 * 火山方舟（Volcengine Ark）ChatClient，走 OpenAI 兼容协议 /api/v3/chat/completions
 * <p>
 * 方舟托管多厂商模型，思考参数支持度不一：只有候选显式声明 supportsThinking=true 时才下发
 * 方舟方言 thinking 对象（enabled/disabled），其余模型保持纯 OpenAI 标准请求体，避免 unknown parameter。
 * 同时剔除 OpenAI 规范之外的 top_k 字段。
 */
@Service
public class VolcengineChatClient extends AbstractOpenAIStyleChatClient {

    @Override
    public String provider() {
        return ModelProvider.VOLCENGINE.getId();
    }

    @Override
    protected JsonObject buildRequestBody(ChatRequest request, ModelTarget target, boolean stream) {
        JsonObject body = super.buildRequestBody(request, target, stream);
        body.remove("top_k");
        if (target != null && target.candidate() != null
                && Boolean.TRUE.equals(target.candidate().getSupportsThinking())) {
            JsonObject thinking = new JsonObject();
            thinking.addProperty("type", Boolean.TRUE.equals(request.getThinking()) ? "enabled" : "disabled");
            body.add("thinking", thinking);
        }
        return body;
    }

    @Override
    @RagTraceNode(name = "volcengine-chat", type = "LLM_PROVIDER")
    public String chat(ChatRequest request, ModelTarget target) {
        return doChat(request, target);
    }

    @Override
    public StreamCancellationHandle streamChat(ChatRequest request, StreamCallback callback, ModelTarget target) {
        return doStreamChat(request, callback, target);
    }
}
