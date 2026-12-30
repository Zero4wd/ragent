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

package com.nageoffer.ai.ragent.infra.embedding;

import com.nageoffer.ai.ragent.infra.enums.ModelProvider;
import okhttp3.OkHttpClient;
import org.springframework.stereotype.Service;

/**
 * 火山方舟（Volcengine Ark）EmbeddingClient，走 OpenAI 兼容协议 /api/v3/embeddings
 * <p>
 * 支持方舟模型 ID 直调或推理接入点 ep-xxx（配在 candidate.model 字段即可）；
 * 向量维度由 candidate.dimension 经基类写入 dimensions 字段，需与向量库列维度保持一致。
 */
@Service
public class VolcengineEmbeddingClient extends AbstractOpenAIStyleEmbeddingClient {

    public VolcengineEmbeddingClient(OkHttpClient syncHttpClient) {
        super(syncHttpClient);
    }

    @Override
    public String provider() {
        return ModelProvider.VOLCENGINE.getId();
    }

    @Override
    protected int maxBatchSize() {
        return 32;
    }
}
