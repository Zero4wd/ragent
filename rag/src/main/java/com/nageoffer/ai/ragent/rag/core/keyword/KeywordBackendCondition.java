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

package com.nageoffer.ai.ragent.rag.core.keyword;

import org.springframework.context.annotation.Condition;
import org.springframework.context.annotation.ConditionContext;
import org.springframework.core.type.AnnotatedTypeMetadata;

import java.util.Locale;
import java.util.Set;

/**
 * 关键词检索后端装配条件：当 {@code rag.keyword.type} 为受支持的后端（es / lucene）时生效。
 * <p>
 * 原版 {@code KeywordSearchChannel} 使用 {@code @ConditionalOnProperty(havingValue = "es")} 写死了 ES，
 * 引入本地 Lucene 后端后统一收敛到本条件，保证「通道注册」与「检索/写入实现注册」判定规则一致。
 */
public class KeywordBackendCondition implements Condition {

    private static final Set<String> SUPPORTED_BACKENDS = Set.of("es", "lucene");

    @Override
    public boolean matches(ConditionContext context, AnnotatedTypeMetadata metadata) {
        String type = context.getEnvironment().getProperty("rag.keyword.type");
        return type != null
                && SUPPORTED_BACKENDS.contains(type.trim().toLowerCase(Locale.ROOT));
    }
}
