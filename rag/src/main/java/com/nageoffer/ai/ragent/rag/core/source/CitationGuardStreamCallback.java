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

package com.nageoffer.ai.ragent.rag.core.source;

import com.nageoffer.ai.ragent.framework.convention.GroundingChunk;
import com.nageoffer.ai.ragent.framework.convention.SourceRef;
import com.nageoffer.ai.ragent.infra.chat.StreamCallback;
import lombok.extern.slf4j.Slf4j;

import java.util.List;
import java.util.Set;

/**
 * 行内引用一致性守卫（StreamCallback 装饰器）
 * <p>
 * 模型流式输出可能把一个角标拆成多次 delta（例如先输出 {@code "[1](#ci"}，再输出 {@code "te-9)"}），
 * 若逐块直接放行则无法在发出前判断编号是否合法。本守卫在内部缓冲「尚未闭合的疑似角标尾部」，
 * 仅将已经确定不构成角标的前缀实时推给下游，在 {@link #onComplete()} 前完成剩余缓冲校验并一次性下发。
 * <p>
 * 由于下游同时承担 SSE 实时推送与最终消息落库，装饰在回调外层可同时净化用户端展示与持久化文本。
 */
@Slf4j
public class CitationGuardStreamCallback implements StreamCallback {

    private static final String ANCHOR_PREFIX = "](#cite-";

    private final StreamCallback delegate;
    private final boolean bareBracketEnabled;
    private final StringBuilder pending = new StringBuilder();

    private Set<Integer> validIndices = Set.of();
    private int totalCitations;
    private int removedCitations;

    public CitationGuardStreamCallback(StreamCallback delegate, boolean bareBracketEnabled) {
        this.delegate = delegate;
        this.bareBracketEnabled = bareBracketEnabled;
    }

    @Override
    public void onReplyToMessageId(String messageId) {
        delegate.onReplyToMessageId(messageId);
    }

    @Override
    public void onSources(List<SourceRef> sources) {
        this.validIndices = CitationConsistencyValidator.validIndicesOf(sources);
        delegate.onSources(sources);
    }

    @Override
    public void onGroundingChunks(List<GroundingChunk> chunks) {
        delegate.onGroundingChunks(chunks);
    }

    @Override
    public void onContent(String chunk) {
        if (chunk == null || chunk.isEmpty()) {
            return;
        }
        pending.append(chunk);
        int holdStart = findHoldStart(pending);
        String ready = pending.substring(0, holdStart);
        if (!ready.isEmpty()) {
            CitationConsistencyValidator.Result result =
                    CitationConsistencyValidator.clean(ready, validIndices, bareBracketEnabled);
            recordStats(result);
            if (!result.cleanedText().isEmpty()) {
                delegate.onContent(result.cleanedText());
            }
        }
        if (holdStart > 0) {
            pending.delete(0, holdStart);
        }
    }

    @Override
    public void onThinking(String chunk) {
        delegate.onThinking(chunk);
    }

    @Override
    public void onComplete() {
        flushPending();
        delegate.onComplete();
        if (removedCitations > 0) {
            log.info("行内引用一致性守卫已过滤非法引用: removed={}, total={}", removedCitations, totalCitations);
        }
    }

    @Override
    public void onError(Throwable error) {
        flushPending();
        delegate.onError(error);
    }

    public int getTotalCitations() {
        return totalCitations;
    }

    public int getRemovedCitations() {
        return removedCitations;
    }

    private void flushPending() {
        if (pending.isEmpty()) {
            return;
        }
        CitationConsistencyValidator.Result result =
                CitationConsistencyValidator.clean(pending.toString(), validIndices, bareBracketEnabled);
        recordStats(result);
        pending.setLength(0);
        if (!result.cleanedText().isEmpty()) {
            delegate.onContent(result.cleanedText());
        }
    }

    private void recordStats(CitationConsistencyValidator.Result result) {
        totalCitations += result.totalCitations();
        removedCitations += result.removedCitations();
    }

    /**
     * 返回可安全立即下发的字符边界：尾部若仍是疑似未闭合角标则暂留，避免跨 delta 截断角标导致漏检
     */
    private int findHoldStart(StringBuilder buf) {
        int lastOpen = buf.lastIndexOf("[");
        if (lastOpen < 0) {
            return buf.length();
        }
        String tail = buf.substring(lastOpen);
        return isIncompleteCitationPrefix(tail) ? lastOpen : buf.length();
    }

    private boolean isIncompleteCitationPrefix(String tail) {
        int i = 1;
        while (i < tail.length() && Character.isDigit(tail.charAt(i))) {
            i++;
        }
        if (i == 1) {
            return tail.length() == 1;
        }
        String rest = tail.substring(i);
        if (ANCHOR_PREFIX.startsWith(rest)) {
            return true;
        }
        if (rest.startsWith(ANCHOR_PREFIX)) {
            return !rest.contains(")");
        }
        return false;
    }
}
