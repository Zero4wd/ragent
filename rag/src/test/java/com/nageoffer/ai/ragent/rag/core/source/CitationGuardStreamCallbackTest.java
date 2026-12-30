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

import com.nageoffer.ai.ragent.framework.convention.ChatMessage;
import com.nageoffer.ai.ragent.framework.convention.SourceRef;
import com.nageoffer.ai.ragent.framework.web.StreamTaskManager;
import com.nageoffer.ai.ragent.infra.chat.StreamCallback;
import com.nageoffer.ai.ragent.infra.config.AIModelProperties;
import com.nageoffer.ai.ragent.rag.config.RAGConfigProperties;
import com.nageoffer.ai.ragent.rag.core.memory.ConversationMemoryService;
import com.nageoffer.ai.ragent.rag.service.ConversationGroupService;
import com.nageoffer.ai.ragent.rag.service.handler.StreamCallbackFactory;
import org.junit.jupiter.api.Test;
import org.mockito.ArgumentCaptor;
import org.springframework.web.servlet.mvc.method.annotation.SseEmitter;

import java.util.ArrayList;
import java.util.List;
import java.util.Set;
import java.util.concurrent.atomic.AtomicInteger;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertInstanceOf;
import static org.junit.jupiter.api.Assertions.assertNotSame;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.ArgumentMatchers.eq;
import static org.mockito.ArgumentMatchers.nullable;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.verify;
import static org.mockito.Mockito.when;

class CitationGuardStreamCallbackTest {

    private static StreamCallback collectingCallback(StringBuilder collected, List<String> receivedChunks,
                                                     AtomicInteger completeCount) {
        return new StreamCallback() {
            @Override
            public void onContent(String content) {
                collected.append(content);
                receivedChunks.add(content);
            }

            @Override
            public void onComplete() {
                completeCount.incrementAndGet();
            }

            @Override
            public void onError(Throwable error) {
            }
        };
    }

    private static List<SourceRef> twoSources() {
        return List.of(
                SourceRef.builder().index(1).docId("d1").build(),
                SourceRef.builder().index(2).docId("d2").build()
        );
    }

    @Test
    void removesInvalidCitationsEvenWhenSplitCharacterByCharacter() {
        String raw = "进程是资源单位[1](#ci"
                + "te-1)，错误越界[12](#cite-12)，锚点不一致[1](#cite-2)，普通链接[文档](https://a.com)正常。";
        String expected = CitationConsistencyValidator.clean(raw, Set.of(1, 2), false).cleanedText();

        StringBuilder collected = new StringBuilder();
        List<String> chunks = new ArrayList<>();
        AtomicInteger completeCount = new AtomicInteger();
        CitationGuardStreamCallback guard = new CitationGuardStreamCallback(
                collectingCallback(collected, chunks, completeCount), false);
        guard.onSources(twoSources());
        for (int i = 0; i < raw.length(); i++) {
            guard.onContent(raw.substring(i, i + 1));
        }
        guard.onComplete();

        assertEquals(expected, collected.toString());
        assertEquals("进程是资源单位[1](#cite-1)，错误越界，锚点不一致，普通链接[文档](https://a.com)正常。", collected.toString());
        assertEquals(3, guard.getTotalCitations());
        assertEquals(2, guard.getRemovedCitations());
        assertEquals(1, completeCount.get());
    }

    @Test
    void flushesTrailingNonCitationBracketOnceAtCompletion() {
        StringBuilder collected = new StringBuilder();
        List<String> chunks = new ArrayList<>();
        AtomicInteger completeCount = new AtomicInteger();
        CitationGuardStreamCallback guard = new CitationGuardStreamCallback(
                collectingCallback(collected, chunks, completeCount), false);
        guard.onSources(twoSources());
        guard.onContent("说明如下[1]");
        guard.onComplete();
        assertEquals("说明如下[1]", collected.toString());
        assertEquals(1, completeCount.get());
    }

    @Test
    void forwardsNonCitationTextImmediatelyWithoutBufferingDelay() {
        StringBuilder collected = new StringBuilder();
        List<String> chunks = new ArrayList<>();
        AtomicInteger completeCount = new AtomicInteger();
        CitationGuardStreamCallback guard = new CitationGuardStreamCallback(
                collectingCallback(collected, chunks, completeCount), false);
        guard.onSources(twoSources());
        guard.onContent("这是普通回答正文");
        assertEquals("这是普通回答正文", collected.toString(), "非角标正文应实时下发不增加首字延迟");
        guard.onComplete();
        assertEquals(1, completeCount.get());
    }

    @Test
    void factoryWrapsHandlerAndSanitizesPersistedMessageWhenEnabled() {
        RAGConfigProperties ragProps = new RAGConfigProperties();
        ragProps.setCitationGuardEnabled(true);
        ragProps.setCitationGuardBareBracket(false);
        ragProps.setCitationEnabled(true);

        ConversationMemoryService memoryService = mock(ConversationMemoryService.class);
        when(memoryService.append(eq("c1"), nullable(String.class), any(ChatMessage.class))).thenReturn("m1");
        ConversationGroupService groupService = mock(ConversationGroupService.class);
        StreamTaskManager taskManager = mock(StreamTaskManager.class);
        when(taskManager.isCancelled(any())).thenReturn(false);

        StreamCallbackFactory factory = new StreamCallbackFactory(
                new AIModelProperties(), memoryService, groupService, taskManager, ragProps);
        StreamCallback cb = factory.createChatEventHandler(new SseEmitter(), "c1", "t1");
        assertInstanceOf(CitationGuardStreamCallback.class, cb);

        cb.onSources(twoSources());
        cb.onContent("有效结论[1](#cite-1)，模型幻觉引用[99](#cite-99)。");
        cb.onComplete();

        ArgumentCaptor<ChatMessage> captor = ArgumentCaptor.forClass(ChatMessage.class);
        verify(memoryService).append(eq("c1"), nullable(String.class), captor.capture());
        assertEquals("有效结论[1](#cite-1)，模型幻觉引用。", captor.getValue().getContent());

        ragProps.setCitationGuardEnabled(false);
        StreamCallback plain = factory.createChatEventHandler(new SseEmitter(), "c1", "t2");
        assertNotSame(CitationGuardStreamCallback.class, plain.getClass());
    }
}
