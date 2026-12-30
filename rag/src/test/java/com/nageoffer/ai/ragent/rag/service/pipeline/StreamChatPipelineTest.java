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

package com.nageoffer.ai.ragent.rag.service.pipeline;

import com.nageoffer.ai.ragent.infra.chat.LLMService;
import com.nageoffer.ai.ragent.infra.chat.StreamCallback;
import com.nageoffer.ai.ragent.rag.core.guidance.IntentGuidanceService;
import com.nageoffer.ai.ragent.rag.core.intent.IntentResolver;
import com.nageoffer.ai.ragent.rag.core.memory.ConversationMemoryService;
import com.nageoffer.ai.ragent.rag.core.prompt.AgentPromptResolver;
import com.nageoffer.ai.ragent.rag.core.prompt.PromptContext;
import com.nageoffer.ai.ragent.rag.core.prompt.RAGPromptService;
import com.nageoffer.ai.ragent.rag.core.retrieval.RetrievalEngine;
import com.nageoffer.ai.ragent.rag.core.rewrite.QueryRewriteService;
import com.nageoffer.ai.ragent.rag.core.rewrite.RewriteResult;
import com.nageoffer.ai.ragent.rag.core.source.CitationContextEnricher;
import com.nageoffer.ai.ragent.rag.core.source.GroundingChunksAssembler;
import com.nageoffer.ai.ragent.rag.core.source.SourcesAssembler;
import com.nageoffer.ai.ragent.rag.dto.RetrievalContext;
import com.nageoffer.ai.ragent.rag.dto.SubQuestionIntent;
import com.nageoffer.ai.ragent.framework.web.StreamTaskManager;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.extension.ExtendWith;
import org.mockito.ArgumentCaptor;
import org.mockito.InjectMocks;
import org.mockito.Mock;
import org.mockito.junit.jupiter.MockitoExtension;

import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.Set;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.ArgumentMatchers.anyList;
import static org.mockito.Mockito.verify;
import static org.mockito.Mockito.when;

@ExtendWith(MockitoExtension.class)
class StreamChatPipelineTest {

    @Mock
    private ConversationMemoryService memoryService;
    @Mock
    private QueryRewriteService queryRewriteService;
    @Mock
    private IntentResolver intentResolver;
    @Mock
    private IntentGuidanceService guidanceService;
    @Mock
    private RetrievalEngine retrievalEngine;
    @Mock
    private LLMService llmService;
    @Mock
    private RAGPromptService promptBuilder;
    @Mock
    private AgentPromptResolver agentPromptResolver;
    @Mock
    private StreamTaskManager taskManager;
    @Mock
    private SourcesAssembler sourcesAssembler;
    @Mock
    private GroundingChunksAssembler groundingChunksAssembler;
    @Mock
    private CitationContextEnricher citationContextEnricher;

    @InjectMocks
    private StreamChatPipeline pipeline;

    @Test
    void passesEligibleIntentIdsToPromptContext() {
        StreamCallback callback = org.mockito.Mockito.mock(StreamCallback.class);
        RewriteResult rewriteResult = new RewriteResult("改写问题", List.of("改写问题"));
        List<SubQuestionIntent> subIntents = List.of(new SubQuestionIntent("改写问题", List.of()));
        Set<String> eligibleIntentIds = Set.of("intent-1");
        RetrievalContext retrievalContext = RetrievalContext.builder()
                .kbContext("<content>资料</content>")
                .intentChunks(Map.of())
                .eligibleIntentIds(eligibleIntentIds)
                .build();

        when(memoryService.load("conversation-1", "user-1")).thenReturn(List.of());
        when(memoryService.append(any(), any(), any())).thenReturn("message-1");
        when(queryRewriteService.rewriteWithSplit("原问题", List.of())).thenReturn(rewriteResult);
        when(intentResolver.resolve(rewriteResult)).thenReturn(subIntents);
        when(guidanceService.detectAmbiguity("改写问题", subIntents)).thenReturn(Optional.empty());
        when(intentResolver.isSystemOnly(anyList())).thenReturn(false);
        when(retrievalEngine.retrieve(subIntents)).thenReturn(retrievalContext);
        when(intentResolver.mergeKbIntents(subIntents)).thenReturn(List.of());
        when(citationContextEnricher.enrich("<content>资料</content>", List.of()))
                .thenReturn("<content>资料</content>");
        when(promptBuilder.buildStructuredMessages(any(), anyList(), any(), anyList())).thenReturn(List.of());

        pipeline.execute(StreamChatContext.builder()
                .question("原问题")
                .conversationId("conversation-1")
                .taskId("task-1")
                .userId("user-1")
                .callback(callback)
                .build());

        ArgumentCaptor<PromptContext> promptContext = ArgumentCaptor.forClass(PromptContext.class);
        verify(promptBuilder).buildStructuredMessages(promptContext.capture(), anyList(), any(), anyList());
        assertEquals(eligibleIntentIds, promptContext.getValue().getEligibleIntentIds());
    }

    @Test
    void shortCircuitsClarificationHintWithoutCallingLlm() {
        StreamCallback callback = org.mockito.Mockito.mock(StreamCallback.class);
        RewriteResult rewriteResult = new RewriteResult("不激活能退货吗", List.of("不激活能退货吗"));
        List<SubQuestionIntent> subIntents = List.of(new SubQuestionIntent("不激活能退货吗", List.of()));
        String hint = "您的问题涉及「不激活」这一前提条件，请确认具体场景。";
        RetrievalContext retrievalContext = RetrievalContext.builder()
                .kbContext("")
                .intentChunks(Map.of())
                .clarificationHint(hint)
                .build();

        when(memoryService.load("conversation-1", "user-1")).thenReturn(List.of());
        when(memoryService.append(any(), any(), any())).thenReturn("message-1");
        when(queryRewriteService.rewriteWithSplit("不激活能退货吗", List.of())).thenReturn(rewriteResult);
        when(intentResolver.resolve(rewriteResult)).thenReturn(subIntents);
        when(guidanceService.detectAmbiguity("不激活能退货吗", subIntents)).thenReturn(Optional.empty());
        when(intentResolver.isSystemOnly(anyList())).thenReturn(false);
        when(retrievalEngine.retrieve(subIntents)).thenReturn(retrievalContext);

        pipeline.execute(StreamChatContext.builder()
                .question("不激活能退货吗")
                .conversationId("conversation-1")
                .taskId("task-1")
                .userId("user-1")
                .callback(callback)
                .build());

        verify(callback).onContent(hint);
        verify(callback).onComplete();
        org.mockito.Mockito.verifyNoInteractions(llmService, promptBuilder);
    }

    @Test
    void returnsDefaultEmptyMessageWhenRejectedWithoutHint() {
        StreamCallback callback = org.mockito.Mockito.mock(StreamCallback.class);
        RewriteResult rewriteResult = new RewriteResult("无关问题", List.of("无关问题"));
        List<SubQuestionIntent> subIntents = List.of(new SubQuestionIntent("无关问题", List.of()));
        RetrievalContext retrievalContext = RetrievalContext.builder()
                .kbContext("")
                .intentChunks(Map.of())
                .build();

        when(memoryService.load("conversation-1", "user-1")).thenReturn(List.of());
        when(memoryService.append(any(), any(), any())).thenReturn("message-1");
        when(queryRewriteService.rewriteWithSplit("无关问题", List.of())).thenReturn(rewriteResult);
        when(intentResolver.resolve(rewriteResult)).thenReturn(subIntents);
        when(guidanceService.detectAmbiguity("无关问题", subIntents)).thenReturn(Optional.empty());
        when(intentResolver.isSystemOnly(anyList())).thenReturn(false);
        when(retrievalEngine.retrieve(subIntents)).thenReturn(retrievalContext);

        pipeline.execute(StreamChatContext.builder()
                .question("无关问题")
                .conversationId("conversation-1")
                .taskId("task-1")
                .userId("user-1")
                .callback(callback)
                .build());

        verify(callback).onContent("未检索到与问题相关的文档内容。");
        verify(callback).onComplete();
        org.mockito.Mockito.verifyNoInteractions(llmService, promptBuilder);
    }
}
