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

package com.nageoffer.ai.ragent.rag.core.retrieval.postprocessor;

import com.nageoffer.ai.ragent.framework.convention.RetrievedChunk;
import com.nageoffer.ai.ragent.rag.config.SearchChannelProperties;
import com.nageoffer.ai.ragent.rag.core.retrieval.RetrievalBudget;
import com.nageoffer.ai.ragent.rag.core.retrieval.channel.SearchChannelResult;
import com.nageoffer.ai.ragent.rag.core.retrieval.channel.SearchChannelType;
import com.nageoffer.ai.ragent.rag.core.retrieval.channel.SearchContext;
import org.junit.jupiter.api.Test;

import java.util.List;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * {@link AdaptiveRrfPostProcessor} 与 {@link QueryProfileAnalyzer} 离线单元测试
 */
class AdaptiveRrfPostProcessorTest {

    private final QueryProfileAnalyzer analyzer = new QueryProfileAnalyzer();

    @Test
    void strategyEnablementIsMutuallyExclusiveWithClassicRrf() {
        SearchChannelProperties props = new SearchChannelProperties();
        FusionPostProcessor classic = new FusionPostProcessor(props);
        AdaptiveRrfPostProcessor adaptive = new AdaptiveRrfPostProcessor(props);
        SearchContext ctx = context("任意查询", 10);

        props.getFusion().setStrategy("rrf");
        assertTrue(classic.isEnabled(ctx));
        assertFalse(adaptive.isEnabled(ctx));

        props.getFusion().setStrategy("ADAPTIVE-RRF");
        assertFalse(classic.isEnabled(ctx));
        assertTrue(adaptive.isEnabled(ctx));

        props.getFusion().setStrategy("off");
        assertFalse(classic.isEnabled(ctx));
        assertFalse(adaptive.isEnabled(ctx));
    }

    @Test
    void alphaHalfProducesIdenticalOrderToClassicRrf() {
        SearchChannelProperties props = new SearchChannelProperties();
        props.getFusion().getAdaptive().setMinKeywordShare(0.5);
        props.getFusion().getAdaptive().setMaxKeywordShare(0.5);
        props.getFusion().getAdaptive().setSemanticQueryDiscount(0.0);
        props.getFusion().setStrategy("rrf");
        FusionPostProcessor classic = new FusionPostProcessor(props);
        props.getFusion().setStrategy("adaptive-rrf");
        AdaptiveRrfPostProcessor adaptive = new AdaptiveRrfPostProcessor(props);

        List<SearchChannelResult> results = List.of(
                channel(SearchChannelType.VECTOR, chunk("v1"), chunk("shared"), chunk("v2")),
                channel(SearchChannelType.KEYWORD, chunk("k1"), chunk("shared"), chunk("k2"))
        );
        List<RetrievedChunk> merged = List.of(chunk("v1"), chunk("shared"), chunk("v2"), chunk("k1"), chunk("k2"));
        SearchContext ctx = context("iPhone 17 256GB", 10);

        List<String> classicOrder = classic.process(copyOf(merged), results, ctx)
                .stream().map(RetrievedChunk::getId).toList();
        List<String> adaptiveOrder = adaptive.process(copyOf(merged), results, ctx)
                .stream().map(RetrievedChunk::getId).toList();

        assertEquals(classicOrder, adaptiveOrder, "alpha=0.5 时 adaptive-rrf 应与原版等权 RRF 排序一致");
    }

    @Test
    void exactModelQueryFavorsKeywordWinnerWhileSemanticQueryFavorsVectorWinner() {
        SearchChannelProperties props = new SearchChannelProperties();
        props.getFusion().setStrategy("adaptive-rrf");
        AdaptiveRrfPostProcessor adaptive = new AdaptiveRrfPostProcessor(props);
        FusionPostProcessor classic = new FusionPostProcessor(props);

        // keywordHit 仅在关键词通道排第 1；vectorHit 仅在向量通道排第 1
        List<SearchChannelResult> results = List.of(
                channel(SearchChannelType.VECTOR, chunk("vectorHit"), chunk("v2"), chunk("v3")),
                channel(SearchChannelType.KEYWORD, chunk("keywordHit"), chunk("k2"), chunk("k3"))
        );
        List<RetrievedChunk> merged = List.of(chunk("keywordHit"), chunk("vectorHit"), chunk("v2"), chunk("k2"));

        // 固定权重 RRF：keywordHit 与 vectorHit 都只在单通道拿第 1，分数打平，keywordHit 因先入列表靠前
        List<RetrievedChunk> fixedRanked = classic.process(copyOf(merged), results, context("iPhone 17 256GB", 10));
        assertEquals("keywordHit", fixedRanked.get(0).getId());

        // 精确型号查询：alpha=0.85，关键词倍率 1.7 远高于向量倍率 0.3，keywordHit 大幅领先
        List<RetrievedChunk> exactRanked = adaptive.process(copyOf(merged), results, context("iPhone 17 256GB 多少钱", 10));
        assertEquals("keywordHit", exactRanked.get(0).getId());
        float keywordWinnerScore = exactRanked.stream().filter(c -> c.getId().equals("keywordHit")).findFirst().orElseThrow().getScore();
        float vectorWinnerScore = exactRanked.stream().filter(c -> c.getId().equals("vectorHit")).findFirst().orElseThrow().getScore();
        assertTrue(keywordWinnerScore > vectorWinnerScore * 4, "精确查询下关键词冠军得分应显著高于向量冠军");

        // 长自然语言疑问句：alpha 降至 0.35 以下，向量倍率反超，vectorHit 跃居第一
        List<RetrievedChunk> semanticRanked = adaptive.process(
                copyOf(merged), results, context("手机用久了之后发烫很严重应该怎么有效降温", 10));
        assertEquals("vectorHit", semanticRanked.get(0).getId());
    }

    @Test
    void queryProfileAnalyzerProducesExpectedLabelsAndBounds() {
        SearchChannelProperties.Adaptive cfg = new SearchChannelProperties.Adaptive();

        QueryProfileAnalyzer.QueryProfile exact = analyzer.analyze("iPhone 17 256GB 价格", cfg);
        assertEquals("EXACT_ANCHORED", exact.label());
        assertEquals(cfg.getMaxKeywordShare(), exact.keywordShare(), 1e-6);

        QueryProfileAnalyzer.QueryProfile hexCode = analyzer.analyze("错误码 0x80070070 怎么处理", cfg);
        assertTrue(hexCode.keywordShare() > 0.6);

        QueryProfileAnalyzer.QueryProfile semantic = analyzer.analyze(
                "手机用久了之后发烫很严重应该怎么有效降温", cfg);
        assertTrue(semantic.semanticDiscountApplied());
        assertEquals("SEMANTIC_LEANING", semantic.label());
        assertEquals(0.40, semantic.keywordShare(), 1e-6);

        QueryProfileAnalyzer.QueryProfile plainShort = analyzer.analyze("退货政策有哪些规定", cfg);
        assertEquals(0.5, plainShort.keywordShare(), 1e-6, "无明确先验的短查询应保持中性 0.5 不偏向任一侧");

        QueryProfileAnalyzer.QueryProfile blank = analyzer.analyze("  ", cfg);
        assertEquals(0.5, blank.keywordShare(), 1e-6);
        assertEquals(1.0, blank.keywordMultiplier(), 1e-6);
        assertEquals(1.0, blank.vectorMultiplier(), 1e-6);
    }

    @Test
    void nonTargetChannelWeightRemainsUnscaledAndBudgetTruncates() {
        SearchChannelProperties props = new SearchChannelProperties();
        props.getFusion().setStrategy("adaptive-rrf");
        props.getFusion().setRrfK(20);
        props.getFusion().getChannelWeights().setGraph(0.5);
        AdaptiveRrfPostProcessor adaptive = new AdaptiveRrfPostProcessor(props);

        List<SearchChannelResult> results = List.of(
                channel(SearchChannelType.KEYWORD, chunk("k1")),
                channel(SearchChannelType.GRAPH, chunk("g1")),
                channel(SearchChannelType.VECTOR, chunk("v1"))
        );
        List<RetrievedChunk> merged = List.of(chunk("k1"), chunk("g1"), chunk("v1"));

        // alpha=0.85 时关键词倍率 1.7 > 图谱保持原始权重 0.5
        List<RetrievedChunk> out = adaptive.process(copyOf(merged), results, context("X200 Pro 参数", 1));
        assertEquals(1, out.size(), "candidateLimit=1 应截断候选池");
        assertEquals("k1", out.get(0).getId());
    }

    @Test
    void shouldClampKeywordShareWithinUnitIntervalWhenBoundsMisconfigured() {
        SearchChannelProperties props = new SearchChannelProperties();
        props.getFusion().getAdaptive().setMinKeywordShare(1.2);
        props.getFusion().getAdaptive().setMaxKeywordShare(1.8);
        QueryProfileAnalyzer.QueryProfile high = analyzer.analyze("iPhone 17 256GB", props.getFusion().getAdaptive());
        assertTrue(high.keywordShare() <= 1.0, "关键词份额不得超过 1.0，避免向量权重为负");
        assertTrue(high.vectorMultiplier() >= 0.0);

        props.getFusion().getAdaptive().setMinKeywordShare(-1.0);
        props.getFusion().getAdaptive().setMaxKeywordShare(-0.5);
        QueryProfileAnalyzer.QueryProfile low = analyzer.analyze("iPhone 17 256GB", props.getFusion().getAdaptive());
        assertTrue(low.keywordShare() >= 0.0, "关键词份额不得低于 0，避免关键词权重为负");
        assertTrue(low.keywordMultiplier() >= 0.0);
    }

    private SearchContext context(String question, int candidateLimit) {
        return SearchContext.builder()
                .question(question)
                .budget(new RetrievalBudget(20, candidateLimit, 10))
                .build();
    }

    private SearchChannelResult channel(SearchChannelType type, RetrievedChunk... chunks) {
        return SearchChannelResult.builder()
                .channelType(type)
                .channelName(type.name())
                .chunks(List.of(chunks))
                .build();
    }

    private RetrievedChunk chunk(String id) {
        return RetrievedChunk.builder().id(id).text("content-" + id).score(0f).build();
    }

    private List<RetrievedChunk> copyOf(List<RetrievedChunk> chunks) {
        return chunks.stream().map(c -> c.toBuilder().build()).toList();
    }
}
