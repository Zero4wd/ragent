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
import com.nageoffer.ai.ragent.framework.convention.RetrievedChunkKey;
import com.nageoffer.ai.ragent.rag.config.SearchChannelProperties;
import com.nageoffer.ai.ragent.rag.core.retrieval.channel.SearchChannelResult;
import com.nageoffer.ai.ragent.rag.core.retrieval.channel.SearchChannelType;
import com.nageoffer.ai.ragent.rag.core.retrieval.channel.SearchContext;
import lombok.RequiredArgsConstructor;
import lombok.extern.slf4j.Slf4j;
import org.springframework.stereotype.Component;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;

/**
 * 自适应动态权重 RRF 融合后置处理器
 * <p>
 * 解决原版固定权重 RRF（vector: 1.0 / keyword: 1.0）在“精确型号/编号查询”与“自然语言语义查询”
 * 之间一刀切的问题：先由 {@link QueryProfileAnalyzer} 分析当前问题画像得到关键词份额 alpha，
 * 再按 keywordMultiplier = 2*alpha、vectorMultiplier = 2*(1-alpha) 调整两路通道在 RRF 中的贡献权重：
 * <pre>
 * score(chunk) = Σ_channel (baseWeight_channel * adaptiveMultiplier_channel) / (rrfK + rank_channel)
 * </pre>
 * 向后兼容设计：
 * <ul>
 *   <li>仅在 {@code rag.search.fusion.strategy=adaptive-rrf} 时启用，与原版 {@link FusionPostProcessor}（rrf）互斥</li>
 *   <li>alpha=0.5 时倍率均为 1.0，结果与原版等权 RRF 完全一致</li>
 *   <li>非向量/关键词通道（图谱、联网）保留 {@code fusion.channel-weights} 的原始配置权重，不做缩放</li>
 * </ul>
 */
@Slf4j
@Component
@RequiredArgsConstructor
public class AdaptiveRrfPostProcessor implements SearchResultPostProcessor {

    public static final String STRATEGY_ADAPTIVE_RRF = "adaptive-rrf";

    private final SearchChannelProperties properties;
    private final QueryProfileAnalyzer analyzer = new QueryProfileAnalyzer();

    @Override
    public String getName() {
        return "AdaptiveRrfFusion";
    }

    @Override
    public int getOrder() {
        return 5;
    }

    @Override
    public boolean isEnabled(SearchContext context) {
        return STRATEGY_ADAPTIVE_RRF.equalsIgnoreCase(properties.getFusion().getStrategy());
    }

    @Override
    public List<RetrievedChunk> process(List<RetrievedChunk> chunks,
                                        List<SearchChannelResult> results,
                                        SearchContext context) {
        if (chunks.isEmpty()) {
            return chunks;
        }

        QueryProfileAnalyzer.QueryProfile profile = analyzer.analyze(
                context.getQuestion(), properties.getFusion().getAdaptive());

        List<RetrievedChunk> ranked = results != null && results.size() > 1
                ? fuseByAdaptiveRrf(chunks, results, profile)
                : chunks;

        return truncateForRerank(ranked, results, resolveCandidateLimit(context), profile);
    }

    private List<RetrievedChunk> fuseByAdaptiveRrf(List<RetrievedChunk> chunks,
                                                   List<SearchChannelResult> results,
                                                   QueryProfileAnalyzer.QueryProfile profile) {
        int k = properties.getFusion().getRrfK();

        Map<String, Double> rrfScores = new LinkedHashMap<>();
        for (SearchChannelResult result : results) {
            double weight = baseWeightOf(result.getChannelType()) * adaptiveMultiplierOf(result.getChannelType(), profile);
            List<RetrievedChunk> channelChunks = result.getChunks();
            for (int rank = 0; rank < channelChunks.size(); rank++) {
                String key = RetrievedChunkKey.of(channelChunks.get(rank));
                rrfScores.merge(key, weight / (k + rank + 1), Double::sum);
            }
        }

        List<RetrievedChunk> fused = new ArrayList<>(chunks);
        for (RetrievedChunk chunk : fused) {
            Double score = rrfScores.get(RetrievedChunkKey.of(chunk));
            chunk.setScore(score != null ? score.floatValue() : 0f);
        }
        fused.sort(RetrievedChunk.BY_SCORE_DESC);
        return fused;
    }

    private List<RetrievedChunk> truncateForRerank(List<RetrievedChunk> ranked,
                                                   List<SearchChannelResult> results,
                                                   int limit,
                                                   QueryProfileAnalyzer.QueryProfile profile) {
        boolean truncate = limit > 0 && ranked.size() > limit;
        List<RetrievedChunk> candidates = truncate
                ? new ArrayList<>(ranked.subList(0, limit))
                : ranked;

        log.info("Adaptive-RRF 融合完成 - 画像: {}, alpha(关键词份额): {}, 关键词倍率: {}, 向量倍率: {}, 锚点数: {}, 送入 Rerank: {}/{}",
                profile.label(), String.format("%.3f", profile.keywordShare()),
                String.format("%.2f", profile.keywordMultiplier()),
                String.format("%.2f", profile.vectorMultiplier()),
                profile.anchorCount(), candidates.size(), ranked.size());

        if (results != null && results.size() > 1) {
            Map<String, Set<SearchChannelType>> index = ChannelAttribution.index(results);
            log.info("检索归因(Adaptive-RRF) - 融合池按通道: {}, 送入 Rerank 按通道: {}",
                    ChannelAttribution.format(ChannelAttribution.countByChannel(ranked, index)),
                    ChannelAttribution.format(ChannelAttribution.countByChannel(candidates, index)));
        }
        return candidates;
    }

    private int resolveCandidateLimit(SearchContext context) {
        return context.getBudget() != null
                ? context.getBudget().candidateLimit()
                : properties.getFusion().getRerankCandidateLimit();
    }

    private double adaptiveMultiplierOf(SearchChannelType type, QueryProfileAnalyzer.QueryProfile profile) {
        return switch (type) {
            case VECTOR -> profile.vectorMultiplier();
            case KEYWORD -> profile.keywordMultiplier();
            default -> 1.0;
        };
    }

    private double baseWeightOf(SearchChannelType type) {
        SearchChannelProperties.ChannelWeights w = properties.getFusion().getChannelWeights();
        return switch (type) {
            case VECTOR -> w.getVector();
            case KEYWORD -> w.getKeyword();
            case GRAPH -> w.getGraph();
            case WEB_SEARCH -> w.getWebSearch();
            case HYBRID -> w.getDefaultWeight();
        };
    }
}
