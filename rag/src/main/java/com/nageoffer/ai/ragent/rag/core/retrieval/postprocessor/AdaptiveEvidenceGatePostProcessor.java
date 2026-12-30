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
import com.nageoffer.ai.ragent.rag.core.retrieval.channel.SearchChannelResult;
import com.nageoffer.ai.ragent.rag.core.retrieval.channel.SearchContext;
import lombok.RequiredArgsConstructor;
import lombok.extern.slf4j.Slf4j;
import org.springframework.stereotype.Component;

import java.util.ArrayList;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Set;

/**
 * 三级约束覆盖度证据门控（adaptive 模式）
 * <p>
 * 解决原版 {@link EvidenceGatePostProcessor} 的两个局限：
 * <ul>
 *   <li>无精排分时一律放行（原文注释：走到这里说明闸门在空转），噪声证据直接进提示词</li>
 *   <li>只有「全保留 / 全丢弃」两种动作，对「主题相关但关键前提冲突」的查询无法给出澄清</li>
 * </ul>
 * 决策规则（位于 Rerank(order=10) 之后，order=15）：
 * <ul>
 *   <li>PASS：证据分达到放行阈值且硬约束覆盖率达标，保留全部候选进入生成</li>
 *   <li>CLARIFY：证据分处于灰区，或证据分高但关键前提（否定极性/型号锚点）未被证据覆盖；
 *       返回空列表防止错误证据入模，同时把零 LLM 生成的澄清话术写入 {@link SearchContext#getClarificationHint()}，
 *       由上游 StreamChatPipeline 短路直接输出给用户</li>
 *   <li>REJECT：证据分低于拒答阈值，返回空列表且不写澄清提示，由上游走「未检索到相关内容」兜底话术</li>
 * </ul>
 */
@Slf4j
@Component
@RequiredArgsConstructor
public class AdaptiveEvidenceGatePostProcessor implements SearchResultPostProcessor {

    public static final String MODE_ADAPTIVE = "adaptive";

    private final SearchChannelProperties properties;
    private final ConstraintCoverageAnalyzer analyzer;

    /** 单次决策结果（内部值对象） */
    public enum GateAction {
        PASS,
        CLARIFY,
        REJECT
    }

    @Override
    public String getName() {
        return "AdaptiveEvidenceGate";
    }

    @Override
    public int getOrder() {
        return 15;
    }

    @Override
    public boolean isEnabled(SearchContext context) {
        return MODE_ADAPTIVE.equalsIgnoreCase(properties.getEvidence().getMode());
    }

    @Override
    public List<RetrievedChunk> process(List<RetrievedChunk> chunks,
                                        List<SearchChannelResult> results,
                                        SearchContext context) {
        if (chunks == null || chunks.isEmpty()) {
            return chunks == null ? List.of() : chunks;
        }

        SearchChannelProperties.Evidence.AdaptiveGate config = properties.getEvidence().getAdaptive();
        int scanLimit = config.getMaxEvidenceScan() > 0 ? config.getMaxEvidenceScan() : 5;
        List<RetrievedChunk> topChunks = chunks.subList(0, Math.min(scanLimit, chunks.size()));

        // 精排分只读 rerankScore：该字段只有真精排客户端写入，noop 降级时严格为 null，不会误读 RRF 分
        Float maxRerankScore = maxFiniteRerankScore(topChunks);
        double evidenceScore;
        String scoreSource;
        if (maxRerankScore != null) {
            evidenceScore = maxRerankScore;
            scoreSource = "rerank";
        } else {
            evidenceScore = topChunks.stream()
                    .mapToDouble(c -> analyzer.lexicalRelevance(context.getQuestion(), c.getText()))
                    .max()
                    .orElse(0.0);
            scoreSource = "lexical-coverage";
        }

        ConstraintCoverageAnalyzer.ConstraintReport report =
                analyzer.evaluateConstraints(context.getQuestion(), topChunks, scanLimit);

        double passThreshold = clamp01(config.getPassScoreThreshold());
        double rejectThreshold = clamp01(config.getRejectScoreThreshold());
        double coverageThreshold = clamp01(config.getConstraintCoverageThreshold());

        GateAction action = decide(evidenceScore, report.coverage(), passThreshold, rejectThreshold, coverageThreshold);
        if (action == GateAction.PASS) {
            log.info("检索归因 - 自适应证据门控: 决策=PASS, 分数来源={}, 证据分={}, 约束覆盖率={}, 未覆盖约束={}, 候选数={}",
                    scoreSource, format(evidenceScore), format(report.coverage()), report.uncoveredDisplays(), chunks.size());
            return chunks;
        }

        // CLARIFY 与 REJECT 都不让当前候选进入生成上下文；CLARIFY 额外透传零 LLM 生成的澄清话术
        if (action == GateAction.CLARIFY) {
            String hint = buildClarificationHint(report, topChunks, config.getClarifyMaxTopics());
            context.setClarificationHint(hint);
        }
        log.info("检索归因 - 自适应证据门控: 决策={}, 分数来源={}, 证据分={}, 约束覆盖率={}, 未覆盖约束={}, 候选数={}",
                action, scoreSource, format(evidenceScore), format(report.coverage()),
                report.uncoveredDisplays(), chunks.size());
        return List.of();
    }

    private GateAction decide(double evidenceScore, double coverage,
                              double passThreshold, double rejectThreshold, double coverageThreshold) {
        if (evidenceScore < rejectThreshold) {
            return GateAction.REJECT;
        }
        if (evidenceScore >= passThreshold && coverage >= coverageThreshold) {
            return GateAction.PASS;
        }
        return GateAction.CLARIFY;
    }

    /**
     * 生成确定性的澄清话术：列出未覆盖的具体约束，或列举候选文档主题供用户确认，全程不调用 LLM
     */
    private String buildClarificationHint(ConstraintCoverageAnalyzer.ConstraintReport report,
                                          List<RetrievedChunk> topChunks,
                                          int maxTopics) {
        List<String> topics = candidateTopics(topChunks, maxTopics);
        if (!report.uncoveredDisplays().isEmpty()) {
            String conditions = String.join("」「", report.uncoveredDisplays());
            if (!topics.isEmpty()) {
                return "您的问题涉及「" + conditions + "」这一前提条件，但当前检索到的资料（如："
                        + String.join("、", topics) + "）中尚未明确说明该条件下的处理规则。为避免给出不准确的结论，"
                        + "请问您能否确认一下具体前提条件或适用场景？";
            }
            return "现有资料暂未明确覆盖您问题中的「" + conditions + "」这一前提条件，为避免给出不准确的结论，"
                    + "请问您能否补充确认一下具体前提条件或使用场景？";
        }

        if (!topics.isEmpty()) {
            StringBuilder options = new StringBuilder();
            for (int i = 0; i < topics.size(); i++) {
                options.append(i + 1).append(". ").append(topics.get(i)).append("  ");
            }
            return "检索到的资料与问题部分相关，但暂不足以确认准确答案。请问您想确认的是以下哪个方向？\n"
                    + options.toString().trim() + "\n您也可以补充具体的产品型号、时间或条件信息。";
        }
        return "现有资料与您的问题存在一定相关性，但信息尚不足以确认准确答案。请问您能否补充具体的产品型号、使用场景或时间条件？";
    }

    private List<String> candidateTopics(List<RetrievedChunk> topChunks, int maxTopics) {
        int limit = maxTopics > 0 ? maxTopics : 2;
        Set<String> names = new LinkedHashSet<>();
        for (RetrievedChunk chunk : topChunks) {
            String docName = chunk.getDocName();
            if (docName == null || docName.isBlank()) {
                continue;
            }
            String cleaned = docName.trim().replaceAll("(?i)\\.(pdf|docx?|md|txt|html?)$", "");
            names.add(cleaned);
            if (names.size() >= limit) {
                break;
            }
        }
        return new ArrayList<>(names);
    }

    private Float maxFiniteRerankScore(List<RetrievedChunk> chunks) {
        Float max = null;
        for (RetrievedChunk chunk : chunks) {
            Float score = chunk.getRerankScore();
            if (score == null || !Float.isFinite(score)) {
                continue;
            }
            if (max == null || score > max) {
                max = score;
            }
        }
        return max;
    }

    private double clamp01(double value) {
        if (!Double.isFinite(value)) {
            return 0.0;
        }
        return Math.max(0.0, Math.min(1.0, value));
    }

    private String format(double value) {
        return String.format("%.3f", value);
    }
}
