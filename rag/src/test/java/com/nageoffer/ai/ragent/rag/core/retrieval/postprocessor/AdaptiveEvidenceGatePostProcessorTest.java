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
import com.nageoffer.ai.ragent.rag.config.RAGConfigProperties;
import com.nageoffer.ai.ragent.rag.config.SearchChannelProperties;
import com.nageoffer.ai.ragent.rag.core.retrieval.KnowledgeRetrievalResult;
import com.nageoffer.ai.ragent.rag.core.retrieval.channel.SearchContext;
import org.junit.jupiter.api.Test;

import java.util.List;
import java.util.Map;
import java.util.Set;

import static org.junit.jupiter.api.Assertions.assertDoesNotThrow;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * 三级约束覆盖度证据门控（AdaptiveEvidenceGatePostProcessor）单元测试
 */
class AdaptiveEvidenceGatePostProcessorTest {

    private final ConstraintCoverageAnalyzer analyzer = new ConstraintCoverageAnalyzer();

    @Test
    void strategyModeIsMutuallyExclusiveAndLegacyValidationIsSkippedInAdaptiveMode() {
        SearchChannelProperties props = new SearchChannelProperties();
        RAGConfigProperties ragConfig = new RAGConfigProperties();
        ragConfig.setRerankEnabled(false);
        EvidenceGatePostProcessor legacyGate = new EvidenceGatePostProcessor(props, ragConfig);
        AdaptiveEvidenceGatePostProcessor adaptiveGate =
                new AdaptiveEvidenceGatePostProcessor(props, new ConstraintCoverageAnalyzer());

        SearchContext context = SearchContext.builder().question("测试").build();
        assertTrue(legacyGate.isEnabled(context));
        assertFalse(adaptiveGate.isEnabled(context));
        assertThrowsLegacyValidation(legacyGate);

        props.getEvidence().setMode("adaptive");
        assertFalse(legacyGate.isEnabled(context));
        assertTrue(adaptiveGate.isEnabled(context));
        assertDoesNotThrow(legacyGate::afterPropertiesSet,
                "adaptive 模式不依赖精排分，即使 rerankEnabled=false 也不应触发 legacy 启动拦截");
    }

    @Test
    void passesRelevantEvidenceWithoutRerankScore() {
        AdaptiveEvidenceGatePostProcessor gate = adaptiveGate();
        String question = "退货申请提交后多久可以审核通过";
        List<RetrievedChunk> chunks = List.of(
                chunk("1", "退货申请提交后将在 48 小时内完成审核，审核通过后请寄回商品", null, "售后政策")
        );
        SearchContext context = context(question);

        List<RetrievedChunk> out = gate.process(chunks, List.of(), context);

        assertEquals(1, out.size());
        assertNull(context.getClarificationHint());
    }

    @Test
    void rejectsIrrelevantNoiseWithoutRerankScoreAndLeavesHintNull() {
        AdaptiveEvidenceGatePostProcessor gate = adaptiveGate();
        List<RetrievedChunk> chunks = List.of(
                chunk("1", "显卡驱动安装失败解决方法，风扇转速控制曲线调节指南", null, "硬件维护手册")
        );
        SearchContext context = context("退货政策是什么");

        List<RetrievedChunk> out = gate.process(chunks, List.of(), context);

        assertTrue(out.isEmpty(), "无关噪声证据应被拦截");
        assertNull(context.getClarificationHint(), "REJECT 不生成澄清提示，交由上游返回无证据话术");
    }

    @Test
    void clarifiesWhenNegatedPremiseConflictsWithEvidence() {
        AdaptiveEvidenceGatePostProcessor gate = adaptiveGate();
        List<RetrievedChunk> chunks = List.of(
                chunk("1", "手机激活后非质量问题不支持七天无理由退货，请确认需求后再激活使用", null, "退货细则")
        );
        SearchContext context = context("不激活能退货吗");

        List<RetrievedChunk> out = gate.process(chunks, List.of(), context);

        assertTrue(out.isEmpty(), "否定前提未覆盖时不应把相反条件的证据塞进生成");
        assertNotNull(context.getClarificationHint());
        assertTrue(context.getClarificationHint().contains("不激活"), "澄清话术应明确指出未覆盖的前提条件");
    }

    @Test
    void passesWhenNegatedPremiseExplicitlyCovered() {
        AdaptiveEvidenceGatePostProcessor gate = adaptiveGate();
        List<RetrievedChunk> chunks = List.of(
                chunk("1", "手机未激活状态下支持七天无理由退货，激活后需经检测确认无问题方可退", null, "退货细则")
        );
        SearchContext context = context("不激活能退货吗");

        List<RetrievedChunk> out = gate.process(chunks, List.of(), context);

        assertEquals(1, out.size(), "证据明确覆盖未激活前提时应正常放行");
        assertNull(context.getClarificationHint());
    }

    @Test
    void interrogativePhrasesAreNotMistakenForNegationPremise() {
        List<ConstraintCoverageAnalyzer.Constraint> constraints = analyzer.extractConstraints("这个商品能不能退货？");
        assertTrue(constraints.stream().noneMatch(ConstraintCoverageAnalyzer.Constraint::negated),
                "「能不能」是疑问句式，不应抽取为否定前提");
    }

    @Test
    void extractsLongerNegationStemsAndWholeModelCodes() {
        List<ConstraintCoverageAnalyzer.Constraint> negConstraints =
                analyzer.extractConstraints("订单不确认收货可以发放积分吗？");
        assertTrue(negConstraints.stream().anyMatch(c -> c.negated() && c.stem().startsWith("确认收货")),
                "应抽取长度超过 3 字的否定前提词根，实际：" + negConstraints);

        List<ConstraintCoverageAnalyzer.Constraint> anchors =
                analyzer.extractConstraints("990PRO 和 MX8.0 以及 i7-13700K 保修政策一样吗");
        assertTrue(anchors.stream().anyMatch(c -> c.stem().equals("990pro")), "实际：" + anchors);
        assertTrue(anchors.stream().anyMatch(c -> c.stem().equals("mx8.0")), "MX8.0 不应被截断为 MX8，实际：" + anchors);
        assertTrue(anchors.stream().anyMatch(c -> c.stem().equals("i713700k")), "i7-13700K 应作为整体锚点，实际：" + anchors);
    }

    @Test
    void partialConstraintCoverageDoesNotPassWhenDefaultRequiresFullCoverage() {
        AdaptiveEvidenceGatePostProcessor gate = adaptiveGate();
        // 同时含一个型号锚点（未覆盖的 RTX5090）与一个可覆盖否定前提，总约束 2 个、覆盖 1 个
        List<RetrievedChunk> chunks = List.of(
                chunk("1", "手机未激活支持七天无理由退货，RTX4060 显卡支持三年质保", null, "综合售后政策")
        );
        SearchContext context = context("RTX5090 显卡不激活能退货吗");

        List<RetrievedChunk> out = gate.process(chunks, List.of(), context);

        assertTrue(out.isEmpty(), "默认硬约束阈值 1.0 下，部分约束未覆盖不得放行");
        assertNotNull(context.getClarificationHint());
        assertTrue(context.getClarificationHint().contains("RTX5090"));
    }

    @Test
    void usesRerankScoreWhenPresentAndNeverFallsBackToRrfScore() {
        AdaptiveEvidenceGatePostProcessor gate = adaptiveGate();
        // 词项相关性很低（本应 REJECT），但真实精排分 0.88 高于 pass 阈值且无约束冲突 -> PASS
        List<RetrievedChunk> reranked = List.of(
                chunk("1", "售后保障相关说明条款汇总正文", 0.03f, "售后总则", 0.88f)
        );
        assertEquals(1, gate.process(reranked, List.of(), context("退货申请提交后多久可以审核通过")).size());

        // rerankScore 全 null 时 score 上是 0.99 的余弦/融合残留分，不得当作精排分放行
        List<RetrievedChunk> noopScoreOnly = List.of(
                chunk("1", "显卡驱动安装失败解决方法", 0.99f, "显卡手册", null)
        );
        SearchContext context = context("退货政策是什么");
        assertTrue(gate.process(noopScoreOnly, List.of(), context).isEmpty(),
                "不得把 score 字段上的残留分数误当精排分使用");
    }

    @Test
    void grayZoneClarificationIncludesCandidateDocumentTopics() {
        AdaptiveEvidenceGatePostProcessor gate = adaptiveGate();
        // 构造部分词项重叠的候选，使无精排相关性落在灰区 [0.25, 0.55)
        List<RetrievedChunk> chunks = List.of(
                chunk("1", "订单退款与发票处理流程概述说明", null, "售后总则.pdf"),
                chunk("2", "订单退款特殊情形补充规则文档", null, "退换补充说明.docx")
        );
        SearchContext context = context("退款发票怎么办理才合规");

        List<RetrievedChunk> out = gate.process(chunks, List.of(), context);

        assertTrue(out.isEmpty());
        assertNotNull(context.getClarificationHint());
        assertTrue(context.getClarificationHint().contains("售后总则"), "灰区澄清应给出候选文档主题供用户选择");
        assertTrue(context.getClarificationHint().contains("退换补充说明"));
        assertFalse(context.getClarificationHint().contains(".pdf"), "主题展示应去掉文件扩展名");
    }

    @Test
    void knowledgeRetrievalResultKeepsBackwardCompatibleConstructor() {
        KnowledgeRetrievalResult legacy = new KnowledgeRetrievalResult(List.of(), Map.of(), Set.of("A"));
        assertNull(legacy.clarificationHint());

        KnowledgeRetrievalResult withHint = new KnowledgeRetrievalResult(List.of(), Map.of(), Set.of(), "  ");
        assertNull(withHint.clarificationHint(), "纯空白澄清提示应归一化为 null");

        KnowledgeRetrievalResult explicit = new KnowledgeRetrievalResult(List.of(), Map.of(), Set.of(), "请确认条件");
        assertEquals("请确认条件", explicit.clarificationHint());
    }

    private void assertThrowsLegacyValidation(EvidenceGatePostProcessor legacyGate) {
        try {
            legacyGate.afterPropertiesSet();
            throw new AssertionError("legacy 模式在 minRerankScore>0 且 rerankEnabled=false 时应抛 IllegalStateException");
        } catch (IllegalStateException expected) {
            // 预期行为：与原版 EvidenceGatePostProcessorTest 断言一致
        }
    }

    private AdaptiveEvidenceGatePostProcessor adaptiveGate() {
        SearchChannelProperties props = new SearchChannelProperties();
        props.getEvidence().setMode("adaptive");
        return new AdaptiveEvidenceGatePostProcessor(props, new ConstraintCoverageAnalyzer());
    }

    private SearchContext context(String question) {
        return SearchContext.builder().question(question).build();
    }

    private RetrievedChunk chunk(String id, String text, Float score, String docName) {
        return chunk(id, text, score, docName, null);
    }

    private RetrievedChunk chunk(String id, String text, Float score, String docName, Float rerankScore) {
        return RetrievedChunk.builder()
                .id(id)
                .text(text)
                .score(score == null ? 0.03f : score)
                .rerankScore(rerankScore)
                .docName(docName)
                .build();
    }
}
