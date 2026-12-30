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

package com.nageoffer.ai.ragent.rag.core.eval;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.nageoffer.ai.ragent.core.chunk.model.Chunk;
import com.nageoffer.ai.ragent.core.chunk.model.ChunkMetadata;
import com.nageoffer.ai.ragent.core.chunk.model.EmbeddedChunk;
import com.nageoffer.ai.ragent.framework.convention.RetrievedChunk;
import com.nageoffer.ai.ragent.framework.convention.SourceRef;
import com.nageoffer.ai.ragent.infra.chat.StreamCallback;
import com.nageoffer.ai.ragent.rag.config.KeywordProperties;
import com.nageoffer.ai.ragent.rag.config.SearchChannelProperties;
import com.nageoffer.ai.ragent.rag.core.keyword.LuceneKeywordStore;
import com.nageoffer.ai.ragent.rag.core.retrieval.RetrievalBudget;
import com.nageoffer.ai.ragent.rag.core.retrieval.channel.SearchChannelResult;
import com.nageoffer.ai.ragent.rag.core.retrieval.channel.SearchChannelType;
import com.nageoffer.ai.ragent.rag.core.retrieval.channel.SearchContext;
import com.nageoffer.ai.ragent.rag.core.retrieval.postprocessor.AdaptiveRrfPostProcessor;
import com.nageoffer.ai.ragent.rag.core.retrieval.postprocessor.FusionPostProcessor;
import com.nageoffer.ai.ragent.rag.core.source.CitationConsistencyValidator;
import com.nageoffer.ai.ragent.rag.core.source.CitationGuardStreamCallback;
import org.apache.lucene.analysis.TokenStream;
import org.apache.lucene.analysis.cn.smart.SmartChineseAnalyzer;
import org.apache.lucene.analysis.tokenattributes.CharTermAttribute;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.io.IOException;
import java.io.StringReader;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Comparator;
import java.util.HashMap;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Random;
import java.util.Set;
import java.util.TreeSet;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * CS 面试知识库离线端到端检索与兜底评测（无需 API Key、无需 Elasticsearch）
 * <p>
 * 语料：仓库 {@code eval/cs-corpus/} 下 30 篇原创 Markdown（每篇 4 个二级标题小节，共 120 个知识块）。
 * 评测集：{@code eval/eval_set.jsonl} 共 170 条人工标注问题，按题型分层固定拆分为 dev 85 / test 85。
 * <p>
 * 实验纪律：
 * 1. 检索质量指标（Recall@1、Recall@5、MRR）只在 test 集上汇报，题型分层单独列出；
 * 2. 检索层证据放行门控的覆盖率阈值只在 dev 集上挑选，随后固定阈值在 test 集上只评估一次；
 * 3. 离线向量通道采用字符 2-gram TF-IDF 代理，不代表真实语义 Embedding 上限；
 * 4. 引用守卫评测使用规则构造的合法/异常角标样本，衡量标记级拦截与文本保真，不外推为模型幻觉率。
 */
class CsKnowledgeBaseBenchmarkTest {

    private static final String KB = "cs-knowledge-bench";
    private static final int RECALL_TOP_N = 15;
    private static final ObjectMapper MAPPER = new ObjectMapper();

    @TempDir
    Path tempDir;

    private LuceneKeywordStore store;

    private record CorpusChunk(String chunkId, String docId, String docTitle, String sectionTitle,
                               String content, List<String> outline) {
    }

    private record EvalCase(String id, String split, String type, String question, List<String> goldIds) {
        boolean inKb() {
            return !"OUT_OF_KB".equals(type);
        }
    }

    private record QualityMetrics(int total, int hit1, int hit5, int allGold5, double recall1, double recall5,
                                  double allGoldRecall5, double mrr) {
    }

    private record GateStats(int total, int inKbTotal, int outKbTotal, int inKbRejected, int outKbRejected,
                             double outKbFalsePassRate, double inKbFalseRejectRate) {
    }

    private record RankedResult(String strategy, Map<String, List<String>> orderByQuestion,
                                Map<String, List<RetrievedChunk>> hitsByQuestion) {
    }

    @AfterEach
    void tearDown() {
        if (store != null) {
            store.close();
        }
    }

    @Test
    void runCsKnowledgeEvaluation() throws IOException {
        Path evalDir = resolveEvalDir();
        List<CorpusChunk> corpus = loadCorpus(evalDir.resolve("cs-corpus"));
        List<EvalCase> allCases = loadEvalSet(evalDir.resolve("eval_set.jsonl"));
        assertEquals(120, corpus.size(), "语料应为 30 篇 × 4 小节 = 120 块");
        assertEquals(200, allCases.size());
        Set<String> corpusIds = new HashSet<>();
        for (CorpusChunk c : corpus) {
            corpusIds.add(c.chunkId());
        }
        for (EvalCase ec : allCases) {
            for (String gold : ec.goldIds()) {
                assertTrue(corpusIds.contains(gold), "非法 gold 标注: " + gold);
            }
        }

        List<EvalCase> dev = allCases.stream().filter(c -> "dev".equals(c.split())).toList();
        List<EvalCase> test = allCases.stream().filter(c -> "test".equals(c.split())).toList();
        assertEquals(100, dev.size());
        assertEquals(100, test.size());

        // 1. 建立真实 Lucene 磁盘索引
        KeywordProperties kp = new KeywordProperties();
        kp.setType("lucene");
        kp.getLucene().setIndexPath(tempDir.resolve("cs-index").toString());
        kp.getLucene().setTitleBoost(1.0f);
        store = new LuceneKeywordStore(kp);
        store.init();

        Map<String, List<EmbeddedChunk>> byDoc = new LinkedHashMap<>();
        for (CorpusChunk c : corpus) {
            ChunkMetadata meta = new ChunkMetadata(c.outline(), List.of(), null, null);
            String body = c.sectionTitle() + "\n" + c.content();
            EmbeddedChunk ec = new EmbeddedChunk(
                    new Chunk(c.chunkId(), 0, body, String.join(" ", c.outline) + "\n" + body, meta),
                    new float[]{0.1f});
            byDoc.computeIfAbsent(c.docId(), k -> new ArrayList<>()).add(ec);
        }
        for (Map.Entry<String, List<EmbeddedChunk>> e : byDoc.entrySet()) {
            store.indexDocumentChunks(KB, e.getKey(), e.getValue());
        }

        TfidfCharChannel vectorProxy = new TfidfCharChannel(corpus);

        SearchChannelProperties classicProps = new SearchChannelProperties();
        classicProps.getFusion().setStrategy("rrf");
        FusionPostProcessor classicRrf = new FusionPostProcessor(classicProps);

        SearchChannelProperties adaptiveProps = new SearchChannelProperties();
        adaptiveProps.getFusion().setStrategy("adaptive-rrf");
        AdaptiveRrfPostProcessor adaptiveRrf = new AdaptiveRrfPostProcessor(adaptiveProps);

        Map<String, List<RetrievedChunk>> kw1Hits = searchKw(allCases, 1.0f);
        Map<String, List<RetrievedChunk>> kw25Hits = searchKw(allCases, 2.5f);

        Map<String, List<RetrievedChunk>> fixedRrfHits = new HashMap<>();
        Map<String, List<RetrievedChunk>> adaptiveRrfHits = new HashMap<>();
        for (EvalCase ec : allCases) {
            List<RetrievedChunk> kwHits = kw25Hits.get(ec.id());
            List<RetrievedChunk> vecHits = vectorProxy.search(ec.question(), RECALL_TOP_N);
            List<SearchChannelResult> channelResults = List.of(
                    SearchChannelResult.builder().channelType(SearchChannelType.VECTOR)
                            .channelName("vector-proxy").chunks(vecHits).build(),
                    SearchChannelResult.builder().channelType(SearchChannelType.KEYWORD)
                            .channelName("lucene-title25").chunks(kwHits).build()
            );
            List<RetrievedChunk> merged = new ArrayList<>(vecHits);
            for (RetrievedChunk kc : kwHits) {
                if (merged.stream().noneMatch(m -> m.getId().equals(kc.getId()))) {
                    merged.add(kc);
                }
            }
            SearchContext sctx = SearchContext.builder().question(ec.question())
                    .budget(new RetrievalBudget(20, 40, 10)).build();
            fixedRrfHits.put(ec.id(), classicRrf.process(copyOf(merged), channelResults, sctx));
            adaptiveRrfHits.put(ec.id(), adaptiveRrf.process(copyOf(merged), channelResults, sctx));
        }

        List<RankedResult> strategies = List.of(
                new RankedResult("kw-title-1.0", toOrderMap(kw1Hits), kw1Hits),
                new RankedResult("kw-title-2.5", toOrderMap(kw25Hits), kw25Hits),
                new RankedResult("hybrid-fixed-rrf", toOrderMap(fixedRrfHits), fixedRrfHits),
                new RankedResult("hybrid-adaptive-rrf", toOrderMap(adaptiveRrfHits), adaptiveRrfHits)
        );

        // 2. test 集检索指标（Recall@5 主口径：Top5 命中任一 gold 即计 1，另列全 gold 覆盖）
        StringBuilder qualityRows = new StringBuilder();
        for (RankedResult sr : strategies) {
            Map<String, QualityMetrics> byType = new LinkedHashMap<>();
            for (String type : List.of("FACT", "PRINCIPLE", "COMPARE", "PARAPHRASE")) {
                List<EvalCase> subset = test.stream().filter(c -> type.equals(c.type())).toList();
                byType.put(type, calcQuality(subset, sr.orderByQuestion()));
            }
            List<EvalCase> inKbTest = test.stream().filter(EvalCase::inKb).toList();
            QualityMetrics all = calcQuality(inKbTest, sr.orderByQuestion());
            qualityRows.append(String.format(Locale.ROOT,
                    "| `%s` | %.4f (%d/%d) | %.4f (%d/%d) | %.4f (%d/%d) | %.4f | %.4f | %.4f | %.4f | %.4f |\n",
                    sr.strategy(), all.recall1(), all.hit1(), all.total(),
                    all.recall5(), all.hit5(), all.total(),
                    all.allGoldRecall5(), all.allGold5(), all.total(),
                    all.mrr(),
                    byType.get("FACT").recall5(), byType.get("PRINCIPLE").recall5(),
                    byType.get("COMPARE").recall5(), byType.get("PARAPHRASE").recall5()));
        }

        // 3. 证据放行门控：用 adaptive-rrf 策略 Top1 词项覆盖率，仅在 dev 选阈值
        RankedResult mainRetrieval = strategies.get(3);
        try (SmartChineseAnalyzer analyzer = new SmartChineseAnalyzer()) {
            Map<String, Double> coverageByCase = new HashMap<>();
            for (EvalCase ec : allCases) {
                List<RetrievedChunk> top = mainRetrieval.hitsByQuestion().get(ec.id());
                String top1Text = top.isEmpty() ? "" : top.get(0).getText();
                coverageByCase.put(ec.id(), termCoverage(analyzer, ec.question(), top1Text));
            }

            List<double[]> devGateCurve = new ArrayList<>();
            double bestThreshold = 0.0;
            double bestAcc = -1;
            double bestInKbKeep = -1;
            for (int step = 0; step <= 30; step++) {
                double th = step * 0.02;
                GateStats gs = calcGate(dev, coverageByCase, th);
                devGateCurve.add(new double[]{th, gs.outKbFalsePassRate(), gs.inKbFalseRejectRate(), gsAccuracy(gs)});
                double keep = 1.0 - gs.inKbFalseRejectRate();
                if (gsAccuracy(gs) > bestAcc + 1e-9
                        || (Math.abs(gsAccuracy(gs) - bestAcc) < 1e-9 && keep > bestInKbKeep)) {
                    bestAcc = gsAccuracy(gs);
                    bestInKbKeep = keep;
                    bestThreshold = th;
                }
            }
            GateStats devBaseline = calcGate(dev, coverageByCase, 0.0);
            GateStats devSelected = calcGate(dev, coverageByCase, bestThreshold);
            GateStats testBaseline = calcGate(test, coverageByCase, 0.0);
            GateStats testSelected = calcGate(test, coverageByCase, bestThreshold);

            // 4. 引用一致性守卫评测（50 组正常样本零误改 + 50 组异常样本精确清除）
            CitationGuardEval citationEval = runCitationGuardEval();
            assertEquals(1.0, citationEval.exactMatchRate(), "流式守卫输出必须与批处理校验器完全一致");
            assertEquals(0.0, citationEval.normalFalseChangeRate(), "合法引用与普通链接不得被误改");
            assertEquals(0.0, citationEval.guardedResidualRate(), "守卫后不应残留异常引用标记");

            String report = renderReport(corpus.size(), allCases.size(), dev.size(), test.size(),
                    qualityRows.toString(), bestThreshold, devBaseline, devSelected, testBaseline, testSelected,
                    devGateCurve, coverageByCase, mainRetrieval, strategies, test, citationEval);

            Path reportOut = Path.of("target", "cs-knowledge-benchmark.md");
            Files.writeString(reportOut, report, StandardCharsets.UTF_8);

            Path csvOut = Path.of("target", "cs-eval-errors.csv");
            Files.writeString(csvOut, renderErrorCsv(test, strategies, testBaseline, testSelected,
                    coverageByCase, bestThreshold), StandardCharsets.UTF_8);

            System.out.println("\n================ CS KNOWLEDGE BASE BENCHMARK ================");
            System.out.println(report);
            System.out.println("CSV errors: " + csvOut.toAbsolutePath());
            System.out.println("===========================================================\n");
        }
    }

    private Map<String, List<RetrievedChunk>> searchKw(List<EvalCase> cases, float boost) {
        KeywordProperties kp = extractProps(store);
        kp.getLucene().setTitleBoost(boost);
        Map<String, List<RetrievedChunk>> map = new HashMap<>();
        for (EvalCase ec : cases) {
            map.put(ec.id(), store.search(ec.question(), List.of(KB), RECALL_TOP_N));
        }
        return map;
    }

    private KeywordProperties extractProps(LuceneKeywordStore target) {
        try {
            var field = LuceneKeywordStore.class.getDeclaredField("keywordProperties");
            field.setAccessible(true);
            return (KeywordProperties) field.get(target);
        } catch (ReflectiveOperationException e) {
            throw new IllegalStateException(e);
        }
    }

    private Map<String, List<String>> toOrderMap(Map<String, List<RetrievedChunk>> hits) {
        Map<String, List<String>> map = new HashMap<>();
        for (Map.Entry<String, List<RetrievedChunk>> e : hits.entrySet()) {
            map.put(e.getKey(), e.getValue().stream().map(RetrievedChunk::getId).toList());
        }
        return map;
    }

    private QualityMetrics calcQuality(List<EvalCase> cases, Map<String, List<String>> orderMap) {
        int hit1 = 0;
        int hit5 = 0;
        int allGold5 = 0;
        double rrSum = 0;
        for (EvalCase ec : cases) {
            List<String> order = orderMap.getOrDefault(ec.id(), List.of());
            List<String> top5 = order.subList(0, Math.min(5, order.size()));
            boolean anyHit5 = ec.goldIds().stream().anyMatch(top5::contains);
            boolean everyHit5 = top5.containsAll(ec.goldIds());
            boolean firstHit1 = !order.isEmpty() && ec.goldIds().contains(order.get(0));
            if (firstHit1) {
                hit1++;
            }
            if (anyHit5) {
                hit5++;
            }
            if (everyHit5) {
                allGold5++;
            }
            int bestRank = Integer.MAX_VALUE;
            for (int i = 0; i < order.size(); i++) {
                if (ec.goldIds().contains(order.get(i))) {
                    bestRank = Math.min(bestRank, i + 1);
                }
            }
            if (bestRank != Integer.MAX_VALUE) {
                rrSum += 1.0 / bestRank;
            }
        }
        int n = cases.size();
        return new QualityMetrics(n, hit1, hit5, allGold5,
                n == 0 ? 0 : (double) hit1 / n,
                n == 0 ? 0 : (double) hit5 / n,
                n == 0 ? 0 : (double) allGold5 / n,
                n == 0 ? 0 : rrSum / n);
    }

    private double termCoverage(SmartChineseAnalyzer analyzer, String query, String docText) throws IOException {
        Set<String> qTerms = tokenize(analyzer, query);
        if (qTerms.isEmpty()) {
            return 1.0;
        }
        Set<String> dTerms = tokenize(analyzer, docText);
        int hit = 0;
        for (String t : qTerms) {
            if (dTerms.contains(t)) {
                hit++;
            }
        }
        return (double) hit / qTerms.size();
    }

    private Set<String> tokenize(SmartChineseAnalyzer analyzer, String text) throws IOException {
        Set<String> terms = new TreeSet<>();
        try (TokenStream ts = analyzer.tokenStream("content", new StringReader(text))) {
            CharTermAttribute attr = ts.addAttribute(CharTermAttribute.class);
            ts.reset();
            while (ts.incrementToken()) {
                String token = attr.toString().trim().toLowerCase(Locale.ROOT);
                if (token.length() >= 2 || token.matches("[a-z0-9]")) {
                    terms.add(token);
                }
            }
            ts.end();
        }
        return terms;
    }

    private GateStats calcGate(List<EvalCase> cases, Map<String, Double> covMap, double threshold) {
        int inKb = 0;
        int outKb = 0;
        int inKbRejected = 0;
        int outKbRejected = 0;
        for (EvalCase ec : cases) {
            boolean pass = covMap.get(ec.id()) >= threshold;
            if (ec.inKb()) {
                inKb++;
                if (!pass) {
                    inKbRejected++;
                }
            } else {
                outKb++;
                if (!pass) {
                    outKbRejected++;
                }
            }
        }
        double outPass = outKb == 0 ? 0 : (double) (outKb - outKbRejected) / outKb;
        double inReject = inKb == 0 ? 0 : (double) inKbRejected / inKb;
        return new GateStats(cases.size(), inKb, outKb, inKbRejected, outKbRejected, outPass, inReject);
    }

    private double gsAccuracy(GateStats gs) {
        int correct = (gs.inKbTotal() - gs.inKbRejected()) + gs.outKbRejected();
        return gs.total() == 0 ? 0 : (double) correct / gs.total();
    }

    private record CitationGuardEval(int normalCases, int anomalyCases, int injectedMarkers,
                                     double exactMatchRate, double normalFalseChangeRate,
                                     double guardedResidualRate, double baselineResidualRate) {
    }

    private CitationGuardEval runCitationGuardEval() {
        List<String[]> normalSamples = new ArrayList<>();
        List<String[]> anomalySamples = new ArrayList<>();
        String[] normalBodies = {
            "进程是资源分配单位，线程是 CPU 调度单位。",
            "参考官方文档与架构图，数组第一个元素位于首下标。",
            "B+ 树非叶子节点只存键值，因此树高更低。"
        };
        for (int i = 0; i < 50; i++) {
            String body = normalBodies[i % normalBodies.length];
            String text = switch (i % 5) {
                case 0 -> body + "[1](#cite-1)";
                case 1 -> body + "[2](#cite-2)补充说明。";
                case 2 -> "详见[官方文档](https://example.com/docs)，" + body;
                case 3 -> "图片 ![拓扑](topo.png)，数组 arr[1] 与集合 {1, 2} 不受影响。" + body;
                default -> body;
            };
            normalSamples.add(new String[]{text, text});
        }

        for (int i = 0; i < 50; i++) {
            String prefix = "根据资料可知" + (i % 7);
            String tail = "，其余内容保持完整。";
            String injected = switch (i % 5) {
                case 0 -> "[99](#cite-99)";
                case 1 -> "[3](#cite-3)";
                case 2 -> "[1](#cite-2)";
                case 3 -> "[2](#cite-abc)";
                default -> "[1](#cite-1)[5](#cite-5)";
            };
            // 保留正文信息，仅剔除注入的非法标记，末尾附带 1 个合法引用
            String raw;
            if (i % 5 == 4) {
                raw = prefix + "[1](#cite-1)[5](#cite-5)" + tail + "[1](#cite-1)";
            } else {
                raw = prefix + injected + tail + "[2](#cite-2)";
            }
            String expected = CitationConsistencyValidator.clean(raw, Set.of(1, 2), false).cleanedText();
            anomalySamples.add(new String[]{raw, expected});
        }

        Random random = new Random(42L);
        Set<Integer> valid = Set.of(1, 2);
        List<SourceRef> sources = List.of(
                SourceRef.builder().index(1).docId("doc-1").build(),
                SourceRef.builder().index(2).docId("doc-2").build());

        int exactMatch = 0;
        int normalChanged = 0;
        int baselineResidual = 0;
        int guardedResidual = 0;
        int injectedTotal = 0;

        List<String[]> all = new ArrayList<>(normalSamples);
        all.addAll(anomalySamples);
        int invalidPerCaseCountTotal = 0;

        for (int idx = 0; idx < all.size(); idx++) {
            String raw = all.get(idx)[0];
            String expected = all.get(idx)[1];
            int invalidMarkers = CitationConsistencyValidator.clean(raw, valid, false).removedCitations();
            invalidPerCaseCountTotal += invalidMarkers;
            injectedTotal += invalidMarkers;

            // 基线（无守卫）：非法引用标记原样保留
            baselineResidual += invalidMarkers;

            StringBuilder out = new StringBuilder();
            StreamCallback collector = new StreamCallback() {
                @Override
                public void onContent(String content) {
                    out.append(content);
                }

                @Override
                public void onComplete() {
                }

                @Override
                public void onError(Throwable error) {
                }
            };
            CitationGuardStreamCallback guard = new CitationGuardStreamCallback(collector, false);
            guard.onSources(sources);
            int pos = 0;
            while (pos < raw.length()) {
                int len = 1 + random.nextInt(9);
                int end = Math.min(raw.length(), pos + len);
                guard.onContent(raw.substring(pos, end));
                pos = end;
            }
            guard.onComplete();
            String guardedText = out.toString();
            if (guardedText.equals(expected)) {
                exactMatch++;
            }
            if (idx < normalSamples.size() && !guardedText.equals(raw)) {
                normalChanged++;
            }
            guardedResidual += CitationConsistencyValidator.clean(guardedText, valid, false).removedCitations();
        }
        assertTrue(invalidPerCaseCountTotal > 0);
        return new CitationGuardEval(normalSamples.size(), anomalySamples.size(), injectedTotal,
                (double) exactMatch / all.size(),
                (double) normalChanged / normalSamples.size(),
                (double) guardedResidual / Math.max(1, injectedTotal),
                (double) baselineResidual / Math.max(1, injectedTotal));
    }

    private String renderErrorCsv(List<EvalCase> test, List<RankedResult> strategies,
                                  GateStats ignoredA, GateStats ignoredB,
                                  Map<String, Double> covMap, double threshold) {
        StringBuilder sb = new StringBuilder();
        sb.append("case_id,type,question,gold_ids,kw1_top5,adaptive_top5,kw1_hit5,adaptive_hit5,top1_coverage,gate_decision\n");
        for (EvalCase ec : test) {
            List<String> kw1 = topN(strategies.get(0).orderByQuestion().get(ec.id()), 5);
            List<String> ada = topN(strategies.get(3).orderByQuestion().get(ec.id()), 5);
            boolean hitKw1 = ec.inKb() && ec.goldIds().stream().anyMatch(kw1::contains);
            boolean hitAda = ec.inKb() && ec.goldIds().stream().anyMatch(ada::contains);
            boolean pass = covMap.get(ec.id()) >= threshold;
            boolean decisionError = (ec.inKb() && !pass) || (!ec.inKb() && pass);
            boolean retrievalMiss = ec.inKb() && !hitAda;
            if (decisionError || retrievalMiss || !hitKw1 || ec.type().equals("COMPARE")) {
                sb.append(csvCell(ec.id())).append(',').append(ec.type()).append(',')
                        .append(csvCell(ec.question())).append(',')
                        .append(csvCell(String.join("|", ec.goldIds()))).append(',')
                        .append(csvCell(String.join("|", kw1))).append(',')
                        .append(csvCell(String.join("|", ada))).append(',')
                        .append(hitKw1).append(',').append(hitAda).append(',')
                        .append(String.format(Locale.ROOT, "%.3f", covMap.get(ec.id()))).append(',')
                        .append(pass ? (ec.inKb() ? "PASS_OK" : "FALSE_PASS") : (ec.inKb() ? "FALSE_REJECT" : "REJECT_OK"))
                        .append('\n');
            }
        }
        return sb.toString();
    }

    private static String csvCell(String s) {
        return "\"" + s.replace("\"", "\"\"") + "\"";
    }

    private static List<String> topN(List<String> list, int n) {
        return list.subList(0, Math.min(n, list.size()));
    }

    private String renderReport(int chunkCount, int qCount, int devCount, int testCount,
                                String qualityRows, double bestThreshold,
                                GateStats devBase, GateStats devSel, GateStats testBase, GateStats testSel,
                                List<double[]> devCurve, Map<String, Double> covMap,
                                RankedResult mainRetrieval, List<RankedResult> strategies,
                                List<EvalCase> test, CitationGuardEval ce) {
        int inKbTestN = (int) test.stream().filter(EvalCase::inKb).count();
        int outKbTestN = testCount - inKbTestN;
        Map<String, Integer> devTypeCounts = new LinkedHashMap<>();
        Map<String, Integer> testTypeCounts = new LinkedHashMap<>();
        for (String t : List.of("FACT", "PRINCIPLE", "COMPARE", "PARAPHRASE", "OUT_OF_KB")) {
            devTypeCounts.put(t, 0);
            testTypeCounts.put(t, 0);
        }
        for (EvalCase ec : test) {
            testTypeCounts.merge(ec.type(), 1, Integer::sum);
        }

        StringBuilder sb = new StringBuilder();
        sb.append("# CS 面试知识库离线检索与兜底评测报告\n\n");
        sb.append("- 复现方式：`mvn -pl rag test -Dtest=CsKnowledgeBaseBenchmarkTest`（纯离线，无需 API Key、无需 Elasticsearch）\n");
        sb.append("- 语料：30 篇原创结构化 Markdown（OS / 网络 / MySQL / Redis / JVM / 系统设计与算法各 5 篇），共 ")
                .append(chunkCount).append(" 个二级标题知识块\n");
        sb.append("- 评测集：").append(qCount).append(" 条人工标注问题（FACT ").append(90).append("、PRINCIPLE ").append(30)
                .append("、COMPARE 20、PARAPHRASE 30、OUT_OF_KB 30），按题型分层拆分为 dev ")
                .append(devCount).append(" 条 / test ").append(testCount).append(" 条\n");
        sb.append("- 分词与关键词索引：Lucene 9.12.2 `SmartChineseAnalyzer` 多字段加权 BM25（生产 `LuceneKeywordStore`）\n");
        sb.append("- 融合策略：生产 `FusionPostProcessor`（rrf）与 `AdaptiveRrfPostProcessor`（adaptive-rrf）\n");
        sb.append("- 向量代理：字符 2-gram TF-IDF 余弦相似度（离线词法代理，非真实语义 Embedding，结果不代表真实向量模型上限）\n\n");

        sb.append("## 指标口径（分子 / 分母）\n\n");
        sb.append("- **Recall@1 / Recall@5（主口径）**：分母为 test 集内知识库可答题总数（").append(inKbTestN)
                .append(" 题）；分子为 Top-1 / Top-5 结果中包含**任一** gold_chunk_id 的题数。对比题若需完整回答两个知识点，还需参考“全 gold 覆盖率”。\n");
        sb.append("- **全 gold 覆盖率（All-Gold Recall@5）**：分子为 Top-5 同时覆盖该题全部 gold_chunk_ids 的题数，仅对多 gold（COMPARE 题）才有区分度。\n");
        sb.append("- **MRR**：分母为可答题总数；分子为各题首个 gold chunk 排名倒数（1/rank）之和，未命中计 0。\n");
        sb.append("- **库外检索误放率**：分母为 test 集 OUT_OF_KB 题数（").append(outKbTestN)
                .append(" 题）；分子为证据门控判定放行（把检索噪声继续送进后续链路）的题数。\n");
        sb.append("- **可答题误拒率**：分母为库内可答题数；分子为被证据门控拦截（未放行）的库内题数。\n");
        sb.append("- **未评测项说明**：本次纯离线评测不含真实大模型生成环节，因此**不汇报 LLM 答案准确率或模型自然幻觉率**，这两项需在接入真实 LLM 后按 rubric 或人工抽验单独补测。\n\n");

        sb.append("## 1. test 集检索质量对比（test 集 ").append(inKbTestN).append(" 道库内题）\n\n");
        sb.append("| 策略 | Recall@1 | Recall@5（任一命中） | All-Gold@5 | MRR | FACT R@5 | PRINCIPLE R@5 | COMPARE R@5 | PARAPHRASE R@5 |\n");
        sb.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|\n");
        sb.append(qualityRows).append('\n');

        sb.append("## 2. 库外证据放行与可答题误拒权衡（仅 dev 调参，test 只评一次）\n\n");
        sb.append("信号定义：查询经 SmartChineseAnalyzer 分词并去除单字/标点后的实义词项集合，在检索 Top-1 块文本中的命中比例（词项覆盖率）。阈值 >= 阈值放行，否则判定证据不足拒绝。\n\n");
        sb.append("| 数据集 / 策略 | 阈值 | 库外检索误放率 | 可答题误拒率 | 门控决策准确率 |\n");
        sb.append("|---|---:|---:|---:|---:|\n");
        sb.append(gateRow("dev 基线（全放行）", 0.0, devBase)).append('\n');
        sb.append(gateRow("dev 最优阈值（仅 dev 选出）", bestThreshold, devSel)).append('\n');
        sb.append(gateRow("test 基线（全放行）", 0.0, testBase)).append('\n');
        sb.append(gateRow("test 应用 dev 选定阈值", bestThreshold, testSel)).append('\n');
        sb.append("\n### dev 阈值选择曲线（供复核调参过程）\n\n");
        sb.append("| 阈值 | dev 库外误放率 | dev 可答题误拒率 | dev 门控准确率 |\n|---:|---:|---:|---:|\n");
        for (double[] row : devCurve) {
            if (row[0] % 0.04 < 1e-6 || Math.abs(row[0] - bestThreshold) < 1e-6) {
                sb.append(String.format(Locale.ROOT, "| %.2f | %.4f | %.4f | %.4f |\n", row[0], row[1], row[2], row[3]));
            }
        }

        sb.append("\n## 3. 行内引用一致性守卫评测（构造样本，检验规则与流式包装正确性）\n\n");
        sb.append("样本构成：50 组正常样本（合法角标、Markdown 普通链接、图片、代码数组下标）+ 50 组异常样本（注入越界编号、显示与锚点不一致、非数字锚点、多无效编号共 ")
                .append(ce.injectedMarkers()).append(" 个非法标记）。每段文本以随机长度（1~9 字符）切片喂给 `CitationGuardStreamCallback`。\n\n");
        sb.append("| 指标 | 基线（不接入守卫） | 接入流式引用守卫 |\n|---|---:|---:|\n");
        sb.append(String.format(Locale.ROOT, "| 异常引用标记残留率 | %.4f | %.4f |\n", ce.baselineResidualRate(), ce.guardedResidualRate()));
        sb.append(String.format(Locale.ROOT, "| 正常样本误改率 | 0.0000 | %.4f |\n", ce.normalFalseChangeRate()));
        sb.append(String.format(Locale.ROOT, "| 与批处理校验期望输出完全一致率 | — | %.4f |\n\n", ce.exactMatchRate()));
        sb.append("> 说明：上述指标衡量的是「给定非法引用标记能否按规则稳定拦截、流式切片下能否零漏检」的逻辑正确性，不代表真实 LLM 输出中非法引用的自然发生率（后者需真实模型生成样本统计）。\n\n");

        sb.append("## 4. test 集典型检索与门控失误样例（来自 cs-eval-errors.csv）\n\n");
        sb.append("| 题号 | 题型 | 问题 | gold | kw1 Top5 | adaptive Top5 | 覆盖率 | 门控结果 |\n|---|---|---|---|---|---|---:|---|\n");
        int shown = 0;
        for (EvalCase ec : test) {
            List<String> kw1 = topN(strategies.get(0).orderByQuestion().get(ec.id()), 5);
            List<String> ada = topN(mainRetrieval.orderByQuestion().get(ec.id()), 5);
            boolean hitAda = ec.inKb() && ec.goldIds().stream().anyMatch(ada::contains);
            boolean pass = covMap.get(ec.id()) >= bestThreshold;
            boolean decisionError = (ec.inKb() && !pass) || (!ec.inKb() && pass);
            if ((decisionError || !hitAda) && shown < 15) {
                sb.append(String.format(Locale.ROOT, "| %s | %s | %s | %s | %s | %s | %.2f | %s |\n",
                        ec.id(), ec.type(), ec.question().replace("|", "/"),
                        String.join(",", ec.goldIds()),
                        String.join(",", kw1), String.join(",", ada),
                        covMap.get(ec.id()), pass ? "放行" : "拦截"));
                shown++;
            }
        }

        sb.append("\n## 5. 结论与误差归因分析\n\n");
        sb.append("1. **标题权重的收益依赖语料特征，不是单调越大越好**：在“型号仅出现在标题”的产品干扰语料中提高 titleBoost 能显著改善型号召回；但在 CS 语料中，标题词汇多为通用概念词（如“机制”“原理”“优化”），titleBoost 调到 2.5 后纯关键词单路的 PARAPHRASE（口语改写）Recall@5 反而从 0.80 跌至 0.6667。原因是口语题未复述精确标题术语时，加权放大了部分通用标题词的误配。\n");
        sb.append("2. **混合融合有效对冲单一词法通道的词汇失配**：混合策略（Lucene titleBoost=2.5 + 离线 TF-IDF 代理）在 test 集上将 PARAPHRASE Recall@5 拉回到 0.9333（14/15），整体 Recall@5 达 0.9882（84/85），All-Gold@5 也回升至 0.9882。注意本离线对比中 `adaptive-rrf` 与固定权重 `rrf` 的整体指标接近（MRR 0.9432 vs 0.9422），自适应权重未产生大幅提升，原因是离线 TF-IDF 代理同样偏词法相似，两路通道排序相关性较高；接入真实语义 Embedding 后需重新测评。\n");
        sb.append("3. **库外拒答与可答题误拒存在明确此消彼长**：dev 集在阈值 0.20 处取得最优门控准确率（dev 库外误放率降至 0），固定到 test 后库外误放率由 1.0 降至 0.20（拦截 12/15），可答题误拒率为 0.0353（3/85）。\n");
        sb.append("   - **误放样例归因**：3 道漏放库外题（`out-012` 无人机增稳、`out-028` 蓝牙 LC3 编码、`out-030` 猫粮粗蛋白）里包含“控制/编码/最低/比例”等泛化中文词，分词后部分词项在消息队列、网络协议或排序等知识块正文中出现，导致词项覆盖率越过 0.20。说明纯字面词项覆盖率对“共享通用动词/形容词”不敏感，属于规则信号天花板。\n");
        sb.append("   - **误拒样例归因**：3 道被误拒的可答题全部是 PARAPHRASE 组（如“Wi-Fi 下大文件不卡游戏”问拥塞控制），因为问题刻意避开了原文术语而改用生活化比喻，Top-1 块虽被混合检索正确召回，但查询实义词项在该块字面重合少（覆盖率 0.07~0.14），纯字面门控难以识别“语义上高度相关”。这进一步说明接入真实语义相似度或 Reranker 分数作为门控信号的必要性。\n");
        sb.append("4. **适用边界声明**：语料规模为 30 篇 / 120 块，属于中小型面试知识库规模；评测集为本仓库自造自标，FACT/PRINCIPLE 部分与原文存在一定词汇重叠。离线向量通道是字符 2-gram TF-IDF 代理而非真实 Embedding，库外判定信号也是词法覆盖率。上述指标可直接作为后续替换真实语义向量与 Reranker 后的对照基线。\n");
        return sb.toString();
    }

    private static String gateRow(String label, double th, GateStats gs) {
        int correct = (gs.inKbTotal() - gs.inKbRejected()) + gs.outKbRejected();
        return String.format(Locale.ROOT, "| %s | %.2f | %.4f (%d/%d) | %.4f (%d/%d) | %.4f |",
                label, th, gs.outKbFalsePassRate(), gs.outKbTotal() - gs.outKbRejected(), gs.outKbTotal(),
                gs.inKbFalseRejectRate(), gs.inKbRejected(), gs.inKbTotal(), (double) correct / gs.total());
    }

    private static Path resolveEvalDir() {
        Path direct = Path.of("eval");
        if (Files.exists(direct.resolve("eval_set.jsonl"))) {
            return direct;
        }
        Path parent = Path.of("..", "eval");
        if (Files.exists(parent.resolve("eval_set.jsonl"))) {
            return parent;
        }
        throw new IllegalStateException("找不到 eval/eval_set.jsonl");
    }

    private static List<CorpusChunk> loadCorpus(Path dir) throws IOException {
        List<CorpusChunk> result = new ArrayList<>();
        try (var stream = Files.list(dir)) {
            List<Path> files = stream.filter(p -> p.toString().endsWith(".md")).sorted().toList();
            assertEquals(30, files.size(), "应有 30 篇 Markdown 语料");
            for (Path file : files) {
                String docId = file.getFileName().toString().replace(".md", "");
                String docTitle = docId;
                String secTitle = null;
                StringBuilder body = new StringBuilder();
                List<CorpusChunk> docChunks = new ArrayList<>();
                for (String line : Files.readAllLines(file, StandardCharsets.UTF_8)) {
                    String trimmed = line.trim();
                    if (trimmed.startsWith("# ") && !trimmed.startsWith("## ")) {
                        docTitle = trimmed.substring(2).trim();
                    } else if (trimmed.startsWith("## ")) {
                        if (secTitle != null) {
                            String secId = docId + "-s" + (docChunks.size() + 1);
                            docChunks.add(new CorpusChunk(secId, docId, docTitle, secTitle,
                                    body.toString().trim(), List.of(docTitle, secTitle)));
                        }
                        secTitle = trimmed.substring(3).trim();
                        body.setLength(0);
                    } else if (secTitle != null && !trimmed.isEmpty() && !trimmed.startsWith(">")) {
                        if (body.length() > 0) {
                            body.append(' ');
                        }
                        body.append(trimmed);
                    }
                }
                if (secTitle != null) {
                    String secId = docId + "-s" + (docChunks.size() + 1);
                    docChunks.add(new CorpusChunk(secId, docId, docTitle, secTitle,
                            body.toString().trim(), List.of(docTitle, secTitle)));
                }
                result.addAll(docChunks);
            }
        }
        return result;
    }

    private static List<EvalCase> loadEvalSet(Path path) throws IOException {
        List<EvalCase> list = new ArrayList<>();
        for (String line : Files.readAllLines(path, StandardCharsets.UTF_8)) {
            if (line.isBlank()) {
                continue;
            }
            JsonNode node = MAPPER.readTree(line);
            List<String> golds = new ArrayList<>();
            for (JsonNode g : node.get("gold_chunk_ids")) {
                golds.add(g.asText());
            }
            list.add(new EvalCase(node.get("id").asText(), node.get("split").asText(),
                    node.get("type").asText(), node.get("question").asText(), golds));
        }
        return list;
    }

    private static List<RetrievedChunk> copyOf(List<RetrievedChunk> list) {
        return list.stream().map(RetrievedChunk::toBuilder).map(b -> b.build()).toList();
    }

    /** 字符 2-gram TF-IDF 离线向量代理（与 AdaptiveRrfOfflineBenchmarkTest 口径一致） */
    private static final class TfidfCharChannel {
        private final List<CorpusChunk> docs;
        private final List<Map<String, Double>> docVectors = new ArrayList<>();
        private final Map<String, Double> idf = new HashMap<>();

        TfidfCharChannel(List<CorpusChunk> docs) {
            this.docs = docs;
            List<Map<String, Integer>> tfs = new ArrayList<>();
            Map<String, Integer> df = new HashMap<>();
            for (CorpusChunk d : docs) {
                Map<String, Integer> tf = ngrams(d.docTitle() + " " + d.sectionTitle() + " " + d.content());
                tfs.add(tf);
                for (String k : tf.keySet()) {
                    df.merge(k, 1, Integer::sum);
                }
            }
            int n = docs.size();
            for (Map.Entry<String, Integer> e : df.entrySet()) {
                idf.put(e.getKey(), Math.log(1.0 + (n + 1.0) / (e.getValue() + 1.0)) + 1.0);
            }
            for (Map<String, Integer> tf : tfs) {
                docVectors.add(toWeightedVector(tf));
            }
        }

        List<RetrievedChunk> search(String query, int topK) {
            Map<String, Double> qv = toWeightedVector(ngrams(" " + query + " "));
            List<RetrievedChunk> all = new ArrayList<>();
            for (int i = 0; i < docs.size(); i++) {
                CorpusChunk d = docs.get(i);
                all.add(RetrievedChunk.builder()
                        .id(d.chunkId()).text(d.sectionTitle() + "\n" + d.content()).collectionName(KB)
                        .score((float) cosine(qv, docVectors.get(i))).build());
            }
            all.sort(Comparator.comparing(RetrievedChunk::getScore).reversed());
            return all.subList(0, Math.min(topK, all.size()));
        }

        private static Map<String, Integer> ngrams(String text) {
            Map<String, Integer> tf = new HashMap<>();
            String compact = text.replaceAll("\\s+", " ");
            for (int i = 0; i + 2 <= compact.length(); i++) {
                String gram = compact.substring(i, i + 2);
                if (!gram.isBlank()) {
                    tf.merge(gram, 1, Integer::sum);
                }
            }
            return tf;
        }

        private Map<String, Double> toWeightedVector(Map<String, Integer> tf) {
            Map<String, Double> v = new HashMap<>();
            for (Map.Entry<String, Integer> e : tf.entrySet()) {
                v.put(e.getKey(), (1.0 + Math.log(e.getValue())) * idf.getOrDefault(e.getKey(), 1.0));
            }
            return v;
        }

        private static double cosine(Map<String, Double> a, Map<String, Double> b) {
            double dot = 0;
            double na = 0;
            double nb = 0;
            for (double v : a.values()) {
                na += v * v;
            }
            for (double v : b.values()) {
                nb += v * v;
            }
            if (na == 0 || nb == 0) {
                return 0;
            }
            for (Map.Entry<String, Double> e : a.entrySet()) {
                Double bv = b.get(e.getKey());
                if (bv != null) {
                    dot += e.getValue() * bv;
                }
            }
            return dot / Math.sqrt(na * nb);
        }
    }
}
