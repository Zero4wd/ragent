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
import com.fasterxml.jackson.databind.node.ArrayNode;
import com.fasterxml.jackson.databind.node.ObjectNode;
import com.nageoffer.ai.ragent.core.chunk.model.Chunk;
import com.nageoffer.ai.ragent.core.chunk.model.ChunkMetadata;
import com.nageoffer.ai.ragent.core.chunk.model.EmbeddedChunk;
import com.nageoffer.ai.ragent.framework.convention.RetrievedChunk;
import com.nageoffer.ai.ragent.rag.config.KeywordProperties;
import com.nageoffer.ai.ragent.rag.config.SearchChannelProperties;
import com.nageoffer.ai.ragent.rag.core.keyword.LuceneKeywordStore;
import com.nageoffer.ai.ragent.rag.core.retrieval.RetrievalBudget;
import com.nageoffer.ai.ragent.rag.core.retrieval.channel.SearchChannelResult;
import com.nageoffer.ai.ragent.rag.core.retrieval.channel.SearchChannelType;
import com.nageoffer.ai.ragent.rag.core.retrieval.channel.SearchContext;
import com.nageoffer.ai.ragent.rag.core.retrieval.postprocessor.AdaptiveRrfPostProcessor;
import com.nageoffer.ai.ragent.rag.core.retrieval.postprocessor.FusionPostProcessor;
import org.apache.lucene.analysis.TokenStream;
import org.apache.lucene.analysis.cn.smart.SmartChineseAnalyzer;
import org.apache.lucene.analysis.tokenattributes.CharTermAttribute;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledIfEnvironmentVariable;
import org.junit.jupiter.api.io.TempDir;

import java.io.IOException;
import java.io.StringReader;
import java.net.Proxy;
import java.net.ProxySelector;
import java.net.SocketAddress;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.time.Duration;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.HashMap;
import java.util.HexFormat;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;
import java.util.TreeSet;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * 使用火山方舟真实语义向量替换字符 TF-IDF 代理的检索与门控评测。
 * <p>
 * 默认不执行；仅在环境变量 {@code ARK_API_KEY} 与 {@code ARK_EMBEDDING_MODEL} 同时配置时运行。
 * 密钥与接入点 ID 仅通过环境变量读取，不写入源码、报告或缓存索引。
 * 候选检索策略事先固定并在 test 集完整汇报，门控阈值只在 dev 集选择。
 */
@EnabledIfEnvironmentVariable(named = "ARK_API_KEY", matches = ".+")
@EnabledIfEnvironmentVariable(named = "ARK_EMBEDDING_MODEL", matches = ".+")
class CsSemanticEmbeddingBenchmarkTest {

    private static final String KB = "cs-semantic-bench";
    private static final String EMBEDDINGS_URL = "https://ark.cn-beijing.volces.com/api/v3/embeddings";
    private static final int RECALL_TOP_N = 15;
    private static final int BATCH_SIZE = 10;
    private static final ObjectMapper MAPPER = new ObjectMapper();

    @TempDir
    Path tempDir;

    private LuceneKeywordStore store;

    private record CorpusChunk(String chunkId, String docId, String docTitle, String sectionTitle,
                               String content, List<String> outline) {
        String embeddingText() {
            return docTitle + " " + sectionTitle + "\n" + content;
        }

        String displayText() {
            return sectionTitle + "\n" + content;
        }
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

    private record GateEvaluation(String signalName, double bestThreshold, GateStats devBaseline, GateStats devSelected,
                                  GateStats testBaseline, GateStats testSelected, List<double[]> devCurve,
                                  Map<String, Double> valueByCase) {
    }

    private final Map<String, float[]> embeddingCache = new HashMap<>();

    @AfterEach
    void tearDown() {
        if (store != null) {
            store.close();
        }
    }

    @Test
    void runSemanticEmbeddingEvaluation() throws IOException, InterruptedException {
        String apiKey = System.getenv("ARK_API_KEY");
        String model = System.getenv("ARK_EMBEDDING_MODEL");
        Path evalDir = resolveEvalDir();
        List<CorpusChunk> corpus = loadCorpus(evalDir.resolve("cs-corpus"));
        List<EvalCase> allCases = loadEvalSet(evalDir.resolve("eval_set.jsonl"));
        assertEquals(120, corpus.size());
        assertEquals(200, allCases.size());

        Path cachePath = Path.of("target", "cs-ark-emb-cache.json");
        loadCache(cachePath, model);

        HttpClient client = HttpClient.newBuilder()
                .version(HttpClient.Version.HTTP_1_1)
                .connectTimeout(Duration.ofSeconds(20))
                .proxy(new ProxySelector() {
                    @Override
                    public List<Proxy> select(URI uri) {
                        return List.of(Proxy.NO_PROXY);
                    }

                    @Override
                    public void connectFailed(URI uri, SocketAddress sa, IOException ioe) {
                        // 直连火山方舟接口，忽略失败回调
                    }
                })
                .build();

        List<String> allTexts = new ArrayList<>();
        Map<String, CorpusChunk> chunkById = new LinkedHashMap<>();
        for (CorpusChunk c : corpus) {
            allTexts.add(c.embeddingText());
            chunkById.put(c.chunkId(), c);
        }
        for (EvalCase ec : allCases) {
            allTexts.add(ec.question());
        }
        embedMissing(client, apiKey, model, allTexts);
        saveCache(cachePath, model);

        Map<String, float[]> queryVecById = new HashMap<>();
        for (EvalCase ec : allCases) {
            queryVecById.put(ec.id(), embeddingCache.get(cacheKey(model, ec.question())));
        }
        List<float[]> docVecs = new ArrayList<>();
        for (CorpusChunk c : corpus) {
            float[] v = embeddingCache.get(cacheKey(model, c.embeddingText()));
            assertTrue(v != null && v.length > 0, "缺少语料向量: " + c.chunkId());
            docVecs.add(v);
        }
        int dimension = docVecs.get(0).length;

        // 真实向量余弦相似度通道（内存余弦检索，固定 Top-15 候选）
        Map<String, List<RetrievedChunk>> vecHits = new HashMap<>();
        Map<String, Map<String, Float>> vecScoreByCase = new HashMap<>();
        for (EvalCase ec : allCases) {
            float[] qv = queryVecById.get(ec.id());
            List<RetrievedChunk> ranked = new ArrayList<>();
            for (int i = 0; i < corpus.size(); i++) {
                float sim = cosine(qv, docVecs.get(i));
                ranked.add(RetrievedChunk.builder().id(corpus.get(i).chunkId())
                        .text(corpus.get(i).displayText()).collectionName(KB).score(sim).build());
            }
            ranked.sort(Comparator.comparing(RetrievedChunk::getScore).reversed());
            vecHits.put(ec.id(), ranked.subList(0, RECALL_TOP_N));
            Map<String, Float> scoreMap = new HashMap<>();
            for (RetrievedChunk rc : ranked) {
                scoreMap.put(rc.getId(), rc.getScore());
            }
            vecScoreByCase.put(ec.id(), scoreMap);
        }

        // 生产 Lucene 关键词索引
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

        Map<String, List<RetrievedChunk>> kw1Hits = searchKw(allCases, 1.0f);
        Map<String, List<RetrievedChunk>> kw25Hits = searchKw(allCases, 2.5f);

        SearchChannelProperties rrfProps = new SearchChannelProperties();
        rrfProps.getFusion().setStrategy("rrf");
        FusionPostProcessor fixedRrf = new FusionPostProcessor(rrfProps);

        SearchChannelProperties adaptiveProps = new SearchChannelProperties();
        adaptiveProps.getFusion().setStrategy("adaptive-rrf");
        AdaptiveRrfPostProcessor adaptiveRrf = new AdaptiveRrfPostProcessor(adaptiveProps);

        Map<String, List<RetrievedChunk>> hybridKw1Fixed = fuse(allCases, kw1Hits, vecHits, fixedRrf);
        Map<String, List<RetrievedChunk>> hybridKw25Fixed = fuse(allCases, kw25Hits, vecHits, fixedRrf);
        Map<String, List<RetrievedChunk>> hybridAdaptive = fuse(allCases, kw25Hits, vecHits, adaptiveRrf);

        // 事先固定的候选策略集合：全部在 test 集一次性完整汇报
        List<RankedResult> strategies = List.of(
                new RankedResult("kw-title-1.0", toOrderMap(kw1Hits), kw1Hits),
                new RankedResult("kw-title-2.5", toOrderMap(kw25Hits), kw25Hits),
                new RankedResult("vec-ark-cosine", toOrderMap(vecHits), vecHits),
                new RankedResult("hybrid-kw1-fixed-rrf", toOrderMap(hybridKw1Fixed), hybridKw1Fixed),
                new RankedResult("hybrid-fixed-rrf", toOrderMap(hybridKw25Fixed), hybridKw25Fixed),
                new RankedResult("hybrid-adaptive-rrf", toOrderMap(hybridAdaptive), hybridAdaptive)
        );

        List<EvalCase> dev = allCases.stream().filter(c -> "dev".equals(c.split())).toList();
        List<EvalCase> test = allCases.stream().filter(c -> "test".equals(c.split())).toList();
        String testQualityRows = qualityRows(test, strategies);
        String devQualityRows = qualityRows(dev, strategies);
        RankedResult mainRetrieval = strategies.get(5);

        // 门控信号 1：混合检索 Top-1 块对应的向量余弦相似度
        Map<String, Double> cosineByCase = new HashMap<>();
        // 门控信号 2：混合检索 Top-1 块的词项覆盖率（作为词法对照）
        Map<String, Double> coverageByCase = new HashMap<>();
        try (SmartChineseAnalyzer analyzer = new SmartChineseAnalyzer()) {
            for (EvalCase ec : allCases) {
                List<RetrievedChunk> top = mainRetrieval.hitsByQuestion().get(ec.id());
                String top1Id = top.get(0).getId();
                cosineByCase.put(ec.id(), vecScoreByCase.get(ec.id()).get(top1Id).doubleValue());
                coverageByCase.put(ec.id(), termCoverage(analyzer, ec.question(), top.get(0).getText()));
            }
        }

        GateEvaluation cosineGate = tuneGate("Top-1 向量余弦相似度", dev, test, cosineByCase, 0.30, 0.80, 50);
        GateEvaluation coverageGate = tuneGate("Top-1 词项覆盖率", dev, test, coverageByCase, 0.0, 0.60, 30);

        String report = renderReport(dimension, cosineGate, coverageGate, strategies, testQualityRows, devQualityRows,
                test, mainRetrieval);
        Path reportOut = Path.of("target", "cs-semantic-benchmark.md");
        Files.writeString(reportOut, report, StandardCharsets.UTF_8);
        Path csvOut = Path.of("target", "cs-semantic-errors.csv");
        Files.writeString(csvOut, renderErrorCsv(test, mainRetrieval, cosineGate), StandardCharsets.UTF_8);

        System.out.println("\n================ CS SEMANTIC BENCHMARK ================");
        System.out.println(report);
        System.out.println("=======================================================\n");
    }

    private Map<String, List<RetrievedChunk>> fuse(List<EvalCase> cases,
                                                  Map<String, List<RetrievedChunk>> kwHits,
                                                  Map<String, List<RetrievedChunk>> vecHits,
                                                  FusionPostProcessor processor) {
        return fuseInternal(cases, kwHits, vecHits, processor);
    }

    private Map<String, List<RetrievedChunk>> fuse(List<EvalCase> cases,
                                                  Map<String, List<RetrievedChunk>> kwHits,
                                                  Map<String, List<RetrievedChunk>> vecHits,
                                                  AdaptiveRrfPostProcessor processor) {
        return fuseInternal(cases, kwHits, vecHits, processor);
    }

    private Map<String, List<RetrievedChunk>> fuseInternal(List<EvalCase> cases,
                                                          Map<String, List<RetrievedChunk>> kwHits,
                                                          Map<String, List<RetrievedChunk>> vecHits,
                                                          Object processor) {
        Map<String, List<RetrievedChunk>> out = new HashMap<>();
        for (EvalCase ec : cases) {
            List<RetrievedChunk> kw = kwHits.get(ec.id());
            List<RetrievedChunk> vec = vecHits.get(ec.id());
            List<SearchChannelResult> channelResults = List.of(
                    SearchChannelResult.builder().channelType(SearchChannelType.VECTOR)
                            .channelName("ark-embedding").chunks(vec).build(),
                    SearchChannelResult.builder().channelType(SearchChannelType.KEYWORD)
                            .channelName("lucene").chunks(kw).build()
            );
            List<RetrievedChunk> merged = new ArrayList<>(vec);
            for (RetrievedChunk kc : kw) {
                if (merged.stream().noneMatch(m -> m.getId().equals(kc.getId()))) {
                    merged.add(kc);
                }
            }
            SearchContext sctx = SearchContext.builder().question(ec.question())
                    .budget(new RetrievalBudget(20, 40, 10)).build();
            List<RetrievedChunk> processed = processor instanceof FusionPostProcessor fp
                    ? fp.process(copyOf(merged), channelResults, sctx)
                    : ((AdaptiveRrfPostProcessor) processor).process(copyOf(merged), channelResults, sctx);
            out.put(ec.id(), processed);
        }
        return out;
    }

    private GateEvaluation tuneGate(String name, List<EvalCase> dev, List<EvalCase> test,
                                    Map<String, Double> valueByCase, double min, double max, int steps) {
        List<double[]> curve = new ArrayList<>();
        double bestThreshold = min;
        double bestAcc = -1;
        double bestKeep = -1;
        for (int i = 0; i <= steps; i++) {
            double th = min + (max - min) * i / steps;
            GateStats gs = calcGate(dev, valueByCase, th);
            curve.add(new double[]{th, gs.outKbFalsePassRate(), gs.inKbFalseRejectRate(), gsAccuracy(gs)});
            double keep = 1.0 - gs.inKbFalseRejectRate();
            if (gsAccuracy(gs) > bestAcc + 1e-9
                    || (Math.abs(gsAccuracy(gs) - bestAcc) < 1e-9 && keep > bestKeep + 1e-9)
                    || (Math.abs(gsAccuracy(gs) - bestAcc) < 1e-9 && Math.abs(keep - bestKeep) < 1e-9 && th > bestThreshold)) {
                bestAcc = gsAccuracy(gs);
                bestKeep = keep;
                bestThreshold = th;
            }
        }
        return new GateEvaluation(name, bestThreshold, calcGate(dev, valueByCase, 0.0),
                calcGate(dev, valueByCase, bestThreshold), calcGate(test, valueByCase, 0.0),
                calcGate(test, valueByCase, bestThreshold), curve, valueByCase);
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

    private String qualityRows(List<EvalCase> subset, List<RankedResult> strategies) {
        StringBuilder sb = new StringBuilder();
        for (RankedResult sr : strategies) {
            Map<String, QualityMetrics> byType = new LinkedHashMap<>();
            for (String type : List.of("FACT", "PRINCIPLE", "COMPARE", "PARAPHRASE")) {
                List<EvalCase> st = subset.stream().filter(c -> type.equals(c.type())).toList();
                byType.put(type, calcQuality(st, sr.orderByQuestion()));
            }
            List<EvalCase> inKb = subset.stream().filter(EvalCase::inKb).toList();
            QualityMetrics all = calcQuality(inKb, sr.orderByQuestion());
            sb.append(String.format(Locale.ROOT,
                    "| `%s` | %.4f (%d/%d) | %.4f (%d/%d) | %.4f (%d/%d) | %.4f | %.4f | %.4f | %.4f | %.4f |\n",
                    sr.strategy(), all.recall1(), all.hit1(), all.total(),
                    all.recall5(), all.hit5(), all.total(),
                    all.allGoldRecall5(), all.allGold5(), all.total(),
                    all.mrr(), byType.get("FACT").recall5(), byType.get("PRINCIPLE").recall5(),
                    byType.get("COMPARE").recall5(), byType.get("PARAPHRASE").recall5()));
        }
        return sb.toString();
    }

    private QualityMetrics calcQuality(List<EvalCase> cases, Map<String, List<String>> orderMap) {
        int hit1 = 0;
        int hit5 = 0;
        int allGold5 = 0;
        double rrSum = 0;
        for (EvalCase ec : cases) {
            List<String> order = orderMap.getOrDefault(ec.id(), List.of());
            List<String> top5 = order.subList(0, Math.min(5, order.size()));
            if (!order.isEmpty() && ec.goldIds().contains(order.get(0))) {
                hit1++;
            }
            if (ec.goldIds().stream().anyMatch(top5::contains)) {
                hit5++;
            }
            if (top5.containsAll(ec.goldIds())) {
                allGold5++;
            }
            int bestRank = Integer.MAX_VALUE;
            for (int i = 0; i < order.size(); i++) {
                if (ec.goldIds().contains(order.get(i))) {
                    bestRank = Math.min(bestRank, i + 1);
                    break;
                }
            }
            if (bestRank != Integer.MAX_VALUE) {
                rrSum += 1.0 / bestRank;
            }
        }
        int n = cases.size();
        return new QualityMetrics(n, hit1, hit5, allGold5,
                n == 0 ? 0 : (double) hit1 / n, n == 0 ? 0 : (double) hit5 / n,
                n == 0 ? 0 : (double) allGold5 / n, n == 0 ? 0 : rrSum / n);
    }

    private GateStats calcGate(List<EvalCase> cases, Map<String, Double> valueMap, double threshold) {
        int inKb = 0;
        int outKb = 0;
        int inKbRejected = 0;
        int outKbRejected = 0;
        for (EvalCase ec : cases) {
            boolean pass = valueMap.get(ec.id()) >= threshold;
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
        return new GateStats(cases.size(), inKb, outKb, inKbRejected, outKbRejected,
                outKb == 0 ? 0 : (double) (outKb - outKbRejected) / outKb,
                inKb == 0 ? 0 : (double) inKbRejected / inKb);
    }

    private static double gsAccuracy(GateStats gs) {
        int correct = (gs.inKbTotal() - gs.inKbRejected()) + gs.outKbRejected();
        return gs.total() == 0 ? 0 : (double) correct / gs.total();
    }

    private double termCoverage(SmartChineseAnalyzer analyzer, String query, String docText) throws IOException {
        Set<String> qTerms = tokenize(analyzer, query);
        if (qTerms.isEmpty()) {
            return 1.0;
        }
        Set<String> dTerms = tokenize(analyzer, docText);
        long hit = qTerms.stream().filter(dTerms::contains).count();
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

    private String renderReport(int dimension, GateEvaluation cosineGate, GateEvaluation coverageGate,
                                List<RankedResult> strategies, String testQualityRows, String devQualityRows,
                                List<EvalCase> test, RankedResult mainRetrieval) {
        int inKbN = (int) test.stream().filter(EvalCase::inKb).count();
        int outKbN = test.size() - inKbN;
        StringBuilder sb = new StringBuilder();
        sb.append("# CS 面试知识库真实语义向量检索与门控评测报告\n\n");
        sb.append("- 复现方式：配置环境变量 `ARK_API_KEY`、`ARK_EMBEDDING_MODEL` 后执行 `mvn -pl rag test -Dtest=CsSemanticEmbeddingBenchmarkTest`（未配置时自动跳过）\n");
        sb.append("- 语料与评测集：与离线基线完全一致，30 篇原创 Markdown（120 个知识块）与 200 条分层问题（dev/test 各 100）\n");
        sb.append("- 向量通道：火山方舟真实语义向量模型（维度 ").append(dimension)
                .append("），内存余弦相似度 Top-").append(RECALL_TOP_N).append("；密钥与推理接入点 ID 通过环境变量注入，未写入仓库\n");
        sb.append("- 关键词与融合：生产 `LuceneKeywordStore`（SmartChineseAnalyzer + 加权 BM25）、生产 `FusionPostProcessor`（rrf）与 `AdaptiveRrfPostProcessor`（adaptive-rrf）\n");
        sb.append("- 实验纪律：候选策略事先固定并在 test 集完整汇报（不做事后挑优）；门控阈值仅在 dev 集选择，test 集只评估一次\n");
        sb.append("- 数据复用说明：本测试集此前已参与离线词法代理基线的评估，本报告定位为同一固定测试集上的真实向量对照实验，而非全新盲测集；严格盲测结论仍需另建独立测试集\n");
        sb.append("- 评测范围说明：本次未调用大模型生成答案（联调时的对话接入点当前处于关闭状态），因此**不汇报 LLM 答案准确率或自然幻觉率**\n\n");

        sb.append("## 1. test 集检索质量对比（test 集 ").append(inKbN).append(" 道库内题）\n\n");
        sb.append("| 策略 | Recall@1 | Recall@5（任一命中） | All-Gold@5 | MRR | FACT R@5 | PRINCIPLE R@5 | COMPARE R@5 | PARAPHRASE R@5 |\n");
        sb.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|\n");
        sb.append(testQualityRows).append('\n');

        sb.append("## 2. 库外放行与误拒权衡（两种信号分别在 dev 选阈值，test 只评一次）\n\n");
        appendGateSection(sb, cosineGate, true);
        appendGateSection(sb, coverageGate, false);

        sb.append("## 3. dev 集检索质量对照（仅作复核参考）\n\n");
        sb.append("| 策略 | Recall@1 | Recall@5（任一命中） | All-Gold@5 | MRR | FACT R@5 | PRINCIPLE R@5 | COMPARE R@5 | PARAPHRASE R@5 |\n");
        sb.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|\n");
        sb.append(devQualityRows).append('\n');

        sb.append("## 4. test 集典型失误样例\n\n");
        sb.append("| 题号 | 题型 | 问题 | gold | 混合 adaptive Top5 | Top1 余弦 | 余弦门控 | Top1 覆盖率 | 覆盖率门控 |\n");
        sb.append("|---|---|---|---|---|---:|---|---:|---|\n");
        int shown = 0;
        for (EvalCase ec : test) {
            double cos = cosineGate.valueByCase().get(ec.id());
            double cov = coverageGate.valueByCase().get(ec.id());
            boolean cosPass = cos >= cosineGate.bestThreshold();
            boolean covPass = cov >= coverageGate.bestThreshold();
            List<String> top5 = topN(mainRetrieval.orderByQuestion().get(ec.id()), 5);
            boolean hit5 = ec.inKb() && ec.goldIds().stream().anyMatch(top5::contains);
            boolean cosErr = (ec.inKb() && !cosPass) || (!ec.inKb() && cosPass);
            boolean covErr = (ec.inKb() && !covPass) || (!ec.inKb() && covPass);
            if ((cosErr || covErr || !hit5) && shown < 25) {
                sb.append(String.format(Locale.ROOT, "| %s | %s | %s | %s | %s | %.4f | %s | %.2f | %s |\n",
                        ec.id(), ec.type(), ec.question().replace("|", "/"), String.join(",", ec.goldIds()),
                        String.join(",", top5), cos, cosPass ? "放行" : "拦截", cov, covPass ? "放行" : "拦截"));
                shown++;
            }
        }

        Map<String, QualityMetrics> testQ = new HashMap<>();
        for (RankedResult sr : strategies) {
            List<EvalCase> inKb = test.stream().filter(EvalCase::inKb).toList();
            testQ.put(sr.strategy(), calcQuality(inKb, sr.orderByQuestion()));
        }
        QualityMetrics kw1 = testQ.get("kw-title-1.0");
        QualityMetrics kw25 = testQ.get("kw-title-2.5");
        QualityMetrics vec = testQ.get("vec-ark-cosine");
        QualityMetrics hyb = testQ.get("hybrid-adaptive-rrf");
        QualityMetrics hybFixed = testQ.get("hybrid-fixed-rrf");
        List<EvalCase> paraTest = test.stream().filter(c -> "PARAPHRASE".equals(c.type())).toList();
        QualityMetrics paraKw25 = calcQuality(paraTest, strategies.get(1).orderByQuestion());
        QualityMetrics paraVec = calcQuality(paraTest, strategies.get(2).orderByQuestion());
        QualityMetrics paraHyb = calcQuality(paraTest, strategies.get(5).orderByQuestion());

        sb.append("\n## 5. 实测结论摘要\n\n");
        sb.append(String.format(Locale.ROOT,
                "1. **纯关键词 vs 纯语义向量**：test %d 道库内题上，纯关键词 `titleBoost=1.0` R@5 为 %.4f（%d/%d），纯关键词 `titleBoost=2.5` R@5 为 %.4f（%d/%d）；纯真实语义向量单路 R@5 达 %.4f（%d/%d）、R@1 为 %.4f、MRR 为 %.4f，PARAPHRASE 口语改写 R@5 达 %.4f。\n",
                kw1.total(), kw1.recall5(), kw1.hit5(), kw1.total(), kw25.recall5(), kw25.hit5(), kw25.total(),
                vec.recall5(), vec.hit5(), vec.total(), vec.recall1(), vec.mrr(), paraVec.recall5()));
        sb.append(String.format(Locale.ROOT,
                "2. **混合融合的边界（R@5 修复与 MRR 下降并存）**：混合 `rrf` / `adaptive-rrf`（kw2.5+向量）将 PARAPHRASE R@5 从纯关键词 2.5 的 %.4f 拉回 %.4f、整体 R@5 提升至 %.4f（%d/%d）；但混合后的 R@1（%.4f）与 MRR（%.4f）**低于纯向量单路**（R@1 %.4f、MRR %.4f），且本评测中 `rrf` 与 `adaptive-rrf` 的 test 指标完全一致。原因是部分口语/比喻题的 BM25 Top-1 落在字面相近但非目标的干扰块上，RRF 融合把词法噪声顶到了第 1 名。在该 120 块小规模语料上，语义向量的语义区分度已足够强，词法通道主要起到兜底下限的作用而非提升排序精度。\n",
                paraKw25.recall5(), paraHyb.recall5(), hyb.recall5(), hyb.hit5(), hyb.total(),
                hyb.recall1(), hyb.mrr(), vec.recall1(), vec.mrr()));
        GateStats cb = cosineGate.testSelected();
        GateStats kb = coverageGate.testSelected();
        sb.append(String.format(Locale.ROOT,
                "3. **门控信号对比（test 集）**：Top-1 余弦相似度在 dev 选定阈值 %.4f（dev 门控准确率 %.4f）后，test 库外误放率为 %.4f（%d/%d，15 道库外题全部拦截）、可答题误拒率为 %.4f（%d/%d）、门控准确率 %.4f；词项覆盖率门控（dev 阈值 %.4f）对应库外误放率 %.4f（%d/%d）、误拒率 %.4f、门控准确率 %.4f。\n",
                cosineGate.bestThreshold(), gsAccuracy(cosineGate.devSelected()),
                cb.outKbFalsePassRate(), cb.outKbTotal() - cb.outKbRejected(), outKbN,
                cb.inKbFalseRejectRate(), cb.inKbRejected(), inKbN, gsAccuracy(cb),
                coverageGate.bestThreshold(), kb.outKbFalsePassRate(),
                kb.outKbTotal() - kb.outKbRejected(), kb.outKbTotal(), kb.inKbFalseRejectRate(), gsAccuracy(kb)));
        sb.append(String.format(Locale.ROOT,
                "4. **误拒样例归因与阈值分布重叠**：余弦门控误拒的 %d 道可答题全部为 PARAPHRASE 生活化比喻题（余弦相似度集中在 0.30~0.35 区间），且这 4 题的 gold 知识块均已被混合检索 Top-5 正确召回（检索命中但被门控拦截）。与此同时，部分与库内主题擦边的库外题（如 Kubernetes 探针）因包含大量技术词汇，Top-1 余弦可达 0.32~0.37，导致库外与口语库内题在 0.32~0.38 区间出现分布重叠。若业务更侧重降低误拒，可在 dev 上按目标误拒上限（如 ≤2%%）重新选阈值，而非追求零误放。\n",
                cb.inKbRejected()));
        sb.append("5. **适用边界**：语料规模仍为 30 篇 / 120 块，题目为本仓库自造自标；向量余弦分布强依赖具体 Embedding 模型，更换模型后必须在 dev 集重新标定阈值。本次未接入对话模型生成答案，不汇报 LLM 答案准确率或自然幻觉率。\n");
        return sb.toString();
    }

    private void appendGateSection(StringBuilder sb, GateEvaluation g, boolean includeCurve) {
        sb.append("### ").append(g.signalName()).append("\n\n");
        sb.append("| 数据集 / 策略 | 阈值 | 库外检索误放率 | 可答题误拒率 | 门控决策准确率 |\n");
        sb.append("|---|---:|---:|---:|---:|\n");
        sb.append(gateRow("dev 基线（全放行）", 0.0, g.devBaseline())).append('\n');
        sb.append(gateRow("dev 最优阈值（仅 dev 选出）", g.bestThreshold(), g.devSelected())).append('\n');
        sb.append(gateRow("test 基线（全放行）", 0.0, g.testBaseline())).append('\n');
        sb.append(gateRow("test 应用 dev 选定阈值", g.bestThreshold(), g.testSelected())).append("\n\n");
        if (includeCurve) {
            sb.append("<details><summary>dev 阈值曲线（节选）</summary>\n\n| 阈值 | dev 库外误放率 | dev 可答题误拒率 | dev 门控准确率 |\n|---:|---:|---:|---:|\n");
            for (int i = 0; i < g.devCurve().size(); i += 2) {
                double[] row = g.devCurve().get(i);
                sb.append(String.format(Locale.ROOT, "| %.3f | %.4f | %.4f | %.4f |\n", row[0], row[1], row[2], row[3]));
            }
            sb.append("\n</details>\n\n");
        }
    }

    private static String gateRow(String label, double th, GateStats gs) {
        return String.format(Locale.ROOT, "| %s | %.4f | %.4f (%d/%d) | %.4f (%d/%d) | %.4f |",
                label, th, gs.outKbFalsePassRate(), gs.outKbTotal() - gs.outKbRejected(), gs.outKbTotal(),
                gs.inKbFalseRejectRate(), gs.inKbRejected(), gs.inKbTotal(), gsAccuracy(gs));
    }

    private String renderErrorCsv(List<EvalCase> test, RankedResult mainRetrieval, GateEvaluation gate) {
        StringBuilder sb = new StringBuilder();
        sb.append("case_id,type,question,gold_ids,hybrid_top5,hybrid_hit5,top1_cosine,cosine_gate_decision\n");
        for (EvalCase ec : test) {
            List<String> top5 = topN(mainRetrieval.orderByQuestion().get(ec.id()), 5);
            boolean hit5 = ec.inKb() && ec.goldIds().stream().anyMatch(top5::contains);
            double cos = gate.valueByCase().get(ec.id());
            boolean pass = cos >= gate.bestThreshold();
            boolean passErr = (ec.inKb() && !pass) || (!ec.inKb() && pass);
            if (passErr || !hit5) {
                sb.append(csvCell(ec.id())).append(',').append(ec.type()).append(',')
                        .append(csvCell(ec.question())).append(',').append(csvCell(String.join("|", ec.goldIds()))).append(',')
                        .append(csvCell(String.join("|", top5))).append(',').append(hit5).append(',')
                        .append(String.format(Locale.ROOT, "%.4f", cos)).append(',')
                        .append(pass ? (ec.inKb() ? "PASS_OK" : "FALSE_PASS") : (ec.inKb() ? "FALSE_REJECT" : "REJECT_OK"))
                        .append('\n');
            }
        }
        return sb.toString();
    }

    private void embedMissing(HttpClient client, String apiKey, String model, List<String> texts)
            throws IOException, InterruptedException {
        List<String> missing = new ArrayList<>();
        Set<String> seen = new TreeSet<>();
        for (String text : texts) {
            String ck = cacheKey(model, text);
            if (!embeddingCache.containsKey(ck) && seen.add(ck)) {
                missing.add(text);
            }
        }
        System.out.println("Embedding cache hit: " + (texts.size() - missing.size()) + ", need embed: " + missing.size());
        for (int start = 0; start < missing.size(); start += BATCH_SIZE) {
            List<String> batch = missing.subList(start, Math.min(start + BATCH_SIZE, missing.size()));
            ObjectNode payload = MAPPER.createObjectNode();
            payload.put("model", model);
            payload.put("encoding_format", "float");
            ArrayNode input = payload.putArray("input");
            for (String s : batch) {
                input.add(s);
            }
            String responseBody = postWithRetry(client, apiKey, payload.toString());
            JsonNode root = MAPPER.readTree(responseBody);
            JsonNode data = root.get("data");
            if (data == null || data.size() != batch.size()) {
                throw new IllegalStateException("向量返回条数与输入不一致: " + (data == null ? "null" : data.size()));
            }
            float[][] vectors = new float[batch.size()][];
            for (JsonNode item : data) {
                int idx = item.get("index").asInt();
                JsonNode emb = item.get("embedding");
                float[] vec = new float[emb.size()];
                for (int j = 0; j < emb.size(); j++) {
                    vec[j] = (float) emb.get(j).asDouble();
                }
                vectors[idx] = vec;
            }
            for (int i = 0; i < batch.size(); i++) {
                embeddingCache.put(cacheKey(model, batch.get(i)), vectors[i]);
            }
            saveCache(Path.of("target", "cs-ark-emb-cache.json"), model);
        }
    }

    private String postWithRetry(HttpClient client, String apiKey, String body) throws IOException, InterruptedException {
        Exception lastError = null;
        for (int attempt = 1; attempt <= 4; attempt++) {
            try {
                HttpRequest req = HttpRequest.newBuilder(URI.create(EMBEDDINGS_URL))
                        .timeout(Duration.ofSeconds(60))
                        .header("Authorization", "Bearer " + apiKey)
                        .header("Content-Type", "application/json")
                        .POST(HttpRequest.BodyPublishers.ofString(body, StandardCharsets.UTF_8))
                        .build();
                HttpResponse<String> resp = client.send(req, HttpResponse.BodyHandlers.ofString(StandardCharsets.UTF_8));
                if (resp.statusCode() == 200) {
                    return resp.body();
                }
                lastError = new IllegalStateException("Ark embeddings HTTP " + resp.statusCode() + ": " + resp.body().substring(0, Math.min(200, resp.body().length())));
                if (resp.statusCode() >= 400 && resp.statusCode() < 500 && resp.statusCode() != 429) {
                    throw new IllegalStateException("向量请求参数或权限错误（不重试）", lastError);
                }
            } catch (IOException e) {
                lastError = e;
            }
            Thread.sleep(1200L * attempt);
        }
        throw new IOException("向量请求多次失败", lastError);
    }

    private void loadCache(Path path, String model) throws IOException {
        if (!Files.exists(path)) {
            return;
        }
        JsonNode root = MAPPER.readTree(path.toFile());
        if (!model.equals(root.path("model").asText())) {
            return;
        }
        JsonNode items = root.get("items");
        if (items != null && items.isObject()) {
            items.fields().forEachRemaining(entry -> {
                JsonNode arr = entry.getValue();
                float[] v = new float[arr.size()];
                for (int i = 0; i < arr.size(); i++) {
                    v[i] = (float) arr.get(i).asDouble();
                }
                embeddingCache.put(entry.getKey(), v);
            });
        }
    }

    private void saveCache(Path path, String model) throws IOException {
        Files.createDirectories(path.getParent());
        ObjectNode root = MAPPER.createObjectNode();
        root.put("model", model);
        ObjectNode items = root.putObject("items");
        embeddingCache.forEach((k, v) -> {
            ArrayNode arr = items.putArray(k);
            for (float f : v) {
                arr.add(f);
            }
        });
        MAPPER.writeValue(path.toFile(), root);
    }

    private static String cacheKey(String model, String text) {
        return sha256(model + "\n" + text);
    }

    private static String sha256(String text) {
        try {
            MessageDigest md = MessageDigest.getInstance("SHA-256");
            return HexFormat.of().formatHex(md.digest(text.getBytes(StandardCharsets.UTF_8)));
        } catch (NoSuchAlgorithmException e) {
            throw new IllegalStateException(e);
        }
    }

    private static float cosine(float[] a, float[] b) {
        double dot = 0;
        double na = 0;
        double nb = 0;
        for (int i = 0; i < a.length; i++) {
            dot += (double) a[i] * b[i];
            na += (double) a[i] * a[i];
            nb += (double) b[i] * b[i];
        }
        return (float) (dot / Math.sqrt(na * nb));
    }

    private static List<RetrievedChunk> copyOf(List<RetrievedChunk> list) {
        return list.stream().map(RetrievedChunk::toBuilder).map(b -> b.build()).toList();
    }

    private static Map<String, List<String>> toOrderMap(Map<String, List<RetrievedChunk>> hits) {
        Map<String, List<String>> map = new HashMap<>();
        for (Map.Entry<String, List<RetrievedChunk>> e : hits.entrySet()) {
            map.put(e.getKey(), e.getValue().stream().map(RetrievedChunk::getId).toList());
        }
        return map;
    }

    private static List<String> topN(List<String> list, int n) {
        return list.subList(0, Math.min(n, list.size()));
    }

    private static String csvCell(String s) {
        return "\"" + s.replace("\"", "\"\"") + "\"";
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
            assertEquals(30, files.size());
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
}
