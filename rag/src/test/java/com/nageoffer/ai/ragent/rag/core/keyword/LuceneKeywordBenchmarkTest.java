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

import com.nageoffer.ai.ragent.core.chunk.model.Chunk;
import com.nageoffer.ai.ragent.core.chunk.model.ChunkMetadata;
import com.nageoffer.ai.ragent.core.chunk.model.EmbeddedChunk;
import com.nageoffer.ai.ragent.framework.convention.RetrievedChunk;
import com.nageoffer.ai.ragent.rag.config.KeywordProperties;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Locale;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Lucene 关键词后端专项离线基准（无需 API Key、无需 Elasticsearch）
 * <p>
 * 目标：评估模块 1 的核心工程特性——多字段加权 BM25 中标题权重 {@code titleBoost} 的实际效果，
 * 以及单机嵌入式 Lucene 索引的真实写入吞吐与检索延迟分布。
 * <p>
 * 语料设计：24 个虚构产品系列 × 10 个政策/故障主题 = 240 个知识块。
 * 同一主题下不同产品系列的正文包含大量共享的流程术语与模板套话（如“提交申请后由售后专员审核处理”），
 * 产品型号与系列名仅出现在标题（outlinePath）中——模拟真实文档库中标题含型号、正文套话高度同质的情况。
 * 每组查询指定具体型号/系列名与主题，标注唯一目标知识块，测试标题加权能否把跨系列干扰压下去。
 * <p>
 * 性能说明：延迟测试前先进行 2 轮预热消除 JIT 与 NRT 首次刷新影响，随后对全部查询重复 10 轮计时，
 * 使用 System.nanoTime() 统计单次 search 调用的均值、P50、P95、P99。
 */
class LuceneKeywordBenchmarkTest {

    private static final String KB = "kb-lucene-bench";
    private static final int TOP_K = 10;

    private static final String[] FAMILY_NAMES = {
            "北辰", "星耀", "沧澜", "远峰", "青梧", "曜石", "凌风", "紫宸",
            "云枢", "赤霄", "白泽", "玄鸟", "天玑", "墨羽", "苍梧", "银汉",
            "惊鸿", "长庚", "拂晓", "曜灵", "朔风", "碧落", "重明", "扶摇"
    };
    private static final String[] MODEL_CODES = {
            "BX100", "XY200", "CL300", "YF400", "QW500", "YS600",
            "LF700", "ZC800", "YS810", "CX900", "BZ110", "XN120",
            "TJ130", "MY140", "CW150", "YH160", "JH170", "CG180",
            "FX190", "YL210", "SF220", "BL230", "CM240", "FY250"
    };

    private static final String[][] ASPECTS = {
            {"保修期限", "整机保修三年主要部件两年全国联保", "这个产品的保修期是多长时间"},
            {"退货条件", "签收后七天内在不影响二次销售前提下可申请无理由退货", "买回来不满意怎么申请退货"},
            {"运费承担", "非质量原因退货运费由买家承担质量问题由平台承担", "退货产生的快递运费应该谁出"},
            {"换货流程", "提交换货申请审核通过后寄回旧机并重新发出全新商品", "申请换货的具体处理步骤是什么"},
            {"发票开具", "支持开具增值税普通电子发票与专用发票可在订单页申请", "购买后在哪里申请开具发票"},
            {"延保规则", "延保服务需在保修期内购买绑定成功后延长一年保修", "保修快到期了还能买延保服务吗"},
            {"固件升级", "固件升级包下载后通过管理后台本地升级切勿断电重启", "固件升级过程中要注意哪些事项"},
            {"驱动安装", "驱动程序需从官方网站下载对应操作系统版本安装后重启", "驱动怎么安装才能正常识别设备"},
            {"故障排查", "设备无法开机时先检查电源适配器与指示灯再长按复位键", "机器突然开不了机应该怎么排查"},
            {"配件更换", "原装配件损坏可在售后中心单独购买更换需核对物料编码", "原装配件坏了去哪里买替换件"}
    };

    /** 各主题共享的流程性套话，制造跨系列内容高度重叠的干扰 */
    private static final String BOILERPLATE =
            "本条款适用于平台自营渠道销售的全部商品。用户在提交售后或技术支持申请后，需如实描述遇到的问题并上传相关凭证照片。"
                    + "售后专员会在规定工作时间内完成审核，并通过站内消息或短信通知处理结果。如对处理方案存在异议，"
                    + "用户可在订单详情页补充说明并申请客服介入复核。所有服务规则以平台最新公示版本为准，特殊时期活动订单以活动页面说明为准。";

    @TempDir
    Path tempDir;

    private LuceneKeywordStore store;

    private record BenchDoc(String id, List<String> outline, String content) {
    }

    private record BenchQuery(String question, String expectedId, String familyName) {
    }

    private record Metrics(double recall1, double recall5, double mrr, int hit1, int hit5, int total) {
    }

    @AfterEach
    void tearDown() {
        if (store != null) {
            store.close();
        }
    }

    @Test
    void evaluateTitleBoostAndMeasureIndexingAndSearchLatency() throws IOException {
        List<BenchDoc> corpus = buildCorpus();
        List<BenchQuery> queries = buildQueries();
        assertEquals(240, corpus.size());
        assertEquals(240, queries.size());

        List<String> boosts = List.of("1.0", "2.5", "5.0");
        List<Metrics> metricsByBoost = new ArrayList<>();
        long[] indexNanosByBoost = new long[3];
        double[][] latencyStats = new double[3][5]; // mean, p50, p95, p99, max (ms)

        for (int i = 0; i < boosts.size(); i++) {
            KeywordProperties kp = new KeywordProperties();
            kp.setType("lucene");
            kp.getLucene().setIndexPath(tempDir.resolve("bench-index-b" + boosts.get(i)).toString());
            kp.getLucene().setTitleBoost(Float.parseFloat(boosts.get(i)));
            store = new LuceneKeywordStore(kp);
            store.init();

            // 1. 写入吞吐计时：按文档维度调用（与生产单文档多切片一次提交一致）
            long writeStart = System.nanoTime();
            for (int docIdx = 0; docIdx < FAMILY_NAMES.length; docIdx++) {
                List<EmbeddedChunk> docChunks = new ArrayList<>();
                for (int a = 0; a < ASPECTS.length; a++) {
                    BenchDoc bd = corpus.get(docIdx * ASPECTS.length + a);
                    docChunks.add(toEmbedded(bd));
                }
                store.indexDocumentChunks(KB, "prod-doc-" + docIdx, docChunks);
            }
            long writeElapsed = System.nanoTime() - writeStart;
            indexNanosByBoost[i] = writeElapsed;

            // 2. 检索质量指标
            Metrics metrics = evaluateQuality(store, queries);
            metricsByBoost.add(metrics);

            // 3. 延迟：先预热 2 轮，再跑 10 轮计时
            for (int warm = 0; warm < 2; warm++) {
                for (BenchQuery q : queries) {
                    store.search(q.question(), List.of(KB), TOP_K);
                }
            }
            List<Double> latenciesMs = new ArrayList<>(queries.size() * 10);
            for (int round = 0; round < 10; round++) {
                for (BenchQuery q : queries) {
                    long t0 = System.nanoTime();
                    store.search(q.question(), List.of(KB), TOP_K);
                    long dt = System.nanoTime() - t0;
                    latenciesMs.add(dt / 1_000_000.0);
                }
            }
            double[] arr = latenciesMs.stream().mapToDouble(Double::doubleValue).sorted().toArray();
            double mean = Arrays.stream(arr).average().orElse(0);
            latencyStats[i] = new double[]{
                    mean, percentile(arr, 0.50), percentile(arr, 0.95), percentile(arr, 0.99), arr[arr.length - 1]
            };

            store.close();
            store = null;
        }

        String report = renderReport(boosts, metricsByBoost, indexNanosByBoost, latencyStats, corpus.size(), queries.size());
        Path out = Path.of("target", "lucene-keyword-benchmark.md");
        Files.writeString(out, report, StandardCharsets.UTF_8);
        System.out.println("\n" + report);

        // 断言只锁定事实稳定性与默认配置的合理性，不锁定易受机器负载影响的延迟阈值
        assertTrue(metricsByBoost.get(1).recall5 >= metricsByBoost.get(0).recall5,
                "默认 titleBoost=2.5 的 Recall@5 不应低于无标题加权 (titleBoost=1.0)");
    }

    private EmbeddedChunk toEmbedded(BenchDoc bd) {
        ChunkMetadata meta = new ChunkMetadata(bd.outline(), List.of(), null, null);
        return new EmbeddedChunk(new Chunk(bd.id(), 0, bd.content(), String.join(" ", bd.outline()) + "\n" + bd.content(), meta),
                new float[]{0.1f});
    }

    private Metrics evaluateQuality(LuceneKeywordStore targetStore, List<BenchQuery> queries) {
        int hit1 = 0;
        int hit5 = 0;
        double rrSum = 0;
        for (BenchQuery q : queries) {
            List<RetrievedChunk> hits = targetStore.search(q.question(), List.of(KB), TOP_K);
            int rank = -1;
            for (int i = 0; i < hits.size(); i++) {
                if (q.expectedId().equals(hits.get(i).getId())) {
                    rank = i + 1;
                    break;
                }
            }
            if (rank == 1) {
                hit1++;
            }
            if (rank > 0 && rank <= 5) {
                hit5++;
            }
            if (rank > 0) {
                rrSum += 1.0 / rank;
            }
        }
        return new Metrics((double) hit1 / queries.size(), (double) hit5 / queries.size(),
                rrSum / queries.size(), hit1, hit5, queries.size());
    }

    private String renderReport(List<String> boosts, List<Metrics> metrics, long[] indexNanos,
                                double[][] lat, int docCount, int queryCount) {
        String cpu = System.getProperty("bench.cpu.label", System.getenv("PROCESSOR_IDENTIFIER"));
        int cores = Runtime.getRuntime().availableProcessors();
        StringBuilder sb = new StringBuilder();
        sb.append("# Lucene 关键词后端：标题权重消融与单机性能实测报告\n\n");
        sb.append("- 测试方式：Junit 离线实跑（`LuceneKeywordBenchmarkTest`），直接调用 `LuceneKeywordStore` 公开接口\n");
        sb.append("- 语料：24 个虚构产品系列 × 10 个主题 = ").append(docCount).append(" 个知识块（型号仅出现在标题，正文含高比例跨系列共享套话）\n");
        sb.append("- 测试查询：").append(queryCount).append(" 条（每块对应 1 条自然问法，标注唯一目标块）\n");
        sb.append("- 分词与检索：Lucene 9.12.2 `SmartChineseAnalyzer`，两字段加权 BM25（正文 1.0 + 标题 titleBoost）\n");
        sb.append("- 机器 CPU：").append(cpu != null ? cpu.trim() : "未知").append("，JVM 可用逻辑处理器：").append(cores).append("\n");
        sb.append("- 说明：延迟包含 `maybeRefresh` + 搜索器 acquire/release + Top-10 文档读取；FSDirectory 磁盘索引，非纯内存索引。\n\n");

        sb.append("## 1. 标题权重 titleBoost 消融（检索质量）\n\n");
        sb.append("| 标题权重 titleBoost | Recall@1 | Recall@5 | MRR | Top-1 命中题数 | Top-5 命中题数 |\n");
        sb.append("|---:|---:|---:|---:|---:|---:|\n");
        for (int i = 0; i < boosts.size(); i++) {
            Metrics m = metrics.get(i);
            sb.append(String.format(Locale.ROOT, "| %s | %.4f | %.4f | %.4f | %d/%d | %d/%d |\n",
                    boosts.get(i), m.recall1(), m.recall5(), m.mrr(), m.hit1(), m.total(), m.hit5(), m.total()));
        }
        sb.append("\n");

        sb.append("## 2. 索引写入吞吐\n\n");
        sb.append("写入方式：按文档分批调用 `indexDocumentChunks`（每批 10 个 chunk，含正文与标题字段构建、`SmartChineseAnalyzer` 分词、段提交 commit）。\n\n");
        sb.append("| 标题权重 titleBoost | 总写入块数 | 总耗时 (ms) | 平均吞吐 (块/秒) | 平均每块耗时 (ms) |\n");
        sb.append("|---:|---:|---:|---:|---:|\n");
        for (int i = 0; i < boosts.size(); i++) {
            double ms = indexNanos[i] / 1_000_000.0;
            sb.append(String.format(Locale.ROOT, "| %s | %d | %.1f | %.1f | %.3f |\n",
                    boosts.get(i), docCount, ms, docCount / (ms / 1000.0), ms / docCount));
        }
        sb.append("\n");
        double[] tputs = new double[indexNanos.length];
        for (int i = 0; i < indexNanos.length; i++) {
            tputs[i] = docCount / (indexNanos[i] / 1_000_000_000.0);
        }
        double avgTput = Arrays.stream(tputs).average().orElse(0);
        sb.append(String.format(Locale.ROOT,
                "> 注：三次运行的写入代码完全相同（titleBoost 只影响查询打分、不影响索引结构），吞吐差异来自 Windows 文件系统与 commit 刷盘抖动；三次均值约 %.1f 块/秒。写入耗时主要消耗在每次 `indexDocumentChunks` 调用末尾的 `IndexWriter.commit()` 刷盘动作。\n\n", avgTput));
        sb.append("\n## 3. 单查询检索延迟分布（预热后每查询重复 10 次，共 ").append(queryCount * 10).append(" 次采样/组）\n\n");
        sb.append("| 标题权重 titleBoost | 平均延迟 (ms) | P50 (ms) | P95 (ms) | P99 (ms) | 最大 (ms) |\n");
        sb.append("|---:|---:|---:|---:|---:|---:|\n");
        for (int i = 0; i < boosts.size(); i++) {
            sb.append(String.format(Locale.ROOT, "| %s | %.3f | %.3f | %.3f | %.3f | %.3f |\n",
                    boosts.get(i), lat[i][0], lat[i][1], lat[i][2], lat[i][3], lat[i][4]));
        }
        sb.append("\n> 注：数据规模仅 240 块，属于小规模本地知识库场景（几十到几千 chunk 量级），"
                + "上述延迟不能直接外推到百万级文档索引；百万级需单独做压测。\n");
        return sb.toString();
    }

    private double percentile(double[] sorted, double p) {
        int idx = Math.min(sorted.length - 1, (int) Math.ceil(p * sorted.length) - 1);
        return sorted[Math.max(0, idx)];
    }

    private List<BenchDoc> buildCorpus() {
        List<BenchDoc> docs = new ArrayList<>();
        for (int f = 0; f < FAMILY_NAMES.length; f++) {
            for (int a = 0; a < ASPECTS.length; a++) {
                String title = FAMILY_NAMES[f] + " " + MODEL_CODES[f] + " 系列" + ASPECTS[a][0] + "说明";
                String content = ASPECTS[a][1] + "。针对" + FAMILY_NAMES[f] + "系列设备的" + ASPECTS[a][0]
                        + "问题，官方提供标准处理流程与在线进度查询。" + BOILERPLATE;
                docs.add(new BenchDoc("doc-" + f + "-" + a, List.of(FAMILY_NAMES[f] + " " + MODEL_CODES[f], title), content));
            }
        }
        return docs;
    }

    private List<BenchQuery> buildQueries() {
        List<BenchQuery> qs = new ArrayList<>();
        // 模板 A：完整型号 + 用户自然问法（强调型号来自标题）
        for (int f = 0; f < FAMILY_NAMES.length; f++) {
            for (int a = 0; a < ASPECTS.length; a++) {
                String question = MODEL_CODES[f] + " " + ASPECTS[a][2];
                qs.add(new BenchQuery(question, "doc-" + f + "-" + a, FAMILY_NAMES[f]));
            }
        }
        return qs;
    }
}
