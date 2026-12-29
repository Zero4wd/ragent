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
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Adaptive-RRF 离线消融对比基准实验（120 个中文知识块，100 条标注问题，无需 API Key）
 * <p>
 * 语料模拟真实知识库中的同系列近似干扰（同品牌不同型号参数表、相似售后条款、同族错误码），
 * 两组问题分别为 50 条精确型号/错误码查询（EXACT）与 50 条自然语言症状/规则查询（NATURAL），
 * 每条人工标注唯一目标块。
 * <p>
 * 通道说明：关键词通道使用真实的 {@link LuceneKeywordStore}（BM25 + 标题加权）；
 * 向量通道在无 API Key 条件下以字符 2-gram TF-IDF 余弦相似度作为离线代理（仍属词法相似度，
 * 不代表真实语义 Embedding 上限，后续接入真实向量模型可直接复用本测试框架替换）。
 */
class AdaptiveRrfOfflineBenchmarkTest {

    private static final String KB = "kb-bench";
    private static final int RECALL_TOP_N = 15;

    @TempDir
    Path tempDir;

    private LuceneKeywordStore store;

    private record Doc(String id, List<String> outline, String content) {
    }

    private record QueryCase(String group, String question, String expectedId) {
    }

    private record Metrics(double recall5, double mrr, int hit5Count, int total) {
    }

    @Test
    void compareClassicRrfAndAdaptiveRrfOnOfflineCorpus() throws IOException {
        List<Doc> corpus = corpus();
        List<QueryCase> cases = queries();
        assertEquals(120, corpus.size());
        assertEquals(100, cases.size());

        KeywordProperties kp = new KeywordProperties();
        kp.setType("lucene");
        kp.getLucene().setIndexPath(tempDir.resolve("bench-index").toString());
        kp.getLucene().setTitleBoost(2.5f);
        store = new LuceneKeywordStore(kp);
        store.init();
        store.indexDocumentChunks(KB, "doc-bench", corpus.stream()
                .map(d -> new EmbeddedChunk(
                        new Chunk(d.id(), 0, d.content(), String.join(" ", d.outline) + " " + d.content(),
                                new ChunkMetadata(d.outline, List.of(), null, null)),
                        new float[]{0.1f}))
                .toList());

        TfidfCharChannel vectorProxy = new TfidfCharChannel(corpus);

        SearchChannelProperties classicProps = new SearchChannelProperties();
        classicProps.getFusion().setStrategy("rrf");
        FusionPostProcessor classicRrf = new FusionPostProcessor(classicProps);

        SearchChannelProperties adaptiveProps = new SearchChannelProperties();
        adaptiveProps.getFusion().setStrategy("adaptive-rrf");
        AdaptiveRrfPostProcessor adaptiveRrf = new AdaptiveRrfPostProcessor(adaptiveProps);
        QueryProfileAnalyzer analyzer = new QueryProfileAnalyzer();

        Map<String, List<String>> classicRank = new HashMap<>();
        Map<String, List<String>> adaptiveRank = new HashMap<>();
        Map<String, List<String>> kwRank = new HashMap<>();
        Map<String, List<String>> vecRank = new HashMap<>();
        Map<String, Double> alphaByQuestion = new HashMap<>();

        for (QueryCase qc : cases) {
            List<RetrievedChunk> kwHits = store.search(qc.question(), List.of(KB), RECALL_TOP_N);
            List<RetrievedChunk> vecHits = vectorProxy.search(qc.question(), RECALL_TOP_N);
            List<SearchChannelResult> results = List.of(
                    SearchChannelResult.builder().channelType(SearchChannelType.VECTOR).channelName("vector-proxy").chunks(vecHits).build(),
                    SearchChannelResult.builder().channelType(SearchChannelType.KEYWORD).channelName("lucene-bm25f").chunks(kwHits).build()
            );
            List<RetrievedChunk> merged = new ArrayList<>(vecHits);
            for (RetrievedChunk kc : kwHits) {
                if (merged.stream().noneMatch(m -> m.getId().equals(kc.getId()))) {
                    merged.add(kc);
                }
            }
            SearchContext ctx = SearchContext.builder()
                    .question(qc.question())
                    .budget(new RetrievalBudget(20, 40, 10))
                    .build();

            kwRank.put(qc.question(), kwHits.stream().map(RetrievedChunk::getId).toList());
            vecRank.put(qc.question(), vecHits.stream().map(RetrievedChunk::getId).toList());
            classicRank.put(qc.question(), classicRrf.process(copyOf(merged), results, ctx).stream().map(RetrievedChunk::getId).toList());
            adaptiveRank.put(qc.question(), adaptiveRrf.process(copyOf(merged), results, ctx).stream().map(RetrievedChunk::getId).toList());
            alphaByQuestion.put(qc.question(), analyzer.analyze(qc.question(), adaptiveProps.getFusion().getAdaptive()).keywordShare());
        }

        List<QueryCase> exactCases = cases.stream().filter(q -> q.group().equals("EXACT")).toList();
        List<QueryCase> naturalCases = cases.stream().filter(q -> q.group().equals("NATURAL")).toList();

        Metrics kwAll = eval(cases, kwRank);
        Metrics vecAll = eval(cases, vecRank);
        Metrics cAll = eval(cases, classicRank);
        Metrics aAll = eval(cases, adaptiveRank);
        Metrics cEx = eval(exactCases, classicRank);
        Metrics aEx = eval(exactCases, adaptiveRank);
        Metrics cSe = eval(naturalCases, classicRank);
        Metrics aSe = eval(naturalCases, adaptiveRank);

        double meanAlphaExact = exactCases.stream().mapToDouble(q -> alphaByQuestion.get(q.question())).average().orElse(0);
        double meanAlphaNatural = naturalCases.stream().mapToDouble(q -> alphaByQuestion.get(q.question())).average().orElse(0);

        String report = buildMarkdownReport(kwAll, vecAll, cAll, aAll, cEx, aEx, cSe, aSe,
                meanAlphaExact, meanAlphaNatural, cases, classicRank, adaptiveRank, alphaByQuestion);
        Path out = Path.of("target", "adaptive-rrf-benchmark.md");
        Files.writeString(out, report, StandardCharsets.UTF_8);

        System.out.println("\n================ ADAPTIVE-RRF BENCHMARK ================");
        System.out.printf("All Recall@5:    classic=%.4f  adaptive=%.4f%n", cAll.recall5(), aAll.recall5());
        System.out.printf("All MRR:         classic=%.4f  adaptive=%.4f%n", cAll.mrr(), aAll.mrr());
        System.out.printf("Exact MRR:       classic=%.4f  adaptive=%.4f%n", cEx.mrr(), aEx.mrr());
        System.out.printf("Natural MRR:     classic=%.4f  adaptive=%.4f%n", cSe.mrr(), aSe.mrr());
        System.out.printf("Mean alpha:      EXACT=%.3f  NATURAL=%.3f%n", meanAlphaExact, meanAlphaNatural);
        System.out.println("Report: " + out.toAbsolutePath());
        System.out.println("======================================================\n");

        assertTrue(meanAlphaExact > meanAlphaNatural + 0.15,
                "精确查询组的平均关键词份额应显著高于自然语言组");
    }

    @AfterEach
    void tearDown() {
        if (store != null) {
            store.close();
        }
    }

    private Metrics eval(List<QueryCase> group, Map<String, List<String>> rankedMap) {
        int hits = 0;
        double rrSum = 0;
        for (QueryCase qc : group) {
            List<String> order = rankedMap.get(qc.question());
            int idx = order.indexOf(qc.expectedId());
            if (idx >= 0 && idx < 5) {
                hits++;
            }
            if (idx >= 0) {
                rrSum += 1.0 / (idx + 1);
            }
        }
        return new Metrics(group.isEmpty() ? 0 : (double) hits / group.size(),
                group.isEmpty() ? 0 : rrSum / group.size(), hits, group.size());
    }

    private List<RetrievedChunk> copyOf(List<RetrievedChunk> list) {
        return list.stream().map(c -> c.toBuilder().build()).toList();
    }

    private String buildMarkdownReport(Metrics kwAll, Metrics vecAll,
                                       Metrics cAll, Metrics aAll,
                                       Metrics cEx, Metrics aEx,
                                       Metrics cSe, Metrics aSe,
                                       double meanAlphaExact, double meanAlphaNatural,
                                       List<QueryCase> cases,
                                       Map<String, List<String>> classicMap,
                                       Map<String, List<String>> adaptiveMap,
                                       Map<String, Double> alphaMap) {
        StringBuilder sb = new StringBuilder();
        sb.append("# Adaptive-RRF 离线消融对比报告\n\n");
        sb.append("- 语料规模：120 个中文知识块（含同系列型号近似段落、相似售后条款等真实干扰）\n");
        sb.append("- 标注问题：100 条（50 条精确型号/错误码 EXACT + 50 条自然语言描述 NATURAL），每条人工标注唯一目标块\n");
        sb.append("- 关键词通道：Lucene 9.12.2（SmartChineseAnalyzer，titleBoost=2.5），召回 Top15\n");
        sb.append("- 向量代理通道：字符 2-gram TF-IDF 余弦相似度（零 API Key 离线代理，非真实语义 Embedding），召回 Top15\n");
        sb.append("- 融合参数：rrf-k=20，base channel-weights vector=1.0 / keyword=1.0，candidateLimit=40\n\n");
        sb.append("## 核心指标对比\n\n");
        sb.append("| 实验组 | Recall@5 | MRR |\n|---|---:|---:|\n");
        sb.append(row("纯关键词 BM25F（Lucene 单路）", kwAll, false));
        sb.append(row("纯向量代理 TF-IDF（单路离线参考）", vecAll, false));
        sb.append(row("原版固定权重 RRF（全量 100 条）", cAll, false));
        sb.append(row("自适应 adaptive-rrf（全量 100 条）", aAll, true));
        sb.append(row("原版固定权重 RRF — 精确组（50 条）", cEx, false));
        sb.append(row("自适应 adaptive-rrf — 精确组（50 条）", aEx, true));
        sb.append(row("原版固定权重 RRF — 自然语言组（50 条）", cSe, false));
        sb.append(row("自适应 adaptive-rrf — 自然语言组（50 条）", aSe, true));
        sb.append(String.format("%n查询画像平均关键词份额 alpha：EXACT 组 = %.3f，NATURAL 组 = %.3f。%n%n", meanAlphaExact, meanAlphaNatural));

        sb.append("## 名次发生变化的问题明细\n\n");
        sb.append("| 分组 | 查询问题 | alpha | 原版 RRF 名次 | Adaptive-RRF 名次 |\n|---|---|---:|---:|---:|\n");
        for (QueryCase qc : cases) {
            int r1 = classicMap.get(qc.question()).indexOf(qc.expectedId()) + 1;
            int r2 = adaptiveMap.get(qc.question()).indexOf(qc.expectedId()) + 1;
            if (r1 != r2) {
                sb.append(String.format("| %s | %s | %.2f | %s | %s |%n",
                        qc.group(), qc.question(), alphaMap.get(qc.question()),
                        r1 == 0 ? "未召回" : String.valueOf(r1), r2 == 0 ? "未召回" : String.valueOf(r2)));
            }
        }
        return sb.toString();
    }

    private String row(String label, Metrics m, boolean bold) {
        String fmt = String.format("%.4f (%d/%d)", m.recall5(), m.hit5Count(), m.total());
        String mrr = String.format("%.4f", m.mrr());
        return bold ? String.format("| **%s** | **%s** | **%s** |%n", label, fmt, mrr)
                : String.format("| %s | %s | %s |%n", label, fmt, mrr);
    }

    /** 简易字符 2-gram TF-IDF 余弦通道（纯本地计算，作为离线向量通道代理） */
    private static final class TfidfCharChannel {
        private final List<Doc> docs;
        private final List<Map<String, Double>> docVectors = new ArrayList<>();
        private final Map<String, Double> idf = new HashMap<>();

        TfidfCharChannel(List<Doc> docs) {
            this.docs = docs;
            List<Map<String, Integer>> tfs = new ArrayList<>();
            Map<String, Integer> df = new HashMap<>();
            for (Doc d : docs) {
                Map<String, Integer> tf = ngrams(d.outline() + " " + d.content());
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
                Doc d = docs.get(i);
                all.add(RetrievedChunk.builder()
                        .id(d.id()).text(d.content()).collectionName(KB)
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
            double dot = 0, na = 0, nb = 0;
            for (double v : a.values()) {
                na += v * v;
            }
            for (double v : b.values()) {
                nb += v * v;
            }
            for (Map.Entry<String, Double> e : a.entrySet()) {
                Double bv = b.get(e.getKey());
                if (bv != null) {
                    dot += e.getValue() * bv;
                }
            }
            return na == 0 || nb == 0 ? 0 : dot / (Math.sqrt(na) * Math.sqrt(nb));
        }
    }

    private void add(List<Doc> list, String id, String parent, String leaf, String content) {
        list.add(new Doc(id, List.of(parent, leaf), content));
    }

    private List<Doc> corpus() {
        List<Doc> list = new ArrayList<>();

        // 1. 手机系列（15 机型 × 2 方面 = 30 块）
        Object[][] phones = {
                {"X200", "天玑9400", "6.67英寸1.5K直屏", "5800mAh", "90W", "5000万像素主摄"},
                {"X200 Pro", "天玑9400", "6.78英寸2K微曲屏", "6000mAh", "90W有线与30W无线", "2亿像素潜望长焦"},
                {"X200 Pro mini", "天玑9400", "6.31英寸小直屏", "5700mAh", "90W有线", "5000万像素三摄"},
                {"X200 Ultra", "骁龙8至尊版", "6.82英寸2K等深微曲屏", "6000mAh", "90W有线与40W无线", "35mm人文主摄与2亿长焦"},
                {"Mate 70", "麒麟9010", "6.7英寸直屏", "5300mAh", "66W有线", "5000万像素超光变主摄"},
                {"Mate 70 Pro", "麒麟9020", "6.9英寸等深四微曲屏", "5500mAh", "100W有线与80W无线", "红枫原色影像系统"},
                {"Mate 70 Pro+", "麒麟9020", "6.9英寸高亮钛边框曲屏", "5700mAh", "100W有线", "红枫原色四摄组合"},
                {"Pura 70", "麒麟9000S1", "6.6英寸直屏", "4900mAh", "66W有线", "超聚光伸缩主摄"},
                {"Pura 70 Ultra", "麒麟9010", "6.8英寸微曲屏", "5200mAh", "100W有线与80W无线", "一英寸伸缩主摄"},
                {"iPhone 16", "A18", "6.1英寸60Hz OLED屏", "3561mAh", "20W有线与MagSafe磁吸", "4800万像素融合式双摄"},
                {"iPhone 16 Plus", "A18", "6.7英寸60Hz OLED大屏", "4674mAh", "25W有线与MagSafe磁吸", "4800万像素双摄"},
                {"iPhone 16 Pro", "A18 Pro", "6.3英寸120Hz ProMotion屏", "3582mAh", "27W有线与MagSafe磁吸", "5倍光学变焦四重反射棱镜"},
                {"iPhone 16 Pro Max", "A18 Pro", "6.9英寸120Hz大屏", "4685mAh", "30W有线与MagSafe磁吸", "双4800万像素旗舰三摄"},
                {"Find X8", "天玑9400", "6.59英寸1.5K直屏", "5630mAh", "80W有线与50W无线", "哈苏人像三摄"},
                {"Find X8 Pro", "天玑9400", "6.78英寸四等深微曲屏", "5910mAh", "80W有线与50W无线", "双潜望长焦哈苏联名"}
        };
        for (int i = 0; i < phones.length; i++) {
            String m = (String) phones[i][0];
            add(list, "phone-perf-" + i, "手机规格书", m + " 屏幕与性能",
                    m + " 搭载" + phones[i][1] + "处理器，配备" + phones[i][2] + "显示屏，日常多任务与大型游戏运行流畅。");
            add(list, "phone-batt-" + i, "手机规格书", m + " 续航与影像",
                    m + " 内置" + phones[i][3] + "电池，支持" + phones[i][4] + "充电方案，后置" + phones[i][5] + "。");
        }

        // 2. 显卡系列（5 型号 × 2 方面 = 10 块）
        Object[][] gpus = {
                {"RTX 4060", "115W", "8GB GDDR6", "128bit", "DLSS 3 帧生成"},
                {"RTX 4060 Ti", "165W", "16GB GDDR6", "128bit", "DLSS 3 与 AV1 双编码器"},
                {"RTX 4070 SUPER", "220W", "12GB GDDR6X", "192bit", "DLSS 3.5 光线重构"},
                {"RTX 4070 Ti SUPER", "285W", "16GB GDDR6X", "256bit", "DLSS 3.5 与第三代光追核心"},
                {"RTX 4080 SUPER", "320W", "16GB GDDR6X", "256bit", "DLSS 3.5 全景光追"}
        };
        for (int i = 0; i < gpus.length; i++) {
            String m = (String) gpus[i][0];
            add(list, "gpu-mem-" + i, "显卡规格", m + " 显存规格",
                    m + " 配备" + gpus[i][2] + "显存，显存位宽为" + gpus[i][3] + "，支持" + gpus[i][4] + "技术。");
            add(list, "gpu-power-" + i, "显卡规格", m + " 供电与散热",
                    m + " 整卡功耗（TGP）为" + gpus[i][1] + "，采用双风扇或三风扇散热模组，建议使用 650W 以上金牌电源。");
        }

        // 3. 笔记本（5 机型 × 2 = 10 块）与鼠标（4 型号 × 2 = 8 块）
        Object[][] laptops = {
                {"ThinkPad X1 Carbon 2025", "1.08kg", "2个雷电4与2个USB-A接口"},
                {"ThinkPad X1 Nano", "0.97kg", "2个雷电4接口且需转接扩展坞"},
                {"MateBook X Pro 2024", "980g", "2个雷电4接口与140W超级快充"},
                {"MateBook 14 2024", "1.31kg", "USB-C接口与65W便携充电器"},
                {"ROG 枪神 8", "2.5kg", "双雷电接口与2.5G有线网口"}
        };
        for (int i = 0; i < laptops.length; i++) {
            String m = (String) laptops[i][0];
            add(list, "nb-weight-" + i, "笔记本参数", m + " 便携重量",
                    m + " 机身重量为" + laptops[i][1] + "，采用金属机身工艺，适合商务差旅随身携带。");
            add(list, "nb-port-" + i, "笔记本参数", m + " 接口扩展",
                    m + " 接口配置包含" + laptops[i][2] + "，外接投影仪时需确认接口协议兼容性。");
        }
        Object[][] mice = {
                {"GPW1", "HERO 25K 传感器，最高 DPI 25600，重量约 80g", "支持 Lightspeed 无线连接与 5 个可编程按键"},
                {"GPW2", "HERO2 传感器，最高 DPI 32000，重量约 63g", "取消右侧侧键改为纯右手对称轻量化结构"},
                {"GPW3", "HERO2 增强版传感器，最高 DPI 44000，支持 8000Hz 回报率", "升级光学微动开关并支持 USB-C 伞绳线"},
                {"MX Master 3S", "Darkfield 8000 DPI 传感器，支持 MagSpeed 电磁滚轮", "支持三设备蓝牙切换与 Logi Flow 跨屏复制"}
        };
        for (int i = 0; i < mice.length; i++) {
            String m = (String) mice[i][0];
            add(list, "mouse-sensor-" + i, "鼠标参数", m + " 传感器", m + " 核心参数为" + mice[i][1] + "。");
            add(list, "mouse-feature-" + i, "鼠标参数", m + " 连接与按键", m + " 功能特性：" + mice[i][2] + "。");
        }

        // 4. 错误码（20 块）
        Object[][] errors = {
                {"0x80070070", "目标磁盘可用空间不足导致安装或解压失败，需清理系统盘临时文件或扩展分区"},
                {"0xC1900101", "第三方驱动程序不兼容引发升级回滚，建议卸载安全管家类软件及外设驱动后重试"},
                {"0x800F081F", "系统组件存储损坏或离线源文件缺失，可通过 DISM 指定 install.wim 源路径修复"},
                {"0x8024402F", "系统更新客户端无法连接更新服务器，需检查代理设置与网络防火墙规则"},
                {"0x800706BA", "RPC 服务器不可用导致远程调用中断，检查 RPCSS 服务状态与 135 端口连通性"},
                {"0x80004005", "未指定的通用系统错误码，常见于共享文件夹权限不足或注册表策略受限"},
                {"ERR_CONNECTION_RESET", "TCP 连接被对端或中间网络设备重置，排查代理客户端、防火墙拦截与服务端口监听"},
                {"ERR_CONNECTION_TIMED_OUT", "请求在超时时间内未收到目标服务器任何响应，检查网络路由、服务器带宽与公网可达性"},
                {"ERR_SSL_PROTOCOL_ERROR", "客户端与服务器 SSL/TLS 握手协议版本或加密套件协商失败，需升级浏览器或检查服务端证书协议配置"},
                {"ERR_CERT_AUTHORITY_INVALID", "网站证书签发机构不受系统信任，常见于自签名证书未导入受信根证书库或企业代理抓包证书未授权"},
                {"HTTP 401", "请求缺少有效的身份认证凭证或令牌已过期，需在请求头携带正确 Authorization Token"},
                {"HTTP 403", "服务器理解请求但拒绝执行，通常是账号权限不足、IP 黑名单或防盗链规则触发"},
                {"HTTP 404", "请求的目标资源路径在服务器上不存在，检查路由映射与静态文件部署目录是否正确"},
                {"HTTP 502", "网关或反向代理收到上游服务器无效响应，优先查看后端进程是否崩溃退出及 upstream 端口配置"},
                {"HTTP 503", "服务当前不可用，通常由后端实例过载、连接池耗尽或滚动发布期间无健康实例导致"},
                {"HTTP 504", "网关等待上游服务响应超时，排查数据库慢查询、下游接口阻塞与代理 read timeout 配置"},
                {"OutOfMemoryError", "JVM 堆内存空间耗尽无法分配新对象，通过 -Xmx 调大堆上限并结合堆转储分析大对象泄漏"},
                {"StackOverflowError", "线程调用栈深度超限，多由递归方法缺少终止条件或无限循环调用引起，需检查代码递归出口"},
                {"No space left on device", "Linux 磁盘块或 inode 编号耗尽导致无法写入新文件，使用 df -h 与 df -i 分别检查定位"},
                {"DNS_PROBE_FINISHED_NXDOMAIN", "浏览器提示域名解析失败或 DNS 地址找不到，需检查域名是否过期、本机 DNS 服务器配置或 hosts 文件映射"}
        };
        for (int i = 0; i < errors.length; i++) {
            add(list, "err-" + i, "故障排查手册", "错误码 " + errors[i][0],
                    "故障码 " + errors[i][0] + " 官方处理说明：" + errors[i][1] + "。");
        }

        // 5. 售后政策条款（22 块，保持政策词高频重叠）
        Object[][] policies = {
                {"七天无理由基础时效", "签收次日起七日内可申请无理由退货，超期系统将关闭无理由退货申请入口。"},
                {"激活与拆封限制", "手机、平板等数码产品保持未激活且原包装附件齐全方可无理由退货，已激活设备不适用该权益。"},
                {"性能故障换货期", "已激活手机自签收起 15 日内经品牌官方检测存在非人为性能故障的，可申请免费换货。"},
                {"非质量问题退货运费", "非质量问题退货产生的寄回运费需由买家承担，若商品含运费险可按保险规则获得部分理赔。"},
                {"质量问题运费报销", "因质量问题退货产生的来回运费由平台承担，买家先行垫付后上传快递面单凭证申请报销，单笔上限 25 元。"},
                {"耳机贴身类目限制", "入耳式耳机、智能手环等贴身佩戴类目出于卫生考虑，一次性密封包装拆封后不支持七天无理由退货。"},
                {"屏幕坏点三包标准", "根据国家三包规定，液晶屏幕亮点或暗点超过 3 个且位于屏幕中央显示区域时符合免费换屏条件。"},
                {"屏幕亮线保修", "显示屏出现非外力挤压导致的贯穿性亮线或黑线，经售后检测确认非人为后可在整机保修期内免费更换总成。"},
                {"电池健康度质保", "电池享有一年官方质保，保修期内电池健康度自然衰减低于 80% 且排除人为损坏可申请免费换电池。"},
                {"进液与私拆免责", "因液体浸入、跌落摔坏或私自拆机维修造成的故障不在免费保修范围内，需付费维修并承担材料费。"},
                {"电子发票抬头修改", "电子发票抬头或税号填写有误时，可在订单完成后 30 天内申请换开一次，原发票由系统红冲作废。"},
                {"纸质专票换开", "增值税专用发票一经开出不予随意退换，仅在企业名称或纳税人识别号开具错误且未抵扣认证时可申请红字信息表换开。"},
                {"以旧换新补贴上限", "以旧换新活动根据旧机回收估值阶梯发放额外补贴券，单笔订单最高补贴金额为 1200 元。"},
                {"以旧换新回款时间", "旧机寄出并经质检中心确认成色与估价一致后，回收款将在 24 小时内原路退回原支付账户。"},
                {"退货退款到账时效", "仓库签收退回商品并完成验收入库后，退款将在 1 至 3 个工作日内按原支付路径退回，银行卡处理可能略有延迟。"},
                {"价保申请周期", "自营商品签收后 7 天内若商品页面价格下调，可申请价格保护退还差价，秒杀与政府补贴订单不参与价保。"},
                {"赠品退回要求", "参与满赠活动订单办理退货时须将赠品一并退回，若赠品已拆封使用将按商品页面标价从退款金额中扣除。"},
                {"换货寄出时效", "换货订单在售后审核通过并收到寄回商品后，仓库将在 3 个工作日内发出全新替换商品并更新物流单号。"},
                {"维修周期承诺", "官方售后检测维修标准时效为签收故障机后 5 个工作日内完成，如遇主板缺料等特殊情况客服将提前电话沟通。"},
                {"外包装破损争议", "签收时外包装严重破损但内件完好的情况，快递员未当场验视签字后提出的外观破损索赔需平台介入核实。"},
                {"保修起始日期认定", "保修期优先按发票开具日期起算；无法提供有效发票的，按机身序列号 SN 对应的出厂日期顺延 90 天起算。"},
                {"海外版保修限制", "非中国大陆地区销售的海外版本设备不享受全国联保，仅支持购买渠道指定的店铺保修服务。"}
        };
        for (int i = 0; i < policies.length; i++) {
            add(list, "pol-" + (i + 1), "售后保修政策", (String) policies[i][0], (String) policies[i][1]);
        }

        // 6. 通用技术知识（20 块）：30+10+18+20+22 = 100，加 20 = 120 块
        Object[][] general = {
                {"WiFi 6", "WiFi 6 路由器支持双频段并发，OFDMA 正交频分多址技术可显著降低多终端高密度接入时的网络时延。"},
                {"蓝牙协议", "蓝牙 5.3 标准优化了低功耗广播过滤机制，相比早期蓝牙 4.2 在复杂无线环境下抗同频干扰表现更好。"},
                {"Type-C 快充", "支持百瓦以上 PD 快充的 USB-C 线缆内部必须内置 E-Marker 识别芯片用于功率档位协商。"},
                {"NVMe 固态", "NVMe 协议固态硬盘基于 PCIe 通道传输，新盘分区格式化后需确保分区起始扇区对齐以避免写入放大。"},
                {"显示器色域", "显示器色域标注需区分覆盖率和容积比，专业图像处理应重点参考 sRGB 或 DCI-P3 实际覆盖率。"},
                {"机械键盘轴体", "线性机械轴没有段落触发确认感，键程顺滑适合游戏连击；茶轴等段落轴则在按下中段提供轻微反馈阻力。"},
                {"CPU 风冷散热", "CPU 散热器热管数量与鳍片面积决定解热功耗上限，解锁高功耗处理器建议搭配双塔六热管风冷或 240 水冷。"},
                {"内存 XMP", "内存条标称高频通常依赖主板 BIOS 开启 XMP 或 EXPO 配置文件，默认 JEDEC 频率往往远低于商家宣传值。"},
                {"U 盘启动盘", "制作 Windows 官方启动 U 盘推荐使用微软官方 Media Creation Tool，第三方工具写入需注意 UEFI 引导格式。"},
                {"数据备份", "重要业务数据建议执行 3-2-1 备份策略，即三份副本、两种不同存储介质、一份异地离线保存。"},
                {"Docker 镜像", "Docker 多阶段构建通过将编译环境留在前一阶段、仅拷贝产物到运行时基础镜像，可大幅缩减最终镜像体积。"},
                {"Redis 持久化", "Redis 同时开启 AOF 与 RDB 时优先加载 AOF 文件恢复数据，因为 AOF 记录的指令序列通常比快照更完整。"},
                {"Redis 过期策略", "Redis 采用惰性删除与定期随机抽样删除相结合处理过期键，避免集中删除大量键造成主线程阻塞。"},
                {"MySQL 索引", "联合索引遵循最左前缀匹配原则，跳过最左列直接使用右侧列查询将无法充分利用 B+ 树索引有序性。"},
                {"线程池参数", "Java 线程池核心线程数与最大线程数需结合任务类型设定，CPU 密集型任务建议接近物理核心数而非盲目拉大。"},
                {"Maven 依赖冲突", "Maven 出现 NoSuchMethodError 运行期报错多为依赖传递引入了同一构件不同版本，可通过 dependency:tree 排查仲裁。"},
                {"Git 分支合并", "Git rebase 通过重写提交基线使提交历史呈线性，但公共共享分支不建议对已推送提交执行强制变基操作。"},
                {"HTTPS 原理", "HTTPS 握手阶段客户端使用 CA 公钥验证服务器证书真实性，并协商出会话对称密钥用于后续业务数据加密传输。"},
                {"JVM 垃圾回收", "G1 收集器将堆划分为多个大小相等的 Region 区域，优先回收收益最高（垃圾比例最大）的区域集合以控制停顿时间。"},
                {"Linux 文件权限", "Linux 中 chmod 755 表示所有者拥有读写执行权限，同组与其他用户拥有读和执行权限，常用于脚本目录授权。"}
        };
        for (int i = 0; i < general.length; i++) {
            add(list, "gen-" + i, "通用技术百科", (String) general[i][0], (String) general[i][1]);
        }
        return list;
    }

    private List<QueryCase> queries() {
        List<QueryCase> q = new ArrayList<>();

        // 50 条精确型号 / 错误码查询（EXACT）
        String[][] exact = {
                {"X200 标准版屏幕是几英寸的", "phone-perf-0"},
                {"X200 Pro 后置长焦是多少像素", "phone-batt-1"},
                {"X200 Pro mini 电池容量多大", "phone-batt-2"},
                {"X200 Ultra 处理器型号是什么", "phone-perf-3"},
                {"Mate 70 有线充电功率多少瓦", "phone-batt-4"},
                {"Mate 70 Pro 电池容量多少毫安时", "phone-batt-5"},
                {"Mate 70 Pro+ 边框是什么材质", "phone-perf-6"},
                {"Pura 70 Ultra 主摄是一英寸吗", "phone-batt-8"},
                {"iPhone 16 屏幕刷新率是多少", "phone-perf-9"},
                {"iPhone 16 Plus 电池容量多少", "phone-batt-10"},
                {"iPhone 16 Pro 光学变焦几倍", "phone-batt-11"},
                {"iPhone 16 Pro Max 屏幕尺寸多大", "phone-perf-12"},
                {"Find X8 电池容量多少毫安", "phone-batt-13"},
                {"Find X8 Pro 屏幕形态是直屏还是曲屏", "phone-perf-14"},
                {"RTX 4060 显存容量多大", "gpu-mem-0"},
                {"RTX 4060 Ti 16GB 功耗多少瓦", "gpu-power-1"},
                {"RTX 4070 SUPER 显存位宽", "gpu-mem-2"},
                {"RTX 4070 Ti SUPER 整卡功耗", "gpu-power-3"},
                {"RTX 4080 SUPER 显存规格是多少", "gpu-mem-4"},
                {"ThinkPad X1 Carbon 2025 有哪些雷电接口", "nb-port-0"},
                {"ThinkPad X1 Nano 整机重量多少", "nb-weight-1"},
                {"MateBook X Pro 2024 超级快充功率", "nb-port-2"},
                {"MateBook 14 2024 机身重量", "nb-weight-3"},
                {"ROG 枪神 8 有没有 2.5G 网口", "nb-port-4"},
                {"GPW2 最高 DPI 多少", "mouse-sensor-1"},
                {"GPW3 回报率最高支持多少", "mouse-sensor-2"},
                {"GPW1 鼠标重量多少克", "mouse-sensor-0"},
                {"MX Master 3S 电磁滚轮叫什么", "mouse-sensor-3"},
                {"0x80070070 报错怎么处理", "err-0"},
                {"0xC1900101 升级回滚原因", "err-1"},
                {"0x800F081F 组件存储损坏怎么修", "err-2"},
                {"0x8024402F 无法连接更新服务器", "err-3"},
                {"0x800706BA RPC 服务器不可用", "err-4"},
                {"ERR_CONNECTION_RESET 怎么排查", "err-6"},
                {"ERR_CONNECTION_TIMED_OUT 连接超时", "err-7"},
                {"ERR_SSL_PROTOCOL_ERROR 握手失败", "err-8"},
                {"ERR_CERT_AUTHORITY_INVALID 证书不受信任", "err-9"},
                {"HTTP 401 未授权状态码原因", "err-10"},
                {"HTTP 404 页面资源不存在怎么处理", "err-12"},
                {"HTTP 502 上游服务器无效响应", "err-13"},
                {"HTTP 503 服务不可用怎么处理", "err-14"},
                {"HTTP 504 网关等待超时", "err-15"},
                {"OutOfMemoryError 堆内存溢出参数", "err-16"},
                {"StackOverflowError 递归栈溢出", "err-17"},
                {"No space left on device inode 检查命令", "err-18"},
                {"X200 Pro 屏幕参数是多少", "phone-perf-1"},
                {"Mate 70 Pro 红枫原色影像", "phone-batt-5"},
                {"iPhone 16 Pro 屏幕支持 120Hz 吗", "phone-perf-11"},
                {"GPW3 传感器最高 DPI 参数", "mouse-sensor-2"},
                {"RTX 4060 Ti 显存位宽参数", "gpu-mem-1"}
        };
        for (String[] e : exact) {
            q.add(new QueryCase("EXACT", e[0], e[1]));
        }

        // 50 条自然语言症状/政策描述查询（NATURAL，不含字母+数字型号锚点）
        String[][] natural = {
                {"手机激活用过了还能享受七天无理由退货吗", "pol-2"},
                {"买回来的入耳式耳机拆开塑封了不想要了能退吗", "pol-6"},
                {"因为手机本身质量问题退货我垫付的运费找谁报销", "pol-5"},
                {"不是质量原因单纯不想要了寄回去的快递费谁出", "pol-4"},
                {"屏幕正中间发现了好几个亮点符合免费换屏标准吗", "pol-7"},
                {"显示器屏幕中间出现了一条竖黑线能保修换总成吗", "pol-8"},
                {"笔记本电池没用到一年就很不耐用健康度低能换吗", "pol-9"},
                {"手机不小心掉水里泡了还能走免费保修吗", "pol-10"},
                {"电子发票抬头公司名称填错了想换一张新的", "pol-11"},
                {"公司报销的增值税专用发票开错名字了怎么办", "pol-12"},
                {"参加以旧换新活动最多能额外拿到多少补贴", "pol-13"},
                {"旧手机寄走质检通过以后钱多久打到我账上", "pol-14"},
                {"退货寄回仓库签收后我的货款几天能退回来", "pol-15"},
                {"刚买的自营商品没过几天降价了怎么申请退差价", "pol-16"},
                {"退货的时候满赠的小礼品已经用过了要扣钱吗", "pol-17"},
                {"售后换货申请通过以后大概几天能发新机器过来", "pol-18"},
                {"手机送去官方售后维修一般要几个工作日能修好", "pol-19"},
                {"快递外包装破了里面东西完好要赔偿怎么处理", "pol-20"},
                {"发票找不到了的话手机的保修期从什么时候开始算", "pol-21"},
                {"买的海外版本手机在国内售后网点给保修吗", "pol-22"},
                {"手机已经激活用了半个月发现性能故障想换机行不行", "pol-3"},
                {"七天无理由退货过了期限之后还能不能申请", "pol-1"},
                {"安装电脑系统的时候提示目标磁盘空间不够怎么办", "err-0"},
                {"升级电脑系统老是失败回滚怀疑是安全软件驱动冲突", "err-1"},
                {"修复系统组件源文件缺失可以用什么命令挂载镜像修复", "err-2"},
                {"电脑更新补丁连不上服务器是不是代理防火墙拦了", "err-3"},
                {"远程调用提示远程过程调用服务连不上检查哪个端口", "err-4"},
                {"共享文件夹访问提示权限不足报错一般是啥原因", "err-5"},
                {"浏览器打开网页提示连接被重置跟代理有没有关系", "err-6"},
                {"网页一直转圈最后提示连接超时怎么查服务器网络", "err-7"},
                {"网站加密握手失败浏览器打不开提示协议错误怎么办", "err-8"},
                {"浏览器提示证书颁发机构不受信任自签名怎么解决", "err-9"},
                {"接口请求提示没有携带有效的身份令牌过期了咋办", "err-10"},
                {"服务器拒绝访问账号权限不够或者进了黑名单是什么状态", "err-11"},
                {"接口地址明明写了却提示目标资源不存在要检查路由吗", "err-12"},
                {"网关提示从后端收到了无效响应是不是应用进程挂了", "err-13"},
                {"服务过载或者连接池耗尽对外会返回什么不可用状态", "err-14"},
                {"网关等后端接口响应太久超时了是不是数据库慢查询导致", "err-15"},
                {"Java 程序运行一段时间堆内存被大对象占满怎么排查", "err-16"},
                {"方法不停调用自己最后把线程调用栈撑爆了是什么异常", "err-17"},
                {"Linux 磁盘明明还有剩余空间却写不进去文件是索引节点满了", "err-18"},
                {"无线网连的设备一多就特别卡延迟高是什么协议技术优化了", "gen-0"},
                {"蓝牙耳机在复杂环境下容易受到同频干扰换什么协议标准好", "gen-1"},
                {"想用快充线跑满大功率充电需要线材里带什么专用芯片", "gen-2"},
                {"新固态硬盘分区不对齐会不会影响写入性能和寿命", "gen-3"},
                {"修图买显示器看色域应该关注实际覆盖率还是容积比", "gen-4"},
                {"打字和游戏想要顺滑没有段落阻力的机械轴是哪种手感", "gen-5"},
                {"电脑处理器发热功耗高风冷散热器热管怎么选", "gen-6"},
                {"买的高频内存条装上只有默认低频率要在主板里开什么", "gen-7"},
                {"提交代码推送前把分支历史整理成一条直线要注意什么风险", "gen-16"}
        };
        for (String[] n : natural) {
            q.add(new QueryCase("NATURAL", n[0], n[1]));
        }
        return q;
    }
}
