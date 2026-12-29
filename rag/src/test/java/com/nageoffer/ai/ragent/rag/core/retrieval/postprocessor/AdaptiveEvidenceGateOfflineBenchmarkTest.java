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
import com.nageoffer.ai.ragent.rag.config.RAGConfigProperties;
import com.nageoffer.ai.ragent.rag.config.SearchChannelProperties;
import com.nageoffer.ai.ragent.rag.core.keyword.LuceneKeywordStore;
import com.nageoffer.ai.ragent.rag.core.retrieval.channel.SearchContext;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * 三级约束覆盖度门控（AdaptiveEvidenceGate）离线消融基准（无需 API Key、无需精排模型）
 * <p>
 * 模拟无精排服务可用（rerankScore 全为 null）时的真实检索链路：
 * 问题 -> LuceneKeywordStore（BM25F + 标题加权）召回 Top-8 -> 各门控策略决策。
 * <p>
 * 语料为 66 篇电商售后/保修/物流/会员政策条款，测试集 180 条标注问题，分为四类：
 * <ul>
 *   <li>ANSWERABLE（45 条）：库内条款可直接回答（含证据明确覆盖否定前提的样本），理想动作为 PASS</li>
 *   <li>UNRELATED（45 条）：库外问题（部分含领域共现词以触发非空召回），理想动作为 REJECT</li>
 *   <li>NEGATION_GAP（45 条）：问题带否定前提，但库内条款未说明该否定前提下的规则，理想动作为 CLARIFY</li>
 *   <li>ANCHOR_GAP（45 条）：问题指定库内未收录的具体型号/数字规格锚点，理想动作为 CLARIFY</li>
 * </ul>
 * 对比三组策略（全部不依赖精排分）：
 * <ol>
 *   <li>LegacyGate：原版 EvidenceGatePostProcessor（无精排分时 100% 空转放行）</li>
 *   <li>ScoreOnlyGate：仅按实义词项覆盖率做 PASS/CLARIFY/REJECT 三级切分（约束覆盖率阈值置 0 的消融组）</li>
 *   <li>FullAdaptiveGate：完整的证据分 + 硬约束覆盖度三级门控</li>
 * </ol>
 */
class AdaptiveEvidenceGateOfflineBenchmarkTest {

    private static final String KB = "kb-gate-bench";
    private static final int TOP_K = 8;

    @TempDir
    Path tempDir;

    private LuceneKeywordStore store;

    private record Doc(String id, String title, String content) {
    }

    private record QueryCase(String category, String question) {
    }

    private enum Action {
        PASS,
        CLARIFY,
        REJECT
    }

    private static final class StrategyResult {
        final String name;
        final Map<String, int[]> confusion = new LinkedHashMap<>();
        final List<String> missDetails = new ArrayList<>();

        StrategyResult(String name) {
            this.name = name;
        }

        /** confusion: category -> [passCount, clarifyCount, rejectCount, total] */
        int count(String category, Action action) {
            int[] row = confusion.get(category);
            return switch (action) {
                case PASS -> row[0];
                case CLARIFY -> row[1];
                case REJECT -> row[2];
            };
        }

        int total(String category) {
            return confusion.get(category)[3];
        }

        double rate(String category, Action action) {
            return (double) count(category, action) / total(category);
        }

        /** 非答案类样本（UNRELATED + NEGATION_GAP + ANCHOR_GAP）被 PASS 放入生成上下文的比例 */
        double nonAnswerableLeakRate() {
            String[] nonAnswerable = {"UNRELATED", "NEGATION_GAP", "ANCHOR_GAP"};
            int leak = 0;
            int sum = 0;
            for (String c : nonAnswerable) {
                leak += count(c, Action.PASS);
                sum += total(c);
            }
            return (double) leak / sum;
        }

        /** 四类问题的宏平均决策准确率 */
        double macroAccuracy() {
            return (rate("ANSWERABLE", Action.PASS)
                    + rate("UNRELATED", Action.REJECT)
                    + rate("NEGATION_GAP", Action.CLARIFY)
                    + rate("ANCHOR_GAP", Action.CLARIFY)) / 4.0;
        }
    }

    @AfterEach
    void tearDown() {
        if (store != null) {
            store.close();
        }
    }

    @Test
    void compareLegacyScoreOnlyAndFullAdaptiveGateWithoutRerankScores() throws IOException {
        List<Doc> corpus = corpus();
        List<QueryCase> cases = queries();
        assertEquals(66, corpus.size());
        assertEquals(180, cases.size());

        KeywordProperties kp = new KeywordProperties();
        kp.setType("lucene");
        kp.getLucene().setIndexPath(tempDir.resolve("gate-bench-index").toString());
        store = new LuceneKeywordStore(kp);
        store.init();
        for (Doc d : corpus) {
            ChunkMetadata meta = new ChunkMetadata(List.of(d.title()), List.of(), null, null);
            store.indexDocumentChunks(KB, d.id(), List.of(new EmbeddedChunk(
                    new Chunk(d.id(), 0, d.content(), d.title() + "\n" + d.content(), meta),
                    new float[]{0.1f})));
        }

        // 原版 legacy 门控：minRerankScore=0.2，rerankEnabled=true（但候选均无 rerankScore）
        SearchChannelProperties legacyProps = new SearchChannelProperties();
        legacyProps.getEvidence().setMode("legacy");
        legacyProps.getEvidence().setMinRerankScore(0.2);
        RAGConfigProperties ragConfig = new RAGConfigProperties();
        ragConfig.setRerankEnabled(true);
        EvidenceGatePostProcessor legacyGate = new EvidenceGatePostProcessor(legacyProps, ragConfig);

        // 消融组：关闭约束覆盖维度（coverageThreshold=0），仅用词项覆盖分做三级切分
        SearchChannelProperties scoreOnlyProps = adaptiveProps();
        scoreOnlyProps.getEvidence().getAdaptive().setConstraintCoverageThreshold(0.0);
        AdaptiveEvidenceGatePostProcessor scoreOnlyGate =
                new AdaptiveEvidenceGatePostProcessor(scoreOnlyProps, new ConstraintCoverageAnalyzer());

        // 完整组：默认参数（pass=0.55, reject=0.25, coverage=1.0）
        AdaptiveEvidenceGatePostProcessor fullGate =
                new AdaptiveEvidenceGatePostProcessor(adaptiveProps(), new ConstraintCoverageAnalyzer());

        StrategyResult legacy = new StrategyResult("LegacyGate（原版，无精排空转）");
        StrategyResult scoreOnly = new StrategyResult("ScoreOnlyGate（去约束消融组）");
        StrategyResult full = new StrategyResult("FullAdaptiveGate（完整三级约束门控）");
        initConfusion(legacy);
        initConfusion(scoreOnly);
        initConfusion(full);

        // 模拟生产链路中 order=8 的 MetadataEnrichmentPostProcessor 补齐文档名（离线环境无 DB docName 解析器）
        Map<String, String> docNameById = new HashMap<>();
        for (Doc d : corpus) {
            docNameById.put(d.id(), d.title());
        }

        int nonEmpty = 0;
        for (QueryCase qc : cases) {
            List<RetrievedChunk> recalled = store.search(qc.question(), List.of(KB), TOP_K);
            for (RetrievedChunk chunk : recalled) {
                chunk.setDocName(docNameById.get(chunk.getDocId()));
            }
            if (!recalled.isEmpty()) {
                nonEmpty++;
            }
            legacy.confusion.get(qc.category())[3]++;
            scoreOnly.confusion.get(qc.category())[3]++;
            full.confusion.get(qc.category())[3]++;

            record(legacy, qc, actionOfLegacy(legacyGate, recalled, qc.question()));
            record(scoreOnly, qc, actionOfAdaptive(scoreOnlyGate, recalled, qc.question()));
            Action fullAction = actionOfAdaptive(fullGate, recalled, qc.question());
            record(full, qc, fullAction);
            String ideal = switch (qc.category()) {
                case "ANSWERABLE" -> "PASS";
                case "UNRELATED" -> "REJECT";
                default -> "CLARIFY";
            };
            if (!fullAction.name().equals(ideal) && full.missDetails.size() < 200) {
                ConstraintCoverageAnalyzer.ConstraintReport cr = new ConstraintCoverageAnalyzer()
                        .evaluateConstraints(qc.question(), recalled, 5);
                double lex = recalled.stream().mapToDouble(c -> new ConstraintCoverageAnalyzer().lexicalRelevance(qc.question(), c.getText())).max().orElse(0);
                full.missDetails.add(String.format("| %s | %s | %s | %.3f | %.2f | %s | 召回%d条，首条《%s》 |",
                        qc.category(), qc.question(), fullAction, lex, cr.coverage(), cr.uncoveredDisplays(), recalled.size(),
                        recalled.isEmpty() ? "-" : recalled.get(0).getDocName()));
            }

        }

        List<StrategyResult> all = List.of(legacy, scoreOnly, full);
        String report = renderMarkdown(corpus.size(), cases.size(), nonEmpty, all);
        Path out = Path.of("target", "adaptive-evidence-gate-benchmark.md");
        Files.writeString(out, report, StandardCharsets.UTF_8);
        System.out.println("\n" + report);

        // 底线断言：完整门控相比原版显著降低非答案样本泄漏，且宏平均准确率提升
        assertTrue(full.nonAnswerableLeakRate() < legacy.nonAnswerableLeakRate() - 0.4,
                "完整三级门控应大幅降低无精排场景下的无效证据泄漏率");
        assertTrue(full.macroAccuracy() > legacy.macroAccuracy() + 0.3,
                "完整三级门控宏平均准确率应显著高于原版空转放行");
    }

    private SearchChannelProperties adaptiveProps() {
        SearchChannelProperties props = new SearchChannelProperties();
        props.getEvidence().setMode("adaptive");
        return props;
    }

    private Action actionOfLegacy(EvidenceGatePostProcessor gate, List<RetrievedChunk> recalled, String question) {
        SearchContext ctx = SearchContext.builder().question(question).build();
        List<RetrievedChunk> out = gate.process(recalled, List.of(), ctx);
        return out.isEmpty() ? Action.REJECT : Action.PASS;
    }

    private Action actionOfAdaptive(AdaptiveEvidenceGatePostProcessor gate,
                                    List<RetrievedChunk> recalled,
                                    String question) {
        SearchContext ctx = SearchContext.builder().question(question).build();
        List<RetrievedChunk> out = gate.process(recalled, List.of(), ctx);
        if (!out.isEmpty()) {
            return Action.PASS;
        }
        return ctx.getClarificationHint() != null ? Action.CLARIFY : Action.REJECT;
    }

    private void initConfusion(StrategyResult result) {
        for (String c : List.of("ANSWERABLE", "UNRELATED", "NEGATION_GAP", "ANCHOR_GAP")) {
            result.confusion.put(c, new int[4]);
        }
    }

    private void record(StrategyResult result, QueryCase qc, Action action) {
        int idx = switch (action) {
            case PASS -> 0;
            case CLARIFY -> 1;
            case REJECT -> 2;
        };
        result.confusion.get(qc.category())[idx]++;
    }

    private String renderMarkdown(int docCount, int caseCount, int nonEmpty, List<StrategyResult> strategies) {
        StringBuilder sb = new StringBuilder();
        sb.append("# 三级约束覆盖度门控离线消融报告（无精排分场景）\n\n");
        sb.append("- 语料：").append(docCount).append(" 篇售后/保修/物流/会员政策条款；关键词检索：Lucene BM25F（SmartChineseAnalyzer + titleBoost=2.5）\n");
        sb.append("- 标注问题：").append(caseCount).append(" 条（ANSWERABLE / UNRELATED / NEGATION_GAP / ANCHOR_GAP 各 45 条）\n");
        sb.append("- 检索非空率：").append(nonEmpty).append("/").append(caseCount)
                .append(String.format("（%.1f%%）\n", 100.0 * nonEmpty / caseCount));
        sb.append("- 门控输入：真实 Lucene Top-8 召回结果，`rerankScore` 全部为 `null`（模拟未配置精排 API 或 noop 降级）\n\n");

        sb.append("## 1. 各策略详细混淆矩阵（行=样本类别，列=门控实际动作）\n\n");
        for (StrategyResult s : strategies) {
            sb.append("### ").append(s.name).append("\n\n");
            sb.append("| 样本类别（理想动作） | PASS 放行 | CLARIFY 澄清 | REJECT 拒答 | 该类理想动作命中率 |\n");
            sb.append("|---|---:|---:|---:|---:|\n");
            sb.append(row(s, "ANSWERABLE", "PASS"));
            sb.append(row(s, "UNRELATED", "REJECT"));
            sb.append(row(s, "NEGATION_GAP", "CLARIFY"));
            sb.append(row(s, "ANCHOR_GAP", "CLARIFY"));
            sb.append("\n");
        }

        sb.append("## 2. 核心横向对比指标\n\n");
        sb.append("| 策略 | 非答案样本误放率↓ | 库外噪声拒答率↑ | 否定前提冲突澄清率↑ | 型号锚点缺失澄清率↑ | 可答题放行率↑ | 宏平均准确率↑ |\n");
        sb.append("|---|---:|---:|---:|---:|---:|---:|\n");
        for (StrategyResult s : strategies) {
            sb.append(String.format("| %s | %.2f%% | %.2f%% | %.2f%% | %.2f%% | %.2f%% | **%.2f%%** |\n",
                    s.name,
                    s.nonAnswerableLeakRate() * 100,
                    s.rate("UNRELATED", Action.REJECT) * 100,
                    s.rate("NEGATION_GAP", Action.CLARIFY) * 100,
                    s.rate("ANCHOR_GAP", Action.CLARIFY) * 100,
                    s.rate("ANSWERABLE", Action.PASS) * 100,
                    s.macroAccuracy() * 100));
        }
        sb.append("\n## 3. 安全性补充指标\n\n");
        sb.append("| 策略 | 非答案样本拦截率（CLARIFY+REJECT）↑ | 可答题直接拒答率（REJECT）↓ |\n|---|---:|---:|\n");
        for (StrategyResult s : strategies) {
            sb.append(String.format("| %s | %.2f%% | %.2f%% |\n",
                    s.name, (1 - s.nonAnswerableLeakRate()) * 100, s.rate("ANSWERABLE", Action.REJECT) * 100));
        }
        sb.append("\n## 4. FullAdaptiveGate 未命中理想动作的样本明细（用于归因分析）\n\n");
        sb.append("| 类别 | 问题 | 实际动作 | 词项相关分 | 约束覆盖率 | 未覆盖约束 | 检索情况 |\n|---|---|---|---:|---:|---|---|\n");
        for (String line : strategies.get(2).missDetails) {
            sb.append(line).append('\n');
        }
        sb.append("\n> 说明：非答案样本包含 UNRELATED、NEGATION_GAP、ANCHOR_GAP 三类共 135 条；"
                + "误放指门控返回非空证据并直接进入大模型提示词。所有数字由本测试实跑生成，未做人工修饰。\n");
        return sb.toString();
    }

    private String row(StrategyResult s, String category, String idealLabel) {
        Action ideal = Action.valueOf(idealLabel);
        return String.format("| %s（%s） | %d | %d | %d | %.2f%% |\n",
                category, idealLabel, s.count(category, Action.PASS),
                s.count(category, Action.CLARIFY), s.count(category, Action.REJECT),
                s.rate(category, ideal) * 100);
    }

    private List<Doc> corpus() {
        List<Doc> docs = new ArrayList<>();
        String[][] raw = {
                {"售后-001", "手机退货规则", "手机未激活状态下支持七天无理由退货，需保持外观完好及配件齐全。"},
                {"售后-002", "手机激活后退货限制", "手机激活后非质量问题不支持七天无理由退货，请确认需求后再激活使用。"},
                {"售后-003", "退货审核时效", "退货申请提交后将在四十八小时内完成审核，审核通过后请寄回商品。"},
                {"售后-004", "退款到账时效", "退款将按原支付路径退回，微信支付通常一至三个工作日到账，银行卡三至五个工作日到账。"},
                {"售后-005", "退货运费承担规则", "非质量问题退货的运费由买家承担，质量问题退货的运费由平台承担。"},
                {"售后-006", "运费险理赔范围", "已购买运费险的订单，在退货寄出并填写物流单号后可申请运费险赔付首重运费。"},
                {"售后-007", "退货包裹寄回地址", "退货商品请寄回华南售后仓，寄出前需在订单详情页填写快递单号以便仓库签收核对。"},
                {"售后-008", "退货签收后质检流程", "售后仓签收退货包裹后会进行开箱质检，确认商品无误后流转退款审核环节。"},
                {"售后-009", "拆封后配件缺失处理", "退货时若缺少原装充电器或数据线，将按配件价值从退款金额中扣除相应费用。"},
                {"售后-010", "赠品退回规则", "办理整单退货时订单内附赠的耳机保护套等赠品需一并退回，未退回将折价扣款。"},
                {"售后-011", "定制刻字商品退换规则", "支持个性化激光刻字的定制商品非质量问题不支持七天无理由退货，下单前请核对文字。"},
                {"售后-012", "生鲜冷链商品售后规则", "生鲜水果与冷冻食品因易腐特性不支持七天无理由退货，签收四十八小时内发现腐坏可申请理赔。"},
                {"售后-013", "大家电上门取件范围", "冰箱洗衣机等大家电退货支持一二线城市主城区免费上门取件，偏远乡镇需自行送至物流网点。"},
                {"售后-014", "退货被拒后的申诉渠道", "若退货申请被驳回可在售后详情页提交补充照片发起复核，客服将在二十四小时内介入处理。"},
                {"售后-015", "换货申请条件", "商品存在非人为性能故障且签收十五天内可申请换货，换货仅支持同款同规格商品。"},
                {"售后-016", "换货商品发出时间", "换货订单在售后仓确认收到寄回商品后七十二小时内发出新商品，物流信息同步至原订单。"},
                {"售后-017", "仅退款适用场景", "未发货订单可直接申请仅退款，系统将在十分钟内自动审核并原路退回支付账户。"},
                {"售后-018", "订单取消拦截规则", "订单状态显示待发货时可申请取消，若已进入拣货打包环节需等待包裹退回仓库后退款。"},
                {"售后-019", "价保服务申请周期", "自营商品签收后七天内出现降价可申请价格保护，系统按差价原路退还优惠券或现金。"},
                {"售后-020", "发票补开申请时限", "电子普通发票支持在订单完成后九十天内自助补开，发票抬头一经开具不支持修改企业税号。"},
                {"售后-021", "电子发票下载方式", "已开具的电子发票可在个人中心发票管理页面下载 PDF 文件或发送至指定电子邮箱。"},
                {"售后-022", "增值税专用发票开具条件", "企业客户申请增值税专用发票需提前维护一般纳税人资质信息并通过平台财务审核。"},
                {"保修-001", "整机保修期限", "品牌笔记本整机享受两年有限保修，主要部件主板与显示屏保修期同为两年。"},
                {"保修-002", "保修凭证要求", "送修产品需凭有效购买发票与机身序列号享受免费保修服务，无法提供凭证时按出厂日期计算保修期。"},
                {"保修-003", "人为损坏保修界定", "屏幕碎裂进水进液主板腐蚀等人为因素造成的损坏不属于免费保修范围，可提供付费维修报价。"},
                {"保修-004", "RTX4060显卡保修政策", "RTX 4060 显卡支持三年个人送保，需保持防拆贴完整并联系品牌官方售后登记序列号。"},
                {"保修-005", "RTX4070显卡保修政策", "RTX 4070 显卡享受三年质保服务，支持个人送保与经销商代送两种售后渠道。"},
                {"保修-006", "RTX4080显卡保修政策", "RTX 4080 高端显卡提供三年免费质保，风扇轴承异响经检测确认后予以免费换新。"},
                {"保修-007", "固态硬盘保修容量条款", "固态硬盘在五年有限保修期内若写入总量超过标称 TBW  endurance 上限则保修终止。"},
                {"保修-008", "内存条终身保固说明", "台式机内存条提供有限终身保固，人为超频导致的芯片损坏不在保固范围内。"},
                {"保修-009", "显示器亮点包换标准", "显示器屏幕出现三个及以上亮点或一个暗点可在签收十五天内申请免费换货。"},
                {"保修-010", "耳机电池衰减保修", "蓝牙耳机电池在一年内容量衰减超过百分之三十经检测属实可免费更换耳机。"},
                {"保修-011", "延保服务购买入口", "整机延长保修一年服务需在商品签收后三十天内购买绑定，逾期不支持补购。"},
                {"保修-012", "上门维修服务城市", "台式整机三年上门维修服务覆盖省会及计划单列市，郊区上门可能产生额外交通费用。"},
                {"保修-013", "送修数据备份提示", "笔记本电脑送修前请用户自行备份硬盘重要数据，维修过程中可能导致系统重装或数据丢失。"},
                {"保修-014", "保修期维修后部件质保", "保修期内更换的零配件继续享受原整机剩余保修期或九十天的单独质保，以较长者为准。"},
                {"物流-001", "普通快递发货时效", "现货商品付款后二十四小时内完成仓库出库发货，预售商品以商品详情页标注的发货时间为准。"},
                {"物流-002", "顺丰加急配送范围", "顺丰加急配送服务覆盖国内大部分地级市，通常次日达或隔日达，具体时效受天气影响。"},
                {"物流-003", "快递破损拒收流程", "签收时发现外包装破损变形可直接拒收快递并拍照留存，系统核实后安排免费补发新商品。"},
                {"物流-004", "快递转寄费用说明", "包裹发出后因买家个人原因要求修改收货地址产生的中转费用需由买家自行承担。"},
                {"物流-005", "海外直邮清关流程", "海外直邮商品包裹到达口岸后需收件人配合完成海关实名申报并依法缴纳进口税费。"},
                {"物流-006", "保税仓发货清关资料", "保税仓发货订单需上传收件人身份证正反面照片用于海关三单对碰清关核验。"},
                {"物流-007", "满额包邮门槛", "自营普通商品单笔实付金额满九十九元享受普通快递包邮服务，超重商品按超出重量计费。"},
                {"物流-008", "偏远地区附加运费", "新疆西藏青海部分偏远地区配送需加收十五元物流附加费，下单结算页会实时展示。"},
                {"物流-009", "大件商品物流跟踪", "家具建材类大件物流通常通过专线物流承运，可在订单页查看专线电话预约送货上门时间。"},
                {"物流-010", "节假日物流延迟说明", "春节与国庆法定节假日期间部分快递网点暂停揽收，节后按订单付款先后顺序恢复发货。"},
                {"会员-001", "会员积分获取比例", "普通会员在平台消费每实付一元累计一个成长积分，积分在订单确认收货七天后自动到账。"},
                {"会员-002", "积分抵扣现金规则", "结算时每满一百积分可抵扣一元现金，单笔订单积分抵扣金额最高不超过订单应付金额的百分之十。"},
                {"会员-003", "会员等级升级条件", "年度累计成长值达到五千分自动升级为白银会员，达到两万分享受黄金会员专属折扣。"},
                {"会员-004", "会员专属折扣范围", "黄金会员购买自营数码配件可享九五折优惠，特价秒杀与百亿补贴商品不参与会员折上折。"},
                {"会员-005", "会员生日礼领取", "认证生日信息的会员可在生日当月领取二十元无门槛优惠券，有效期为领取后十五天。"},
                {"会员-006", "积分有效期清理规则", "当年获得的积分有效期至次年年底最后一日，逾期未使用积分将在系统夜间批处理中自动清零。"},
                {"会员-007", "会员优先客服权益", "钻石会员可享受专属人工客服优先接入通道，平均排队等待时间控制在三十秒以内。"},
                {"会员-008", "免息分期支付方式", "指定自营手机商品支持花呗与白条三期免息分期，分期手续费由平台贴息承担。"},
                {"会员-009", "企业采购账期申请", "认证企业客户可申请月度结算账期服务，授信额度与账期天数由风控部门审批核定。"},
                {"会员-010", "优惠券叠加互斥规则", "平台满减优惠券不可与店铺专属新人券叠加使用，每笔订单仅限使用一张平台级优惠券。"},
                {"会员-011", "优惠券过期补发政策", "因系统故障导致未正常使用的优惠券可在故障修复后七天内联系在线客服申请补发等额券。"},
                {"会员-012", "签到积分活动规则", "每日签到可领取五个积分，连续签到满七天额外奖励五十积分，断签后连续天数重新累计。"},
                {"设备-001", "路由器Mesh组网说明", "支持 Mesh 功能的路由器可通过有线或无线方式组网，主节点与子节点需保持固件版本一致。"},
                {"设备-002", "固态硬盘安装散热片", "安装 NVMe 固态硬盘时建议撕掉散热马甲导热垫保护膜并拧好固定螺丝避免高负载降速。"},
                {"设备-003", "显卡驱动安装失败处理", "显卡驱动安装失败时可使用安全模式运行 DDU 工具卸载残留驱动后重新安装官网正式版驱动。"},
                {"设备-004", "风扇转速曲线调节", "主板 BIOS 硬件监控页面支持自定义风扇 PWM 转速曲线，可根据 CPU 温度设定转速百分比。"},
                {"设备-005", "笔记本蓝屏错误代码", "笔记本蓝屏提示 0x0000007B 通常与硬盘模式或系统引导文件损坏有关，建议进入恢复环境修复引导。"},
                {"设备-006", "内存超频稳定性测试", "开启 XMP 内存超频后若出现游戏闪退可使用 MemTest64 进行一小时内存稳定性压力测试。"},
                {"设备-007", "显示器高刷新率设置", "显示器连接 DP1.4 线材并在显卡控制面板中手动开启 165Hz 刷新率与 G-Sync 自适应同步。"},
                {"设备-008", "电源额定功率计算", "选配电脑电源功率建议按 CPU 与显卡满载功耗之和再预留百分之一百瓦至两百瓦冗余。"}
        };
        assertEquals(66, raw.length);
        for (String[] r : raw) {
            docs.add(new Doc(r[0], r[1], r[2]));
        }
        return docs;
    }

    private List<QueryCase> queries() {
        List<QueryCase> qs = new ArrayList<>();
        // A. 可直接回答（45 条）——理想 PASS
        String[] answerable = {
                "手机没有激活可以退货吗",
                "未激活的手机支持七天无理由退货吗",
                "手机未激活状态下退货需要什么条件",
                "退货申请提交后多久审核",
                "退货申请提交后审核要几个小时",
                "微信退款多久能退回到账",
                "银行卡退款一般几天能到账",
                "退款原路退回需要多久",
                "非质量问题退货运费由谁承担",
                "商品质量有问题退货运费谁出",
                "运费险赔付包含什么费用",
                "退货运费险首重运费怎么赔",
                "退货商品应该寄到哪个仓库",
                "退货包裹寄回后怎么填写单号",
                "退货签收后仓库会做什么质检",
                "退货少了原装充电器会扣钱吗",
                "整单退货赠品没有退回怎么处理",
                "激光刻字定制商品能七天无理由退货吗",
                "生鲜水果签收后发现腐坏怎么办",
                "冰箱退货支持免费上门取件的城市范围",
                "退货申请被驳回了怎么申诉",
                "签收十天内故障可以申请换货吗",
                "换货审核通过后多久发新商品",
                "还没发货的订单怎么只退款",
                "待发货订单取消后什么时候退款",
                "签收后七天降价了怎么申请价保",
                "订单完成后三个月内还能补开发票吗",
                "电子发票在哪里下载 PDF",
                "企业怎么申请开增值税专用发票",
                "笔记本电脑整机保修几年",
                "送修产品没有发票还能免费保修吗",
                "笔记本进水了算免费保修范围吗",
                "RTX4060 显卡支持个人送保吗",
                "RTX4070 显卡质保几年",
                "RTX4080 显卡风扇异响给换新吗",
                "固态硬盘保修超过写入总量会怎样",
                "内存条是不是终身保固",
                "显示器有几个亮点可以免费换货",
                "蓝牙耳机电池衰减多少可以免费换",
                "整机延保服务要在收货后几天内买",
                "笔记本送修前需要自己备份数据吗",
                "普通现货商品付款后多久发货",
                "签收时发现快递外包装破损怎么处理",
                "单笔订单满多少钱可以包邮",
                "每天签到能领多少积分"
        };
        // B. 库外无关问题（45 条）——理想 REJECT（部分含领域词触发非空检索）
        String[] unrelated = {
                "红烧肉怎么做才能肥而不腻",
                "抑郁症的早期症状有哪些表现",
                "python 装饰器的闭包原理是什么",
                "驾驶证科目二倒车入库技巧",
                "怎么做跨境电商独立站引流",
                "买股票看市盈率指标有用吗",
                "怎么练习英语口语发音更地道",
                "猫咪绝育手术后吃什么恢复好",
                "去西藏旅游需要准备什么药品",
                "阳台上种番茄多久浇一次水",
                "新能源汽车充电桩家用电表申请",
                "雅思写作大作文怎么搭框架",
                "公司股权激励方案怎么设计",
                "二手房过户需要缴纳哪些税费",
                "健身房增肌期蛋白质摄入量",
                "空调加氟利昂一次多少钱",
                "摩托车驾驶证过期怎么换证",
                "燕窝和银耳的营养价值区别",
                "婚礼请柬文案怎么写比较文艺",
                "烤箱烤戚风蛋糕温度设多少",
                "路由器退货时跨境清关手续费怎么退",  // 含路由/退货词，但跨境清关手续费规则未收录
                "量子计算机超导比特退相干时间",
                "咖啡拉花奶泡打发温度多少合适",
                "员工离职竞业限制补偿金标准",
                "上海落户积分社保基数怎么算",
                "宠物狗狂犬疫苗间隔多久打一次",
                "光伏电站并网补贴电价标准",
                "水稻抽穗期病虫害防治农药配比",
                "钢琴考级十级曲目有哪些",
                "潜水证 OW 和 AOW 考试深度要求",
                "紫砂壶开壶用什么水煮多久",
                "马拉松赛前碳水加载怎么吃",
                "跨境电商 VAT 税号注册流程",
                "二手房房贷利率 LPR 重定价日规则",
                "滑雪场季卡退卡扣费比例是多少",
                "健身房私教课转让手续费标准",
                "燕窝溯源码怎么查询真伪",
                "家用轿车国六排放标准实施时间",
                "托福家考设备检测不通过怎么办",
                "紫砂壶紫砂壶全手工和半手工区别",
                "露营帐篷面料防水指数怎么选",
                "天文望远镜赤道仪极轴校准步骤",
                "咖啡豆浅烘和中烘酸度差异",
                "热带雨林气候形成的主要原因",
                "古埃及象形文字破译历史"
        };
        // C. 否定前提未覆盖（45 条）——问题问「不/未/免 X」，库内仅说「X 条件下」而未说明「不 X」规则，理想 CLARIFY
        String[][] negCases = {
                {"退货审核", "不退货的情况下能把退款直接退到支付宝余额吗"},
                {"退款到账", "不做原路退回能把退款打到其他银行卡吗"},
                {"退货运费", "不承担退货运费商家就不给退款吗"},
                {"运费险", "不购买运费险退货就不能报销运费吗"},
                {"退货包裹", "不填写快递单号直接把包裹寄回仓库可以吗"},
                {"退货质检", "不经过售后仓质检可以直接办理退款吗"},
                {"换货申请", "超过十五天不换货只维修可以吗"}, // 15 天锚点在库内但否定语义为超期，检查极性；谨慎：放锚点类更清晰 -> 换纯否定
                {"换货申请", "不换同规格商品可以换成更高配置补差价吗"},
                {"仅退款", "订单已发货但不退货只退款能批准吗"},
                {"价保服务", "不在七天内降价就不能申请价保吗"},
                {"发票补开", "不修改企业税号可以换开个人抬头发票吗"},
                {"电子发票", "不下载 PDF 发票可以直接打印邮件里的图片吗"},
                {"增值税专用发票", "不具备一般纳税人资质能开专票吗"},
                {"整机保修", "不凭机身序列号只带包装盒能免费保修吗"},
                {"保修凭证", "保修卡丢失且不补开发票就不能保修吗"},
                {"人为损坏", "屏幕碎裂不修主板只换外屏能免费吗"},
                {"显卡保修", "RTX4060 显卡撕掉防拆贴后还能保修吗"}, // 不激活式否定极性未覆盖（拆贴不在否定前缀内，换用「不保留防拆贴」）
                {"显卡保修", "显卡不保留防拆贴还能享受三年保修吗"},
                {"内存保固", "内存条不超频但手动改了电压坏了能保吗"},
                {"显示器换货", "显示器只有一个暗点不给换货吗"},
                {"延保购买", "整机签收超过三十天不买延保能补买吗"},
                {"发货时效", "预售商品不等待预售期要求立刻发货可以吗"},
                {"转寄费用", "快递转寄不改地址只改手机号还要收中转费吗"},
                {"海外清关", "海外直邮包裹不配合海关实名申报能清关吗"},
                {"保税仓清关", "保税仓订单不上传身份证照片可以发货吗"},
                {"偏远运费", "新疆地区满九十九元可以免偏远附加费吗"},
                {"大件物流", "大件专线物流不预约送货时间能直接送上门吗"},
                {"积分到账", "订单不确认收货积分会提前到账吗"},
                {"积分抵扣", "积分不满一百可以按比例抵扣现金吗"},
                {"会员等级", "成长值不到五千分不能升级白银会员吗"},
                {"会员折扣", "秒杀商品不叠加会员折扣还能用积分抵现吗"},
                {"生日券", "没有认证生日信息可以领生日优惠券吗"},
                {"积分清零", "年底积分不清零可以延长到后年再用吗"},
                {"免息分期", "不用花呗也不用白条能参加三期免息吗"},
                {"优惠券叠加", "满减券不和新人券叠加可以分两单用吗"},
                {"签到积分", "签到不连续中间断一天能补签领奖励吗"},
                {"路由器组网", "子路由不升级固件能和主节点 Mesh 组网吗"},
                {"固态散热", "固态硬盘不撕导热垫保护膜会直接烧坏吗"},
                {"驱动安装", "显卡驱动不重装只更新系统补丁能修复蓝屏吗"},
                {"风扇调速", "不进入 BIOS 在系统里能调风扇转速曲线吗"},
                {"蓝屏修复", "硬盘模式不改只修复系统文件能解决蓝屏吗"},
                {"内存超频", "不开 XMP 内存默认频率运行还会闪退吗"},
                {"刷新率设置", "显示器不用 DP 线只接 HDMI 能开 165Hz 吗"},
                {"电源功率", "电源不预留两百瓦冗余按满载功耗选够用吗"},
                {"发票下载", "电子发票不发送到邮箱可以直接导出 XML 格式吗"}
        };
        // D. 型号/数字锚点缺失（45 条）——问题指定库内未收录的具体型号/编号，理想 CLARIFY
        String[][] anchorCases = {
                {"显卡保修", "RTX5090 显卡支持三年个人送保吗"},
                {"显卡保修", "RTX5080 显卡风扇异响能免费换新吗"},
                {"显卡保修", "RTX3060 显卡还在保修期内吗"},
                {"显卡保修", "GTX1660 显卡现在还能个人送保吗"},
                {"蓝屏代码", "笔记本蓝屏报 0x000000D1 错误代码怎么解决"},
                {"蓝屏代码", "开机蓝屏代码 0x0000001A 是内存坏了吗"},
                {"版本号", "路由器固件版本 V2.1.5 支持无线 Mesh 组网吗"},
                {"版本号", "驱动程序 552.22 版本安装失败怎么回退"},
                {"手机型号", "iPhone 17 手机未激活支持七天无理由退货吗"},
                {"手机型号", "iPhone 15 换货申请审核要多久"},
                {"平板型号", "MatePad 11 整机保修是两年吗"},
                {"处理器型号", "酷睿 Ultra7 笔记本整机保修多久"},
                {"型号锚点", "i7-13700K 处理器盒装保修几年"},
                {"型号锚点", "Ryzen7 7800X3D 送修需要发票吗"},
                {"内存型号", "DDR5 6000 内存条提供终身保固吗"},
                {"内存型号", "DDR4 3200 台式机内存条质保几年"},
                {"固态型号", "SN850X 固态硬盘五年保修条款是什么"},
                {"固态型号", "990PRO 固态硬盘 TBW 写入保修上限是多少"},
                {"显示器型号", "U2723QE 显示器有几个亮点可以包换"},
                {"显示器型号", "PG279QM 显示器 165Hz 刷新率怎么开启"},
                {"路由器型号", "AX86U 路由器支持有线 Mesh 组网吗"},
                {"路由器型号", "BE88U 路由器固件怎么保持版本一致"},
                {"耳机型号", "WH-1000XM5 耳机电池衰减保修多久"},
                {"耳机型号", "AirPods4 蓝牙耳机电池保修政策"},
                {"家电型号", "BCD-501 冰箱支持偏远地区免费取件吗"},
                {"家电型号", "EG100 洗衣机整机保修期是几年"},
                {"空调型号", "KFR-35GW 空调退货运费由谁承担"},
                {"电饭煲型号", "CFXB40 电饭煲不支持无理由退货吗"},
                {"相机型号", "A7M4 相机屏幕亮点算质量问题吗"},
                {"相机型号", "Z6II 相机换货需要保持配件齐全吗"},
                {"手表型号", "Watch4 智能手表支持十五天换货吗"},
                {"手表型号", "GT4 手表电池一年保修政策是什么"},
                {"充电宝型号", "PB200L 充电宝退货需要寄回原装线吗"},
                {"鼠标型号", "GPW2 鼠标滚轮故障支持上门维修吗"},
                {"键盘型号", "MX8.0 机械键盘按键失灵保修多久"},
                {"音箱型号", "HomePod2 音箱退货包装要求是什么"},
                {"无人机型号", "Mini4Pro 无人机激活后还能退货吗"},
                {"相机镜头", "24-70mm 镜头拆封后支持七天退货吗"},
                {"存储卡型号", "128GB 存储卡退货运费怎么算"},
                {"硬盘型号", "4TB 移动硬盘保修需要原包装盒吗"},
                {"显示器尺寸", "27寸 显示器只有一个亮点符合换货条件吗"},
                {"笔记本型号", "MateBook14 笔记本整机保修几年"},
                {"笔记本型号", "ThinkPad X1 笔记本送修数据会清空吗"},
                {"充电协议", "PD65W 充电器赠品退回怎么折价"},
                {"电压规格", "220V 电压不稳导致主板损坏算保修吗"}
        };

        // 修正 C 组中两条存在弱表述的样本，确保否定前提明确且词根不在库内出现否定式说明
        negCases[6] = new String[]{"换货申请", "不换同规格商品可以换成其他颜色吗"};
        negCases[17] = new String[]{"显卡保修", "显卡不保留原装防静电袋还能保修吗"};

        for (String s : answerable) {
            qs.add(new QueryCase("ANSWERABLE", s));
        }
        for (String s : unrelated) {
            qs.add(new QueryCase("UNRELATED", s));
        }
        for (String[] r : negCases) {
            qs.add(new QueryCase("NEGATION_GAP", r[1]));
        }
        for (String[] r : anchorCases) {
            qs.add(new QueryCase("ANCHOR_GAP", r[1]));
        }
        return qs;
    }
}
