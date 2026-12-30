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

import com.nageoffer.ai.ragent.rag.config.SearchChannelProperties;

import java.util.LinkedHashSet;
import java.util.Set;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * 查询特征画像分析器（无状态、纯函数、零外部模型调用）
 * <p>
 * 将用户问题映射为关键词通道份额 alpha ∈ [minKeywordShare, maxKeywordShare]：
 * <ul>
 *   <li>精确锚点（字母+数字型号如 256GB/iPhone17、错误码 0x80070070、版本号 2.6.6、4 位以上纯数字编号、
 *       品牌型号空格组合如 iPhone 17、引号包裹短语、配置符号密度）越强，alpha 越高，倾向 BM25 关键词召回</li>
 *   <li>长自然语言疑问句（无精确锚点且含“怎么/为什么/如何”等语义疑问词）下调 alpha，倾向向量语义召回</li>
 *   <li>无明确特征先验的查询保持中性 alpha=0.50（倍率 1.0:1.0，严格等同原版等权 RRF），
 *       避免在无证据时人为偏袒某一通道造成基线退化</li>
 * </ul>
 * 融合倍率采用 keywordMultiplier = 2*alpha、vectorMultiplier = 2*(1-alpha) 的对称归一化设计：
 * 当 alpha = 0.5 时两个倍率均为 1.0，严格退化为原版等权 RRF。
 */
public final class QueryProfileAnalyzer {

    /** 字母与数字混合标识（型号、SKU、十六进制错误码、带版本标签的包名等） */
    private static final Pattern CODE_ANCHOR = Pattern.compile(
            "\\b(?=[A-Za-z0-9_.-]*\\d)(?=[A-Za-z0-9_.-]*[A-Za-z])[A-Za-z0-9_]+(?:[-._][A-Za-z0-9_]+)*\\b");

    /** 纯数字长编号（订单号片段、SKU 纯数字编码等，排除 1~3 位普通数量词） */
    private static final Pattern LONG_NUMBER_ANCHOR = Pattern.compile("\\b\\d{4,}\\b");

    /** 点分版本号（如 2.6.6、17.0.1） */
    private static final Pattern VERSION_ANCHOR = Pattern.compile("\\b\\d+\\.\\d+(?:\\.\\d+)*\\b");

    /** 品牌与型号空格分隔写法（如 iPhone 17、RTX 4090、Mate 70） */
    private static final Pattern SPACED_MODEL_ANCHOR = Pattern.compile("\\b[A-Za-z]{2,}\\s+\\d{2,}[A-Za-z]*\\b");

    /** 引号或反引号显式圈定的精确短语 */
    private static final Pattern QUOTED_PHRASE = Pattern.compile("\"[^\"\\n]+\"|`[^`\\n]+`|“[^”\\n]+”");

    /** 自然语言语义疑问线索（含口语疑问语气词；仅在精确锚点为 0 时生效） */
    private static final Pattern SEMANTIC_QUESTION_CUE = Pattern.compile(
            "(怎么|为什么|为何|如何|怎样|咋办|什么原因|怎么办|如何处理|如何解决|能不能|有没有|可不可以|吗|呢)");

    private static final String SPECIAL_CHARS = "#@%=_+/\\:*";

    /**
     * 单次查询的画像结果
     *
     * @param keywordShare            关键词份额 alpha
     * @param anchorCount             去重后的精确锚点个数
     * @param hasQuotedPhrase         是否含显式引号短语
     * @param symbolRatio             特殊符号占比信号（0~1）
     * @param semanticDiscountApplied 是否触发了长自然语言疑问句折减
     * @param label                   画像标签：EXACT_ANCHORED / SEMANTIC_LEANING / BALANCED
     */
    public record QueryProfile(double keywordShare,
                               int anchorCount,
                               boolean hasQuotedPhrase,
                               double symbolRatio,
                               boolean semanticDiscountApplied,
                               String label) {

        /** 关键词通道相对等权基线的倍率（alpha=0.5 时为 1.0） */
        public double keywordMultiplier() {
            return 2.0 * keywordShare;
        }

        /** 向量通道相对等权基线的倍率（alpha=0.5 时为 1.0） */
        public double vectorMultiplier() {
            return 2.0 * (1.0 - keywordShare);
        }
    }

    public QueryProfile analyze(String question, SearchChannelProperties.Adaptive config) {
        if (question == null || question.isBlank()) {
            return new QueryProfile(0.5, 0, false, 0.0, false, "BALANCED");
        }

        Set<String> anchors = new LinkedHashSet<>();
        collect(anchors, CODE_ANCHOR, question);
        collect(anchors, LONG_NUMBER_ANCHOR, question);
        collect(anchors, VERSION_ANCHOR, question);
        collect(anchors, SPACED_MODEL_ANCHOR, question);

        boolean hasQuoted = QUOTED_PHRASE.matcher(question).find();
        int specialCount = 0;
        int cjkCount = 0;
        for (int i = 0; i < question.length(); i++) {
            char c = question.charAt(i);
            if (SPECIAL_CHARS.indexOf(c) >= 0) {
                specialCount++;
            } else if (c >= 0x4E00 && c <= 0x9FFF) {
                cjkCount++;
            }
        }
        double symbolSignal = Math.min(1.0, specialCount / 4.0);

        int anchorCount = anchors.size();
        double exactSignal = Math.min(1.0, anchorCount / 2.0);
        double rawScore = 0.80 * exactSignal + 0.12 * (hasQuoted ? 1.0 : 0.0) + 0.08 * symbolSignal;
        double alpha = 0.50 + 0.45 * rawScore;

        boolean semanticDiscount = cjkCount >= 10
                && anchorCount == 0
                && !hasQuoted
                && SEMANTIC_QUESTION_CUE.matcher(question).find();
        if (semanticDiscount) {
            alpha -= config.getSemanticQueryDiscount();
        }

        double min = Math.max(0.0, Math.min(1.0, Math.min(config.getMinKeywordShare(), config.getMaxKeywordShare())));
        double max = Math.max(0.0, Math.min(1.0, Math.max(config.getMinKeywordShare(), config.getMaxKeywordShare())));
        alpha = Math.max(min, Math.min(max, alpha));

        String label = alpha >= 0.60 ? "EXACT_ANCHORED" : (alpha <= 0.42 ? "SEMANTIC_LEANING" : "BALANCED");
        return new QueryProfile(alpha, anchorCount, hasQuoted, symbolSignal, semanticDiscount, label);
    }

    private void collect(Set<String> target, Pattern pattern, String text) {
        Matcher matcher = pattern.matcher(text);
        while (matcher.find()) {
            target.add(matcher.group().toLowerCase().replaceAll("\\s+", " ").trim());
        }
    }
}
