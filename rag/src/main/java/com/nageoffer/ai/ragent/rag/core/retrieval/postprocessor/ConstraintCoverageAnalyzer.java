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
import org.springframework.stereotype.Component;

import java.util.ArrayList;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Locale;
import java.util.Set;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * 查询硬约束与词项相关性分析器（纯无状态组件，不调用外部模型）
 * <p>
 * 负责两件事：
 * <ol>
 *   <li>提取问题中的硬约束：精确锚点（型号 / 错误码 / 版本号 / 长编号）与否定前提（如「不激活」「免运费」），
 *       并对否定前提做极性匹配——证据只写「激活后退货」不算覆盖「不激活」这一前提</li>
 *   <li>在精排缺席时提供可解释的相关性估计：查询实义词项（中文二字词 + 英文数字词）在单条证据中的覆盖率</li>
 * </ol>
 */
@Component
public class ConstraintCoverageAnalyzer {

    /** 疑问句式先剥离，防止「能不能退货」被误抽成否定约束「不能退货」 */
    private static final Pattern INTERROGATIVE_PHRASE = Pattern.compile(
            "(能不能|可不可以|要不要|有没有|是不是|能否|可否)");

    /** 否定前缀：按长度降序匹配，避免「无需」被拆成「无」 */
    private static final Pattern NEGATION_PREFIX_PATTERN = Pattern.compile(
            "无需|不用|不需要|不要|不可|不得|不能|没有|未|不|无");

    /** 否定词根终止边界：标点、空白、助词、能愿动词或疑问词（词根本身截取 2~6 个汉字） */
    private static final Pattern STEM_BOUNDARY = Pattern.compile("[吗呢吧啊的,，。！？、,.?!：:；;\\s]|可以|能|可|会|要|是|后|时|了|就|也|还|都");

    /** 型号 / 错误码 / 版本号 / 容量规格锚点（整体匹配，避免 MX8.0 被截成 MX8、i7-13700K 被拆成两段） */
    private static final Pattern ALNUM_ANCHOR = Pattern.compile(
            "(?<![A-Za-z0-9])("
                    + "0x[0-9a-fA-F]{4,}"
                    + "|\\d+\\.\\d+(?:\\.\\d+)*[a-zA-Z]*"
                    + "|[A-Za-z]{2,}\\s+\\d{2,}[A-Za-z0-9]*"
                    + "|[A-Za-z]+[-_]?\\d+(?:\\.\\d+)*[A-Za-z0-9-]*"
                    + "|\\d+[A-Za-z]{1,}[A-Za-z0-9-]*"
                    + ")(?![A-Za-z0-9])");

    /** 英文数字 token 切分 */
    private static final Pattern LATIN_TOKEN = Pattern.compile("[a-zA-Z0-9]+(?:[._-][a-zA-Z0-9]+)*");

    /** 连续中文片段 */
    private static final Pattern CJK_SEGMENT = Pattern.compile("[\\u4e00-\\u9fff]+");

    /** 中文高频虚字与疑问字：含这些字的二字组不计入主题相关性词项 */
    private static final Set<Character> STOP_CHARS = Set.of(
            '的', '了', '吗', '呢', '吧', '啊', '是', '有', '在', '我', '你', '您', '他', '请', '问',
            '怎', '么', '哪', '什', '为', '何', '如', '能', '可', '不', '没', '未', '无', '都', '也',
            '还', '与', '和', '或', '及', '对', '于', '到', '后', '时', '中', '内', '个', '这', '那',
            '一', '些', '样', '多', '少', '几', '谁', '啥', '之', '以', '其', '该', '此'
    );

    /** 否定词根前向窗口内允许出现的否定前缀 */
    private static final List<String> NEGATION_PREFIXES = List.of(
            "无需", "不用", "不需要", "不能", "不可", "未", "不", "无", "非", "免"
    );

    /**
     * 约束类型：精确锚点 / 否定前提
     */
    public enum ConstraintType {
        ANCHOR,
        NEGATION_PREMISE
    }

    /**
     * 单条硬约束
     *
     * @param display  对外展示文本（如「不激活」或「iPhone17」）
     * @param type     约束类型
     * @param stem     匹配词根：否定前提为核心名词（如「激活」），锚点为小写去空白后的串
     * @param negated  是否带否定极性
     */
    public record Constraint(String display, ConstraintType type, String stem, boolean negated) {
    }

    /**
     * 约束覆盖报告
     *
     * @param totalConstraints      提取出的硬约束总数
     * @param coveredConstraints    被头部证据覆盖的约束数
     * @param uncoveredDisplays     未被覆盖约束的展示文本（保持提取顺序去重）
     */
    public record ConstraintReport(int totalConstraints,
                                   int coveredConstraints,
                                   List<String> uncoveredDisplays) {

        public double coverage() {
            return totalConstraints == 0 ? 1.0 : (double) coveredConstraints / totalConstraints;
        }
    }

    /**
     * 提取问题中的全部硬约束（精确锚点在前，否定前提在后，按展示文本去重）
     */
    public List<Constraint> extractConstraints(String question) {
        if (question == null || question.isBlank()) {
            return List.of();
        }
        List<Constraint> constraints = new ArrayList<>();
        Set<String> seenDisplays = new LinkedHashSet<>();

        Matcher anchorMatcher = ALNUM_ANCHOR.matcher(question);
        while (anchorMatcher.find()) {
            String raw = anchorMatcher.group().trim();
            String normalized = normalizeAnchor(raw);
            if (!normalized.isEmpty() && seenDisplays.add(normalized)) {
                constraints.add(new Constraint(raw, ConstraintType.ANCHOR, normalized, false));
            }
        }

        String cleaned = INTERROGATIVE_PHRASE.matcher(question).replaceAll(" ");
        Matcher negMatcher = NEGATION_PREFIX_PATTERN.matcher(cleaned);
        while (negMatcher.find()) {
            String prefix = negMatcher.group();
            int start = negMatcher.end();
            int end = start;
            int limit = Math.min(cleaned.length(), start + 6);
            while (end < limit) {
                char ch = cleaned.charAt(end);
                if (ch < 0x4e00 || ch > 0x9fff || STEM_BOUNDARY.matcher(cleaned.substring(end)).lookingAt()) {
                    break;
                }
                end++;
            }
            // 跳过紧邻否定前缀的能愿助词（如「不可/不能」被前缀吞掉后剩下的「以」等）
            String stem = cleaned.substring(start, end);
            while (stem.startsWith("以") || stem.startsWith("能") || stem.startsWith("可")) {
                stem = stem.substring(1);
            }
            // 单字词根噪声大（如「不 activation」截出的半个字），仅保留 2~6 字实义核心词
            if (stem.length() < 2 || isStopStem(stem)) {
                continue;
            }
            String display = prefix + stem;
            if (seenDisplays.add(display)) {
                constraints.add(new Constraint(display, ConstraintType.NEGATION_PREMISE, stem, true));
            }
        }
        return constraints;
    }

    /**
     * 评估头部证据集合对问题硬约束的覆盖情况
     */
    public ConstraintReport evaluateConstraints(String question,
                                                List<RetrievedChunk> chunks,
                                                int maxEvidenceScan) {
        List<Constraint> constraints = extractConstraints(question);
        if (constraints.isEmpty() || chunks == null || chunks.isEmpty()) {
            return new ConstraintReport(constraints.size(), 0,
                    constraints.stream().map(Constraint::display).toList());
        }

        StringBuilder corpusBuilder = new StringBuilder();
        int limit = maxEvidenceScan > 0 ? Math.min(maxEvidenceScan, chunks.size()) : chunks.size();
        for (int i = 0; i < limit; i++) {
            String text = chunks.get(i).getText();
            if (text != null) {
                corpusBuilder.append(text).append('\n');
            }
        }
        String corpus = corpusBuilder.toString();
        String compactLowerCorpus = normalizeAnchor(corpus);

        int covered = 0;
        List<String> uncovered = new ArrayList<>();
        for (Constraint constraint : constraints) {
            boolean hit = switch (constraint.type()) {
                case ANCHOR -> compactLowerCorpus.contains(constraint.stem());
                case NEGATION_PREMISE -> isNegatedPremiseCovered(corpus, constraint.stem());
            };
            if (hit) {
                covered++;
            } else {
                uncovered.add(constraint.display());
            }
        }
        return new ConstraintReport(constraints.size(), covered, uncovered);
    }

    /**
     * 计算单条证据对查询实义词项的覆盖比例 ∈ [0,1]，作为无精排分时的相关性估计
     */
    public double lexicalRelevance(String question, String evidenceText) {
        if (question == null || evidenceText == null) {
            return 0.0;
        }
        Set<String> queryTerms = extractLexicalTerms(question);
        if (queryTerms.isEmpty()) {
            return 0.0;
        }
        Set<String> evidenceTerms = extractLexicalTerms(evidenceText);
        long hits = queryTerms.stream().filter(evidenceTerms::contains).count();
        return (double) hits / queryTerms.size();
    }

    /**
     * 判断证据是否真正覆盖了「否定前提」：
     * 必须在词根前向窗口（紧邻前 1~4 个字符）内找到否定标记；仅出现词根（如「激活后」）不算覆盖「不激活」
     */
    private boolean isNegatedPremiseCovered(String corpus, String stem) {
        int fromIndex = 0;
        while (true) {
            int idx = corpus.indexOf(stem, fromIndex);
            if (idx < 0) {
                return false;
            }
            int windowStart = Math.max(0, idx - 4);
            String prefixWindow = corpus.substring(windowStart, idx).trim();
            for (String neg : NEGATION_PREFIXES) {
                if (prefixWindow.endsWith(neg)) {
                    return true;
                }
            }
            fromIndex = idx + stem.length();
        }
    }

    private Set<String> extractLexicalTerms(String text) {
        Set<String> terms = new LinkedHashSet<>();
        String lower = text.toLowerCase(Locale.ROOT);

        Matcher latinMatcher = LATIN_TOKEN.matcher(lower);
        while (latinMatcher.find()) {
            String token = latinMatcher.group();
            if (token.length() >= 2) {
                terms.add(token);
            }
        }

        Matcher cjkMatcher = CJK_SEGMENT.matcher(lower);
        while (cjkMatcher.find()) {
            String seg = cjkMatcher.group();
            for (int i = 0; i + 2 <= seg.length(); i++) {
                char a = seg.charAt(i);
                char b = seg.charAt(i + 1);
                if (STOP_CHARS.contains(a) || STOP_CHARS.contains(b)) {
                    continue;
                }
                terms.add(seg.substring(i, i + 2));
            }
        }
        return terms;
    }

    private boolean isStopStem(String stem) {
        return STOP_CHARS.contains(stem.charAt(0)) && stem.length() == 1;
    }

    private String normalizeAnchor(String raw) {
        return raw.replaceAll("[\\s-]+", "").toLowerCase(Locale.ROOT);
    }
}
