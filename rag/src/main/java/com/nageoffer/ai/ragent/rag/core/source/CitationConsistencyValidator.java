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

package com.nageoffer.ai.ragent.rag.core.source;

import cn.hutool.core.collection.CollUtil;
import cn.hutool.core.util.StrUtil;
import com.nageoffer.ai.ragent.framework.convention.SourceRef;

import java.util.ArrayList;
import java.util.Collection;
import java.util.HashSet;
import java.util.List;
import java.util.Set;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * 行内引用一致性校验器
 * <p>
 * 校验模型输出中的行内引用标记是否指向本次实际下发的来源集合（{@code sources}）：
 * <ul>
 *   <li>标准锚点格式 {@code [N](#cite-M)}：要求显示编号 N 与锚点编号 M 均为数字、N == M，且 N 属于有效来源编号</li>
 *   <li>可选裸编号格式 {@code [N]}（默认关闭）：避免误伤 Markdown 普通链接与代码数组，仅在显式开启时处理</li>
 *   <li>普通 Markdown 链接 {@code [文字](url)}、图片 {@code ![alt](url)} 不在匹配范围内，保持不变</li>
 * </ul>
 * 对非法引用仅移除引用标记本身、保留正文表述，避免整条答案被清空或误删。
 */
public final class CitationConsistencyValidator {

    private static final Pattern ANCHOR_CITATION = Pattern.compile("\\[([0-9]+)]\\(#cite-([^)]*)\\)");
    private static final Pattern DIGITS = Pattern.compile("[0-9]+");
    private static final Pattern BARE_CITATION = Pattern.compile("(?<![!\\w])\\[([0-9]+)](?!\\()");

    private CitationConsistencyValidator() {
    }

    /**
     * 校验结果
     *
     * @param cleanedText      清理非法引用后的文本
     * @param totalCitations   识别到的引用标记总数
     * @param removedCitations 被移除的非法引用数量
     * @param removedNumbers   被移除的引用编号列表（按出现顺序）
     */
    public record Result(String cleanedText, int totalCitations, int removedCitations,
                         List<Integer> removedNumbers) {
    }

    public static Set<Integer> validIndicesOf(Collection<SourceRef> sources) {
        Set<Integer> indices = new HashSet<>();
        if (CollUtil.isNotEmpty(sources)) {
            for (SourceRef source : sources) {
                if (source != null && source.getIndex() != null && source.getIndex() > 0) {
                    indices.add(source.getIndex());
                }
            }
        }
        return indices;
    }

    public static Result clean(String content, Set<Integer> validIndices, boolean bareBracketEnabled) {
        if (StrUtil.isEmpty(content)) {
            return new Result(StrUtil.emptyIfNull(content), 0, 0, List.of());
        }
        Set<Integer> valid = validIndices == null ? Set.of() : validIndices;
        List<Integer> removedNumbers = new ArrayList<>();
        int total = 0;

        Matcher anchorMatcher = ANCHOR_CITATION.matcher(content);
        StringBuilder stageOne = new StringBuilder(content.length());
        while (anchorMatcher.find()) {
            total++;
            Integer display = parsePositiveInt(anchorMatcher.group(1));
            Integer anchor = parsePositiveInt(anchorMatcher.group(2));
            boolean isValid = display != null && display.equals(anchor) && valid.contains(display);
            if (!isValid) {
                removedNumbers.add(display != null ? display : -1);
                anchorMatcher.appendReplacement(stageOne, "");
            } else {
                anchorMatcher.appendReplacement(stageOne, Matcher.quoteReplacement(anchorMatcher.group()));
            }
        }
        anchorMatcher.appendTail(stageOne);

        String cleaned = stageOne.toString();
        if (bareBracketEnabled) {
            Matcher bareMatcher = BARE_CITATION.matcher(cleaned);
            StringBuilder stageTwo = new StringBuilder(cleaned.length());
            while (bareMatcher.find()) {
                total++;
                Integer index = parsePositiveInt(bareMatcher.group(1));
                if (index != null && valid.contains(index)) {
                    bareMatcher.appendReplacement(stageTwo, Matcher.quoteReplacement(bareMatcher.group()));
                } else {
                    removedNumbers.add(index != null ? index : -1);
                    bareMatcher.appendReplacement(stageTwo, "");
                }
            }
            bareMatcher.appendTail(stageTwo);
            cleaned = stageTwo.toString();
        }

        return new Result(cleaned, total, removedNumbers.size(), List.copyOf(removedNumbers));
    }

    private static Integer parsePositiveInt(String raw) {
        if (StrUtil.isBlank(raw) || !DIGITS.matcher(raw).matches()) {
            return null;
        }
        try {
            int value = Integer.parseInt(raw);
            return value > 0 ? value : null;
        } catch (NumberFormatException e) {
            return null;
        }
    }
}
