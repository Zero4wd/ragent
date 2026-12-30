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

import com.nageoffer.ai.ragent.framework.convention.SourceRef;
import org.junit.jupiter.api.Test;

import java.util.List;
import java.util.Set;

import static org.junit.jupiter.api.Assertions.assertEquals;

class CitationConsistencyValidatorTest {

    @Test
    void keepsValidCitationWhenSourcesPresent() {
        Set<Integer> valid = CitationConsistencyValidator.validIndicesOf(List.of(
                SourceRef.builder().index(1).docId("d1").build(),
                SourceRef.builder().index(2).docId("d2").build()
        ));
        String text = "进程是资源分配单位[1](#cite-1)，线程是调度单位[2](#cite-2)。";
        CitationConsistencyValidator.Result result = CitationConsistencyValidator.clean(text, valid, false);
        assertEquals(text, result.cleanedText());
        assertEquals(2, result.totalCitations());
        assertEquals(0, result.removedCitations());
    }

    @Test
    void removesOutOfRangeCitationOnlyKeepsBody() {
        CitationConsistencyValidator.Result result = CitationConsistencyValidator.clean(
                "结论成立[1](#cite-1)，但该说法无来源[5](#cite-5)。", Set.of(1, 2), false);
        assertEquals("结论成立[1](#cite-1)，但该说法无来源。", result.cleanedText());
        assertEquals(2, result.totalCitations());
        assertEquals(1, result.removedCitations());
        assertEquals(List.of(5), result.removedNumbers());
    }

    @Test
    void removesMismatchedDisplayAndAnchorNumber() {
        CitationConsistencyValidator.Result result = CitationConsistencyValidator.clean(
                "显示编号与锚点不符[1](#cite-2)。", Set.of(1, 2), false);
        assertEquals("显示编号与锚点不符。", result.cleanedText());
        assertEquals(1, result.removedCitations());
    }

    @Test
    void removesNonNumericOrZeroAnchor() {
        CitationConsistencyValidator.Result result = CitationConsistencyValidator.clean(
                "甲[2](#cite-abc) 乙[0](#cite-0) 丙[1](#cite-1)", Set.of(1, 2), false);
        assertEquals("甲 乙 丙[1](#cite-1)", result.cleanedText());
        assertEquals(2, result.removedCitations());
    }

    @Test
    void removesAllCitationsWhenNoSourcesRecalled() {
        CitationConsistencyValidator.Result result = CitationConsistencyValidator.clean(
                "知识库没有依据[1](#cite-1)[2](#cite-2)。", Set.of(), false);
        assertEquals("知识库没有依据。", result.cleanedText());
        assertEquals(2, result.removedCitations());
    }

    @Test
    void preservesNormalMarkdownLinksImagesAndCodeArrays() {
        String text = "参考[官方文档](https://example.com)与![架构图](a.png)，数组取值 array[1] 或 int[] a = {1}，列表 [1, 2]。";
        CitationConsistencyValidator.Result result = CitationConsistencyValidator.clean(text, Set.of(1), false);
        assertEquals(text, result.cleanedText());
        assertEquals(0, result.totalCitations());
    }

    @Test
    void bareBracketModeIsOptIn() {
        String text = "正确[1] 越界[9] 链接[3](https://example.com)";
        CitationConsistencyValidator.Result defaultMode = CitationConsistencyValidator.clean(text, Set.of(1), false);
        assertEquals(text, defaultMode.cleanedText());

        CitationConsistencyValidator.Result bareMode = CitationConsistencyValidator.clean(text, Set.of(1), true);
        assertEquals("正确[1] 越界 链接[3](https://example.com)", bareMode.cleanedText());
        assertEquals(2, bareMode.totalCitations());
        assertEquals(1, bareMode.removedCitations());
    }

    @Test
    void handlesNullAndBlankInput() {
        assertEquals("", CitationConsistencyValidator.clean(null, Set.of(1), false).cleanedText());
        assertEquals("", CitationConsistencyValidator.clean("", null, false).cleanedText());
    }
}
