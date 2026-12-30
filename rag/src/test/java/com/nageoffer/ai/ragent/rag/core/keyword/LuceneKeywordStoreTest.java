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
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.nio.file.Path;
import java.util.List;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * {@link LuceneKeywordStore} 离线单元测试：全程使用临时目录索引，不依赖 ES、网络或任何模型 API Key
 */
class LuceneKeywordStoreTest {

    @TempDir
    Path tempDir;

    private KeywordProperties properties;
    private LuceneKeywordStore store;

    @BeforeEach
    void setUp() {
        properties = new KeywordProperties();
        properties.setType("lucene");
        properties.getLucene().setIndexPath(tempDir.resolve("index").toString());
        store = new LuceneKeywordStore(properties);
        store.init();
    }

    @AfterEach
    void tearDown() {
        store.close();
    }

    @Test
    void shouldRetrieveChineseChunksWithinTargetCollectionOnly() {
        store.indexDocumentChunks("kb-main", "doc-1", List.of(
                embedded("c-1", 0, List.of("售后服务", "退货政策"),
                        "自签收之日起七天内支持无理由退货，非人为损坏由商家承担运费"),
                embedded("c-2", 1, List.of("售后服务", "换货流程"),
                        "商品出现性能故障可申请换货，仓库审核后三个工作日内发出新机")
        ));
        // 另一个知识库里也有“退货”字样，用来验证 collection 隔离过滤
        store.indexDocumentChunks("kb-other", "doc-2", List.of(
                embedded("c-3", 0, List.of("退货政策"), "七天无理由退货仅适用于未拆封商品")
        ));

        List<RetrievedChunk> hits = store.search("退货需要满足什么条件", List.of("kb-main"), 5);

        assertFalse(hits.isEmpty());
        assertEquals("c-1", hits.get(0).getId());
        assertTrue(hits.stream().allMatch(c -> "kb-main".equals(c.getCollectionName())));
    }

    @Test
    void titleBoostShouldAmplifyHeadingFieldScore() {
        // A：标题含目标词，正文不含；B：正文含目标词，标题不含
        store.indexDocumentChunks("kb-main", "doc-1", List.of(
                embedded("c-title", 0, List.of("运费险规则"), "投保成功后平台在理赔审核通过后自动赔付。"),
                embedded("c-body", 1, List.of("其他说明"), "运费险是一种退货运费保险服务，介绍运费险的保障范围。")
        ));

        properties.getLucene().setTitleBoost(1.0f);
        List<RetrievedChunk> baseline = store.search("运费险", List.of("kb-main"), 5);

        properties.getLucene().setTitleBoost(20.0f);
        List<RetrievedChunk> boosted = store.search("运费险", List.of("kb-main"), 5);

        assertEquals(2, baseline.size());
        assertEquals(2, boosted.size());
        assertEquals("c-title", boosted.get(0).getId(), "放大 titleBoost 后标题命中块应排第一");
        assertTrue(scoreOf(boosted, "c-title") > scoreOf(baseline, "c-title") * 2,
                "标题字段得分应随 titleBoost 显著放大");
    }

    @Test
    void updateChunkShouldBeIdempotentByChunkId() {
        store.indexDocumentChunks("kb-main", "doc-1", List.of(
                embedded("c-1", 0, List.of("退换货"), "旧版规则：商品拆封后一律不支持退货")
        ));
        store.updateChunk("kb-main", "doc-1",
                embedded("c-1", 0, List.of("退换货"), "新版规则：未激活商品支持七天无理由退货"));

        List<RetrievedChunk> oldHits = store.search("拆封", List.of("kb-main"), 5);
        List<RetrievedChunk> newHits = store.search("激活", List.of("kb-main"), 5);

        assertTrue(oldHits.isEmpty(), "覆盖更新后旧关键词不应再被检索到");
        assertEquals(1, newHits.size(), "相同 chunkId 覆盖更新后索引中只应保留一条记录");
        assertEquals("c-1", newHits.get(0).getId());
    }

    @Test
    void deleteOperationsShouldRemoveExpectedScope() {
        store.indexDocumentChunks("kb-main", "doc-1", List.of(
                embedded("c-1", 0, List.of("物流"), "顺丰快递发货时效为四十八小时"),
                embedded("c-2", 1, List.of("物流"), "中通快递偏远地区配送时效说明")
        ));
        store.indexDocumentChunks("kb-main", "doc-2", List.of(
                embedded("c-3", 2, List.of("发票"), "电子发票开具申请与报销流程")
        ));

        store.deleteChunkById("kb-main", "c-1");
        assertTrue(store.search("顺丰", List.of("kb-main"), 5).isEmpty());

        store.deleteDocumentIndex("kb-main", "doc-2");
        assertTrue(store.search("发票", List.of("kb-main"), 5).isEmpty());

        store.indexDocumentChunks("kb-other", "doc-9", List.of(
                embedded("c-9", 0, List.of("发票"), "增值税普通发票开具说明")
        ));
        store.deleteByCollection("kb-main");
        assertTrue(store.search("中通", List.of("kb-main"), 5).isEmpty());
        assertFalse(store.search("增值税", List.of("kb-other"), 5).isEmpty(), "删除其他知识库不应误删当前库");
    }

    @Test
    void deleteDocumentIndexShouldScopeByCollectionWhenDocShared() {
        String sharedDocId = "shared-doc-100";
        store.indexDocumentChunks("kb-a", sharedDocId, List.of(
                embedded("c-a1", 0, List.of("售后"), "A库专属售后退货条款说明")
        ));
        store.indexDocumentChunks("kb-b", sharedDocId, List.of(
                embedded("c-b1", 0, List.of("售后"), "B库专属售后退货条款说明")
        ));

        store.deleteDocumentIndex("kb-a", sharedDocId);

        assertTrue(store.search("售后", List.of("kb-a"), 5).isEmpty(), "目标知识库下的文档应被删除");
        assertEquals(1, store.search("售后", List.of("kb-b"), 5).size(), "其他知识库下同 docId 的文档不应被误删");
    }

    private float scoreOf(List<RetrievedChunk> chunks, String id) {
        return chunks.stream()
                .filter(c -> id.equals(c.getId()))
                .map(RetrievedChunk::getScore)
                .findFirst()
                .orElseThrow();
    }

    private EmbeddedChunk embedded(String chunkId, int index, List<String> outline, String content) {
        ChunkMetadata metadata = new ChunkMetadata(outline, List.of(), null, null);
        Chunk chunk = new Chunk(chunkId, index, content, String.join(" ", outline) + " " + content, metadata);
        return new EmbeddedChunk(chunk, new float[]{0.1f, 0.2f});
    }
}
