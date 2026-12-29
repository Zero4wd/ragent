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

import com.nageoffer.ai.ragent.core.chunk.model.EmbeddedChunk;
import com.nageoffer.ai.ragent.framework.convention.RetrievedChunk;
import com.nageoffer.ai.ragent.rag.config.KeywordProperties;
import jakarta.annotation.PostConstruct;
import jakarta.annotation.PreDestroy;
import lombok.extern.slf4j.Slf4j;
import org.apache.lucene.analysis.Analyzer;
import org.apache.lucene.analysis.TokenStream;
import org.apache.lucene.analysis.cn.smart.SmartChineseAnalyzer;
import org.apache.lucene.analysis.tokenattributes.CharTermAttribute;
import org.apache.lucene.document.Document;
import org.apache.lucene.document.Field;
import org.apache.lucene.document.StringField;
import org.apache.lucene.document.TextField;
import org.apache.lucene.index.IndexWriter;
import org.apache.lucene.index.IndexWriterConfig;
import org.apache.lucene.index.Term;
import org.apache.lucene.search.BooleanClause;
import org.apache.lucene.search.BooleanQuery;
import org.apache.lucene.search.BoostQuery;
import org.apache.lucene.search.IndexSearcher;
import org.apache.lucene.search.Query;
import org.apache.lucene.search.ScoreDoc;
import org.apache.lucene.search.SearcherManager;
import org.apache.lucene.search.TermQuery;
import org.apache.lucene.search.TopDocs;
import org.apache.lucene.search.similarities.BM25Similarity;
import org.apache.lucene.store.FSDirectory;
import org.springframework.boot.autoconfigure.condition.ConditionalOnProperty;
import org.springframework.stereotype.Service;

import java.io.IOException;
import java.io.UncheckedIOException;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Set;

/**
 * 基于嵌入式 Lucene 的本地关键词索引与检索实现（{@code rag.keyword.type=lucene}）
 * <p>
 * 与 {@link EsKeywordIndexService} / {@link EsKeywordRetrieverService} 等价的免外部服务方案：
 * 无需独立部署 ES 与 IK 插件，直接在 JVM 进程内提供中文 BM25 召回。
 * <p>
 * 设计要点：
 * <ul>
 *   <li>单类同时实现读写 SPI：共享唯一 {@link IndexWriter} 与 {@link SearcherManager}，避免多实例争用同一目录的文件锁</li>
 *   <li>双字段加权 BM25：将 {@code outlinePath}（章节标题面包屑）作为独立 title 字段按 {@code titleBoost} 加权，
 *       解决答案关键词只出现在章节标题、正文未完整复述导致的漏召回</li>
 *   <li>主键与向量库对齐：以 chunkId 作为幂等键（updateDocument），保证跨模态融合去重口径一致</li>
 * </ul>
 */
@Slf4j
@Service
@ConditionalOnProperty(prefix = "rag.keyword", name = "type", havingValue = "lucene")
public class LuceneKeywordStore implements KeywordIndexService, KeywordRetrieverService {

    private static final int MAX_CONTENT_LENGTH = 65535;

    private static final String FIELD_ID = "id";
    private static final String FIELD_COLLECTION = "collection_name";
    private static final String FIELD_DOC = "doc_id";
    private static final String FIELD_TITLE = "title";
    private static final String FIELD_CONTENT = "content";

    private final KeywordProperties keywordProperties;
    private Analyzer analyzer;
    private IndexWriter writer;
    private SearcherManager searcherManager;

    public LuceneKeywordStore(KeywordProperties keywordProperties) {
        this.keywordProperties = keywordProperties;
    }

    @PostConstruct
    public void init() {
        KeywordProperties.Lucene config = keywordProperties.getLucene();
        try {
            this.analyzer = new SmartChineseAnalyzer();
            Path indexPath = Path.of(config.getIndexPath());
            this.writer = new IndexWriter(FSDirectory.open(indexPath), buildWriterConfig(config));
            // NRT 搜索器：每次检索前 maybeRefresh 即可读到最新 commit，无需重开 Directory
            this.searcherManager = new SearcherManager(writer, true, true, null);
            log.info("Lucene 关键词本地索引已就绪, path={}, titleBoost={}", indexPath, config.getTitleBoost());
        } catch (IOException e) {
            throw new UncheckedIOException("初始化 Lucene 关键词索引失败, path=" + config.getIndexPath(), e);
        }
    }

    private IndexWriterConfig buildWriterConfig(KeywordProperties.Lucene config) {
        IndexWriterConfig writerConfig = new IndexWriterConfig(analyzer);
        writerConfig.setOpenMode(IndexWriterConfig.OpenMode.CREATE_OR_APPEND);
        writerConfig.setSimilarity(new BM25Similarity(config.getK1(), config.getB()));
        return writerConfig;
    }

    @Override
    public void indexDocumentChunks(String collectionName, String docId, List<EmbeddedChunk> chunks) {
        if (chunks == null || chunks.isEmpty()) {
            return;
        }
        try {
            for (EmbeddedChunk chunk : chunks) {
                Document doc = buildDocument(collectionName, docId, chunk);
                writer.updateDocument(new Term(FIELD_ID, chunk.chunkId()), doc);
            }
            writer.commit();
            log.info("Lucene 关键词索引写入成功, collection={}, docId={}, rows={}", collectionName, docId, chunks.size());
        } catch (IOException e) {
            throw new UncheckedIOException("Lucene 关键词索引写入失败, docId=" + docId, e);
        }
    }

    @Override
    public void updateChunk(String collectionName, String docId, EmbeddedChunk chunk) {
        indexDocumentChunks(collectionName, docId, List.of(chunk));
    }

    @Override
    public void deleteDocumentIndex(String collectionName, String docId) {
        BooleanQuery.Builder builder = new BooleanQuery.Builder()
                .add(new TermQuery(new Term(FIELD_DOC, docId)), BooleanClause.Occur.FILTER);
        if (collectionName != null && !collectionName.isBlank()) {
            builder.add(new TermQuery(new Term(FIELD_COLLECTION, collectionName)), BooleanClause.Occur.FILTER);
        }
        try {
            writer.deleteDocuments(builder.build());
            writer.commit();
            log.info("Lucene 关键词索引按文档删除成功, collection={}, docId={}", collectionName, docId);
        } catch (IOException e) {
            throw new UncheckedIOException("Lucene 关键词索引按文档删除失败, docId=" + docId, e);
        }
    }

    @Override
    public void deleteChunkById(String collectionName, String chunkId) {
        deleteByTerm(new Term(FIELD_ID, chunkId), "按 chunk 删除");
    }

    @Override
    public void deleteChunksByIds(String collectionName, List<String> chunkIds) {
        if (chunkIds == null || chunkIds.isEmpty()) {
            return;
        }
        Term[] terms = chunkIds.stream().map(id -> new Term(FIELD_ID, id)).toArray(Term[]::new);
        try {
            writer.deleteDocuments(terms);
            writer.commit();
            log.info("Lucene 关键词索引批量删除成功, collection={}, count={}", collectionName, chunkIds.size());
        } catch (IOException e) {
            throw new UncheckedIOException("Lucene 关键词索引批量删除失败", e);
        }
    }

    @Override
    public void deleteByCollection(String collectionName) {
        deleteByTerm(new Term(FIELD_COLLECTION, collectionName), "按知识库删除");
    }

    private void deleteByTerm(Term term, String action) {
        try {
            writer.deleteDocuments(term);
            writer.commit();
            log.info("Lucene 关键词索引{}成功, term={}", action, term);
        } catch (IOException e) {
            throw new UncheckedIOException("Lucene 关键词索引删除失败, term=" + term, e);
        }
    }

    @Override
    public List<RetrievedChunk> search(String query, List<String> collectionNames, int topK) {
        if (query == null || query.isBlank() || topK <= 0) {
            return List.of();
        }
        Set<String> terms = analyzeToTerms(query);
        if (terms.isEmpty()) {
            return List.of();
        }

        BooleanQuery.Builder queryBuilder = new BooleanQuery.Builder();
        // 正文与标题两个子句至少命中其一；BM25 打分后按字段权重加权求和（多字段加权 BM25）
        queryBuilder.add(buildFieldTermsQuery(FIELD_CONTENT, terms, 1.0f), BooleanClause.Occur.SHOULD);
        float titleBoost = keywordProperties.getLucene().getTitleBoost();
        queryBuilder.add(buildFieldTermsQuery(FIELD_TITLE, terms, titleBoost), BooleanClause.Occur.SHOULD);
        queryBuilder.setMinimumNumberShouldMatch(1);

        if (collectionNames != null && !collectionNames.isEmpty()) {
            BooleanQuery.Builder filterBuilder = new BooleanQuery.Builder();
            for (String collection : collectionNames) {
                if (collection != null && !collection.isBlank()) {
                    filterBuilder.add(new TermQuery(new Term(FIELD_COLLECTION, collection)),
                            BooleanClause.Occur.SHOULD);
                }
            }
            BooleanQuery filter = filterBuilder.build();
            if (!filter.clauses().isEmpty()) {
                queryBuilder.add(filter, BooleanClause.Occur.FILTER);
            }
        }

        IndexSearcher searcher = null;
        try {
            searcherManager.maybeRefresh();
            searcher = searcherManager.acquire();
            TopDocs topDocs = searcher.search(queryBuilder.build(), topK);
            List<RetrievedChunk> result = new ArrayList<>(topDocs.scoreDocs.length);
            for (ScoreDoc scoreDoc : topDocs.scoreDocs) {
                Document doc = searcher.doc(scoreDoc.doc);
                result.add(RetrievedChunk.builder()
                        .id(doc.get(FIELD_ID))
                        .text(doc.get(FIELD_CONTENT))
                        .collectionName(doc.get(FIELD_COLLECTION))
                        .score(scoreDoc.score)
                        .build());
            }
            return result;
        } catch (IOException e) {
            log.error("Lucene 关键词检索失败, query={}", query, e);
            return List.of();
        } finally {
            if (searcher != null) {
                try {
                    searcherManager.release(searcher);
                } catch (IOException ignored) {
                    // 释放只读引用失败不影响主流程返回
                }
            }
        }
    }

    private Query buildFieldTermsQuery(String field, Set<String> terms, float boost) {
        BooleanQuery.Builder builder = new BooleanQuery.Builder();
        for (String term : terms) {
            builder.add(new TermQuery(new Term(field, term)), BooleanClause.Occur.SHOULD);
        }
        BooleanQuery inner = builder.build();
        return boost == 1.0f ? inner : new BoostQuery(inner, boost);
    }

    private Set<String> analyzeToTerms(String text) {
        Set<String> terms = new LinkedHashSet<>();
        try (TokenStream ts = analyzer.tokenStream(FIELD_CONTENT, text)) {
            CharTermAttribute attr = ts.addAttribute(CharTermAttribute.class);
            ts.reset();
            while (ts.incrementToken()) {
                String token = attr.toString().trim();
                if (!token.isEmpty()) {
                    terms.add(token);
                }
            }
            ts.end();
        } catch (IOException e) {
            throw new UncheckedIOException("Lucene 分词失败", e);
        }
        return terms;
    }

    private Document buildDocument(String collectionName, String docId, EmbeddedChunk chunk) {
        String content = chunk.content() == null ? "" : chunk.content();
        if (content.length() > MAX_CONTENT_LENGTH) {
            content = content.substring(0, MAX_CONTENT_LENGTH);
        }
        String titlePath = chunk.metadata().outlinePath() == null
                ? ""
                : String.join(" ", chunk.metadata().outlinePath());

        Document doc = new Document();
        doc.add(new StringField(FIELD_ID, chunk.chunkId(), Field.Store.YES));
        doc.add(new StringField(FIELD_COLLECTION,
                collectionName == null ? "" : collectionName, Field.Store.YES));
        doc.add(new StringField(FIELD_DOC, docId == null ? "" : docId, Field.Store.NO));
        doc.add(new TextField(FIELD_TITLE, titlePath, Field.Store.NO));
        doc.add(new TextField(FIELD_CONTENT, content, Field.Store.YES));
        return doc;
    }

    @PreDestroy
    public void close() {
        try {
            if (searcherManager != null) {
                searcherManager.close();
            }
            if (writer != null) {
                writer.close();
            }
            if (analyzer != null) {
                analyzer.close();
            }
        } catch (IOException e) {
            log.warn("关闭 Lucene 关键词索引资源时出现异常: {}", e.getMessage());
        }
    }
}
