# 自适应混合检索与三级约束证据门控设计说明

本文档说明在原有检索链路上新增的三个可选模块。三者均通过配置开关启用，**默认配置保持原版行为不变**，可独立启用，也可组合使用。

> **模块说明**：模块 1 为嵌入式 Lucene 关键词检索与混合检索链路集成，标题权重消融与性能实测见 [`benchmarks/lucene-keyword-benchmark.md`](benchmarks/lucene-keyword-benchmark.md)；模块 2 为自适应 RRF 融合策略；模块 3 为基于规则的三级证据门控（默认保持 `legacy` 关闭，离线测试基于小规模自建测试集，且尚未与真实 Reranker 对照，结论适用范围见文末评估说明）。此外，代码实现为 Lucene 两字段多子句 `BoostQuery` 加权的 **多字段加权 BM25**（`1.0 * BM25_content + titleBoost * BM25_title`），下文部分位置简称 BM25F。

| 模块 | 核心类 | 配置开关 | 原版兼容方式 |
|---|---|---|---|
| 嵌入式 Lucene 关键词后端（BM25F） | `LuceneKeywordStore` | `rag.keyword.type=lucene` | 与 `es` / `none` 互斥，默认仍为 `none` |
| 查询特征自适应 RRF 融合（adaptive-rrf） | `AdaptiveRrfPostProcessor` | `rag.search.fusion.strategy=adaptive-rrf` | 与原版 `FusionPostProcessor` 互斥，默认仍为 `rrf` |
| 三级约束覆盖度证据门控（adaptive） | `AdaptiveEvidenceGatePostProcessor` | `rag.search.evidence.mode=adaptive` | 与原版 `EvidenceGatePostProcessor` 互斥，默认仍为 `legacy` |

---

## 1. 嵌入式 Lucene 关键词后端（免部署 Elasticsearch）

原版关键词检索依赖外置 Elasticsearch（含 IK 分词器），本地无 ES 或 Docker 资源受限时无法启用关键词通道。本模块基于 Lucene 9.12.2 提供单 JVM 内嵌索引：

- **双字段 BM25F**：`content` 正文权重固定为 `1.0`，`title`（来自切片 `ChunkMetadata.outlinePath` 章节路径）权重默认 `2.5`，避免整段仅因正文偶然命中而盖过标题强相关段落。
- **中文分词**：内置 Lucene 自带 `SmartChineseAnalyzer`，无需额外下载 IK 词典插件即可离线运行。
- **与向量写入同步**：通过装饰 `VectorStoreService` 的同步后处理器，在向量写入/更新/删除成功后同步维护 Lucene 索引，共享单 `IndexWriter`，按 `collection_name` 字段隔离知识库（删除文档索引同时校验 `docId` 与 `collection_name`，与 ES 删除语义对齐）。
- **索引目录**：默认 `./data/lucene-keyword-index`（相对工作目录），可通过 `rag.keyword.lucene.index-path` 指定；该相对路径仅用于运行时索引数据，不写入代码。

> 注意：在线上传知识库文档时仍需可用的 Embedding 服务完成向量化，Lucene 索引是在向量写入成功后同步落盘的；离线测试可直接调用 `indexDocumentChunks` 验证关键词索引。

---

### 1.1 模块 1 标题权重消融与单机性能实测（真实数据）

测试方法：24 个虚构产品系列 × 10 个主题 = 240 个知识块，**产品型号仅放在标题字段**，正文含大量跨系列共享的售后流程套话；240 条查询均带型号，标注唯一目标块（评测文件 `LuceneKeywordBenchmarkTest`）。

| 指标 | titleBoost = 1.0（标题无加权） | titleBoost = 2.5（默认） | titleBoost = 5.0 |
|---|---:|---:|---:|
| Recall@1 | 71.25% (171/240) | **80.00% (192/240)** | 80.00% (192/240) |
| Recall@5 | 100.00% | 100.00% | 100.00% |
| MRR | 0.8389 | **0.8833** | 0.8833 |

- **检索质量结论**：小候选池下三组 Recall@5 均为 100%，区分度在 Top-1。标题加权 2.5 使 Top-1 命中从 171 题增至 192 题（绝对 +8.75 个百分点），MRR 从 0.8389 升至 0.8833；继续调高到 5.0 未再变化，故默认取 2.5 而非越大越好。完整报告：[`benchmarks/lucene-keyword-benchmark.md`](benchmarks/lucene-keyword-benchmark.md)。
- **性能实测（i5-12500H，FSDirectory 磁盘索引，240 块规模）**：titleBoost=2.5 下单次 `search` 平均延迟 **0.373 ms**、P50 **0.328 ms**、P95 **0.622 ms**；含中文分词与每次 `commit()` 刷盘的写入吞吐三次均值约 **42 块/秒**（每批 10 块提交一次）。规模仅数百块，延迟与吞吐结论**不外推到百万级索引**。

### 1.2 本地在线集成验证记录（2026-12-30）

在 Docker（Postgres+pgvector、Redis、RustFS、RocketMQ）全部运行的环境下，使用 `bootstrap-0.0.1-SNAPSHOT.jar` 以 `--rag.keyword.type=lucene --rag.search.channels.keyword.enabled=true --rag.search.fusion.strategy=adaptive-rrf` 启动主后端：

- Spring Boot 启动成功（21.6 s）：`LuceneKeywordStore` 完成本地索引目录打开（NRT `SearcherManager` 就绪），`KeywordSyncVectorStorePostProcessor` 正常识别关键词后端并装饰 `pgVectorStoreService`；`RetrievalChannelConfigValidator` 校验通过；门控保持默认 `legacy`。
- HTTP 接口（直连 9090 与前端 Vite 代理 `127.0.0.1:5173/api/ragent` 双路径验证）：`admin/admin` 登录返回 Token；知识库“创建（含 `collection_name`）→ 分页查询 → 删除”全部返回 `code=0`，前端首页返回 HTTP 200。
- 未覆盖边界（如实说明）：因未配置 Embedding / LLM / Rerank API Key，在线文档上传向量化、向量语义召回与最终大模型流式回答未在在线链路中执行；Lucene 检索召回质量与延迟通过上述直接调用 `LuceneKeywordStore` 的离线基准验证。

## 2. 查询特征自适应动态权重 RRF（adaptive-rrf）

原版 RRF 对所有查询使用固定 `channel-weights`。`QueryProfileAnalyzer` 先从查询中识别精确锚点（型号、错误码、版本号、十六进制码）、引号精确短语、符号密度与长自然语言疑问句式，输出关键词份额 `α`（`α` 始终被夹在 `[0,1]` 区间，配置的最小/最大份额也先归一化到 `[0,1]`，避免负权重）：

- 中性查询基线 `α = 0.50`：关键词通道与向量通道倍率分别为 `2α` 与 `2(1-α)`，**`α=0.5` 时严格等价于原版等权 RRF**。
- 精确型号/错误码查询提高 `α`（关键词权重放大）；长自然语言疑问句降低 `α`（更依赖向量语义）。
- 非向量/关键词通道（知识图谱、联网搜索）继续沿用 `channel-weights`，支持单通道短路、`BY_SCORE_DESC` 原地回填分数，并按 `context.getBudget().candidateLimit()` 截断候选池。

**离线基准结果**：在 120 个含同系列近似干扰的知识块、100 条人工标注问题上（Lucene BM25F + 字符 2-gram TF-IDF 代理向量通道），经典 RRF 与 adaptive-RRF 的 Recall@5 均为 100%、MRR 均为 0.9733（纯关键词单路 MRR 0.9067）。原因是 RRF 的排名压缩效应使 100 题中仅 2 题目标块名次互换（`Mate 70 Pro` 1→2、`iPhone 16 Plus` 2→1）。adaptive-RRF 的价值在于提供**按查询特征显式调节通道先验的机制**，但离线代理向量通道下未观察到汇总指标上的显著提升，接入真实语义 Embedding 后需重新测评。详见 [`benchmarks/adaptive-rrf-benchmark.md`](benchmarks/adaptive-rrf-benchmark.md)。

---

## 3. 三级约束覆盖度证据门控（evidence.mode=adaptive）

### 3.1 原版局限

原版 `EvidenceGatePostProcessor` 存在两个明确限制：

1. **无精排分时空转**：判据只读 `rerankScore`，精排关闭或降级为 noop 时字段为 `null`，原版直接全量放行（源码注释自述“走到这里说明闸门在空转”）。
2. **只有全放 / 全清两档**：无法区分“库内完全没资料”与“主题相关但关键前提（如否定条件、具体型号）对不上”，前者应拒答，后者更适合向用户追问确认。

### 3.2 三级决策与零 Token 澄清短路

`AdaptiveEvidenceGatePostProcessor`（order=15，在 `Rerank(order=10)` 之后，与原版 order=15 门控通过 `mode` 互斥）：

1. **证据分取值**：优先读真实 `rerankScore`（只认该字段，绝不把 `score` 上的 RRF/余弦残留分误当精排分）；若全为 `null`，退化为头部证据对查询实义词项（中文二字词去虚字 + 英文数字 token）的覆盖率。
2. **硬约束抽取与极性匹配**（`ConstraintCoverageAnalyzer`，纯规则零模型调用）：
   - 精确锚点：型号、版本号、十六进制错误码、容量规格等（如 `i7-13700K`、`MX8.0`、`0x0000001A`），归一化后做包含匹配。
   - 否定前提：剥离「能不能/可否」等疑问句式后抽取 2~6 字实义否定词根（如「不激活」「未上传身份证」），在证据中做**极性窗口匹配**——证据只写「激活后不支持退货」不能覆盖用户问的「不激活」。
3. **三档动作**：
   - **PASS**：证据分 `>= pass-score-threshold`（默认 0.55）且约束覆盖率 `>= constraint-coverage-threshold`（默认 1.0，即硬约束全部覆盖），保留候选进入生成。
   - **CLARIFY**：证据分处于灰区（`[0.25, 0.55)`）或任一硬约束未覆盖。门控返回空候选列表阻止错误证据入模，同时写入确定性生成的澄清话术（列出未覆盖前提或候选文档主题，**0 次 LLM 调用**）。
   - **REJECT**：证据分 `< reject-score-threshold`（默认 0.25）。返回空候选且不写澄清提示，由上层返回原版固定话术「未检索到与问题相关的文档内容。」

4. **上游短路链路**：`SearchContext.clarificationHint` → `KnowledgeRetrievalResult`（新增第 4 字段，保留 3 参兼容构造器）→ `RetrievalEngine` 汇总到 `RetrievalContext` → `StreamChatPipeline.handleEmptyRetrieval`。**仅当整体无 KB 上下文（`retrievalCtx.isEmpty()`）时才短路输出澄清话术**；若多意图问题中某个子问题已获得有效证据，仍正常走大模型生成，避免部分子问题的澄清提示掩盖已有答案。短路方式与原版 `handleGuidance` 一致（`callback.onContent` + `callback.onComplete`），复用会话事件持久化与流式结束事件。

### 3.3 离线消融实验结果（无精排分场景）

实验环境：66 篇售后/保修/物流/会员政策语料，真实 Lucene BM25F 召回 Top-8（检索非空率 95.0%，171/180），`rerankScore` 全为 `null`。测试集 180 条，分为 `ANSWERABLE`（45）、`UNRELATED`（45）、`NEGATION_GAP`（45）、`ANCHOR_GAP`（45）。三组策略对比：

| 策略 | 非答案样本误放率↓ | 非答案拦截率↑ | 库外噪声拒答率↑ | 可答题放行率↑ | 可答题直接拒答率↓ | 严格宏平均动作准确率↑ |
|---|---:|---:|---:|---:|---:|---:|
| LegacyGate（原版无精排空转） | 93.33% | 6.67% | 20.00% | 100.00% | 0.00% | 30.00% |
| ScoreOnlyGate（去约束消融组） | 22.96% | 77.04% | 100.00% | 80.00% | 0.00% | 71.11% |
| **FullAdaptiveGate（完整三级约束）** | **0.00%** | **100.00%** | **100.00%** | 73.33% | 0.00% | **86.67%** |

完整混淆矩阵与逐条误判归因见 [`benchmarks/adaptive-evidence-gate-benchmark.md`](benchmarks/adaptive-evidence-gate-benchmark.md)。

**客观解读（含局限，不做选择性汇报）**：

- 无精排分时原版门控形同虚设，126/135 条非答案问题（93.33%）把噪声或冲突证据直接送进提示词；完整门控在本测试集上将这一误放降至 **0/135**。
- 约束维度相比纯分数三级切分的边际贡献明确：非答案误放率进一步从 22.96% 降至 0.00%，型号锚点缺失的澄清命中率从 53.33% 提升至 86.67%。
- **代价是 26.67% 的可答题转入 CLARIFY 而非直接 PASS**（直接拒答率仍为 0%）。误判明细显示主要来自两类规则限制：一是固定长度窗口截断否定词根导致极性匹配过严；二是实义词项覆盖率偏保守（如“RTX4070 显卡质保几年”词项覆盖 0.5 < 0.55）。后续可引入轻量 POS 分词替代定长窗口、或用真实向量分数替代词项覆盖率，在保持低误放的前提下提升直通率。
- 测试集为人工构造的同域政策问答集，规模有限（180 条），**不可将 0% 误放外推为线上任意分布下的绝对零幻觉**。

---

## 4. 启用方式（本地启动参数示例）

以下命令行参数适用于 Spring Boot 启动时覆盖配置（索引路径请按自己机器目录调整，或使用默认 `./data/lucene-keyword-index`）：

```bash
--rag.keyword.type=lucene \
--rag.search.channels.keyword.enabled=true \
--rag.keyword.lucene.index-path=./data/lucene-keyword-index \
--rag.search.fusion.strategy=adaptive-rrf \
--rag.search.evidence.mode=adaptive
```

- 不配 `rag.search.evidence.mode=adaptive` 时默认 `legacy`；在 `legacy` 模式下若 `rag.rerank.enabled=false` 且 `min-rerank-score>0`，原版启动校验仍会按原设计拦截配置错误，`adaptive` 模式下自动跳过该精排依赖校验。
- 启用 `adaptive` 门控后，即使未配置精排 API Key 或 Embedding Key（直接走离线/降级通道），门控本身也不会因缺 `rerankScore` 而报错。

## 5. 测试与复现实验

所有测试均使用 `@TempDir` 创建临时索引目录，无需本机固定路径、无需外部服务：

```bash
# 模块单元测试与离线基准（均无需 API Key）
mvn -pl rag test -Dtest='LuceneKeywordStoreTest,RetrievalChannelConfigValidatorTest,AdaptiveRrfPostProcessorTest,AdaptiveRrfOfflineBenchmarkTest,AdaptiveEvidenceGatePostProcessorTest,AdaptiveEvidenceGateOfflineBenchmarkTest,EvidenceGatePostProcessorTest,StreamChatPipelineTest' -DfailIfNoTests=false

# 代码风格检查
mvn -pl rag spotless:check
```

- 基准报告输出位置：`rag/target/adaptive-rrf-benchmark.md`、`rag/target/adaptive-evidence-gate-benchmark.md`（每次运行测试自动重算覆盖）。
- 代码规范：新增源码文件均带 Apache-2.0 License Header，通过仓库 Spotless 检查，无硬编码本机绝对路径或密钥。
