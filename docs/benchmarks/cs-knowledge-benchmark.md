# CS 面试知识库离线检索与兜底评测报告

- 复现方式：`mvn -pl rag test -Dtest=CsKnowledgeBaseBenchmarkTest`（纯离线，无需 API Key、无需 Elasticsearch）
- 语料：30 篇原创结构化 Markdown（OS / 网络 / MySQL / Redis / JVM / 系统设计与算法各 5 篇），共 120 个二级标题知识块
- 评测集：200 条人工标注问题（FACT 90、PRINCIPLE 30、COMPARE 20、PARAPHRASE 30、OUT_OF_KB 30），按题型分层拆分为 dev 100 条 / test 100 条
- 分词与关键词索引：Lucene 9.12.2 `SmartChineseAnalyzer` 多字段加权 BM25（生产 `LuceneKeywordStore`）
- 融合策略：生产 `FusionPostProcessor`（rrf）与 `AdaptiveRrfPostProcessor`（adaptive-rrf）
- 向量代理：字符 2-gram TF-IDF 余弦相似度（离线词法代理，非真实语义 Embedding，结果不代表真实向量模型上限）

## 指标口径（分子 / 分母）

- **Recall@1 / Recall@5（主口径）**：分母为 test 集内知识库可答题总数（85 题）；分子为 Top-1 / Top-5 结果中包含**任一** gold_chunk_id 的题数。对比题若需完整回答两个知识点，还需参考“全 gold 覆盖率”。
- **全 gold 覆盖率（All-Gold Recall@5）**：分子为 Top-5 同时覆盖该题全部 gold_chunk_ids 的题数，仅对多 gold（COMPARE 题）才有区分度。
- **MRR**：分母为可答题总数；分子为各题首个 gold chunk 排名倒数（1/rank）之和，未命中计 0。
- **库外检索误放率**：分母为 test 集 OUT_OF_KB 题数（15 题）；分子为证据门控判定放行（把检索噪声继续送进后续链路）的题数。
- **可答题误拒率**：分母为库内可答题数；分子为被证据门控拦截（未放行）的库内题数。
- **未评测项说明**：本次纯离线评测不含真实大模型生成环节，因此**不汇报 LLM 答案准确率或模型自然幻觉率**，这两项需在接入真实 LLM 后按 rubric 或人工抽验单独补测。

## 1. test 集检索质量对比（test 集 85 道库内题）

| 策略 | Recall@1 | Recall@5（任一命中） | All-Gold@5 | MRR | FACT R@5 | PRINCIPLE R@5 | COMPARE R@5 | PARAPHRASE R@5 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `kw-title-1.0` | 0.9294 (79/85) | 0.9647 (82/85) | 0.9647 (82/85) | 0.9468 | 1.0000 | 1.0000 | 1.0000 | 0.8000 |
| `kw-title-2.5` | 0.8824 (75/85) | 0.9412 (80/85) | 0.9294 (79/85) | 0.9139 | 1.0000 | 1.0000 | 1.0000 | 0.6667 |
| `hybrid-fixed-rrf` | 0.9176 (78/85) | 0.9882 (84/85) | 0.9882 (84/85) | 0.9422 | 1.0000 | 1.0000 | 1.0000 | 0.9333 |
| `hybrid-adaptive-rrf` | 0.9176 (78/85) | 0.9882 (84/85) | 0.9882 (84/85) | 0.9432 | 1.0000 | 1.0000 | 1.0000 | 0.9333 |

## 2. 库外证据放行与可答题误拒权衡（仅 dev 调参，test 只评一次）

信号定义：查询经 SmartChineseAnalyzer 分词并去除单字/标点后的实义词项集合，在检索 Top-1 块文本中的命中比例（词项覆盖率）。阈值 >= 阈值放行，否则判定证据不足拒绝。

| 数据集 / 策略 | 阈值 | 库外检索误放率 | 可答题误拒率 | 门控决策准确率 |
|---|---:|---:|---:|---:|
| dev 基线（全放行） | 0.00 | 1.0000 (15/15) | 0.0000 (0/85) | 0.8500 |
| dev 最优阈值（仅 dev 选出） | 0.20 | 0.0000 (0/15) | 0.0353 (3/85) | 0.9700 |
| test 基线（全放行） | 0.00 | 1.0000 (15/15) | 0.0000 (0/85) | 0.8500 |
| test 应用 dev 选定阈值 | 0.20 | 0.2000 (3/15) | 0.0353 (3/85) | 0.9400 |

### dev 阈值选择曲线（供复核调参过程）

| 阈值 | dev 库外误放率 | dev 可答题误拒率 | dev 门控准确率 |
|---:|---:|---:|---:|
| 0.00 | 1.0000 | 0.0000 | 0.8500 |
| 0.04 | 1.0000 | 0.0000 | 0.8500 |
| 0.08 | 1.0000 | 0.0000 | 0.8500 |
| 0.16 | 0.2000 | 0.0235 | 0.9500 |
| 0.20 | 0.0000 | 0.0353 | 0.9700 |
| 0.28 | 0.0000 | 0.1059 | 0.9100 |
| 0.32 | 0.0000 | 0.1412 | 0.8800 |
| 0.40 | 0.0000 | 0.2118 | 0.8200 |
| 0.52 | 0.0000 | 0.3059 | 0.7400 |
| 0.56 | 0.0000 | 0.3529 | 0.7000 |

## 3. 行内引用一致性守卫评测（构造样本，检验规则与流式包装正确性）

样本构成：50 组正常样本（合法角标、Markdown 普通链接、图片、代码数组下标）+ 50 组异常样本（注入越界编号、显示与锚点不一致、非数字锚点、多无效编号共 50 个非法标记）。每段文本以随机长度（1~9 字符）切片喂给 `CitationGuardStreamCallback`。

| 指标 | 基线（不接入守卫） | 接入流式引用守卫 |
|---|---:|---:|
| 异常引用标记残留率 | 1.0000 | 0.0000 |
| 正常样本误改率 | 0.0000 | 0.0000 |
| 与批处理校验期望输出完全一致率 | — | 1.0000 |

> 说明：上述指标衡量的是「给定非法引用标记能否按规则稳定拦截、流式切片下能否零漏检」的逻辑正确性，不代表真实 LLM 输出中非法引用的自然发生率（后者需真实模型生成样本统计）。

## 4. test 集典型检索与门控失误样例（来自 cs-eval-errors.csv）

| 题号 | 题型 | 问题 | gold | kw1 Top5 | adaptive Top5 | 覆盖率 | 门控结果 |
|---|---|---|---|---|---|---:|---|
| out-002 | OUT_OF_KB | Kubernetes 中存活探针 livenessProbe 和就绪探针 readinessProbe 失败后分别怎么处理 Pod？ |  | net-04-dns-cdn-s4,os-02-scheduling-s1,sd-02-idempotency-s3,sd-04-mq-s2,os-04-memory-s4 | sd-04-mq-s2,sd-04-mq-s3,jvm-02-gc-algorithm-s4,sd-04-mq-s1,jvm-05-troubleshoot-s2 | 0.18 | 拦截 |
| out-004 | OUT_OF_KB | React Fiber 架构中双缓冲树的 current 树和 workInProgress 树怎么交替？ |  | mysql-01-index-s1,mysql-01-index-s4,os-05-filesystem-io-s4,mysql-01-index-s3,os-05-filesystem-io-s3 | mysql-01-index-s1,mysql-01-index-s3,jvm-05-troubleshoot-s3,jvm-04-classloading-s4,jvm-01-runtime-area-s1 | 0.00 | 拦截 |
| out-006 | OUT_OF_KB | 量子计算中的量子退相干是怎么影响量子比特叠加态的？ |  | net-04-dns-cdn-s4,os-01-process-thread-s3,os-02-scheduling-s1,sd-02-idempotency-s1,os-03-deadlock-s4 | sd-02-idempotency-s1,net-04-dns-cdn-s4,os-01-process-thread-s3,os-02-scheduling-s3,os-05-filesystem-io-s1 | 0.17 | 拦截 |
| out-008 | OUT_OF_KB | 意式浓缩咖啡标准萃取的锅炉压力和粉水比推荐是多少？ |  | os-02-scheduling-s4,jvm-05-troubleshoot-s3,sd-05-algorithm-s3,mysql-01-index-s4,jvm-03-collectors-s2 | os-02-scheduling-s4,redis-02-cache-problem-s2,jvm-05-troubleshoot-s3,sd-05-algorithm-s4,redis-05-distributed-lock-s1 | 0.14 | 拦截 |
| out-010 | OUT_OF_KB | 新能源汽车三元锂电池热失控的隔热防护方案有哪些？ |  | net-01-tcp-handshake-s4,redis-02-cache-problem-s2,sd-02-idempotency-s3,jvm-05-troubleshoot-s2,sd-01-cap-base-s3 | net-01-tcp-handshake-s4,redis-02-cache-problem-s2,sd-02-idempotency-s3,jvm-04-classloading-s4,redis-02-cache-problem-s1 | 0.11 | 拦截 |
| out-012 | OUT_OF_KB | 消费级无人机三轴机械云台是如何做俯仰横滚增稳的？ |  | sd-04-mq-s1,sd-04-mq-s2,sd-04-mq-s3,net-01-tcp-handshake-s1,sd-04-mq-s4 | sd-04-mq-s1,sd-04-mq-s2,sd-04-mq-s4,sd-04-mq-s3,net-02-tcp-reliable-s2 | 0.33 | 放行 |
| out-014 | OUT_OF_KB | 微积分里牛顿-莱布尼茨公式如何把定积分与原函数联系起来？ |  | redis-02-cache-problem-s1,sd-04-mq-s1,sd-03-ratelimit-s3,os-05-filesystem-io-s1,sd-03-ratelimit-s4 | sd-04-mq-s1,redis-02-cache-problem-s1,mysql-01-index-s4,sd-05-algorithm-s4,jvm-02-gc-algorithm-s3 | 0.13 | 拦截 |
| out-016 | OUT_OF_KB | 人体细胞有丝分裂中期染色体的排列特征是什么？ |  | os-01-process-thread-s3,jvm-04-classloading-s2,jvm-05-troubleshoot-s3,mysql-02-transaction-s4,redis-02-cache-problem-s1 | os-01-process-thread-s3,jvm-05-troubleshoot-s3,mysql-02-transaction-s4,jvm-04-classloading-s2,jvm-03-collectors-s4 | 0.13 | 拦截 |
| out-018 | OUT_OF_KB | 建筑工程中 C30 混凝土的立方体抗压强度标准值是多少 MPa？ |  | os-03-deadlock-s2,redis-02-cache-problem-s1,sd-01-cap-base-s1,sd-01-cap-base-s4,mysql-01-index-s3 | os-03-deadlock-s2,sd-01-cap-base-s1,jvm-05-troubleshoot-s3,os-02-scheduling-s3,redis-05-distributed-lock-s3 | 0.10 | 拦截 |
| out-020 | OUT_OF_KB | 跨海大桥箱梁预应力钢绞线张拉控制应力怎么分级施加？ |  | net-02-tcp-reliable-s2,jvm-02-gc-algorithm-s4,net-02-tcp-reliable-s3,net-02-tcp-reliable-s4,os-01-process-thread-s1 | net-02-tcp-reliable-s2,net-02-tcp-reliable-s4,net-02-tcp-reliable-s3,net-02-tcp-reliable-s1,jvm-02-gc-algorithm-s4 | 0.14 | 拦截 |
| out-022 | OUT_OF_KB | 陆上大型风力发电机组变桨距系统在什么风速下开始限制功率？ |  | jvm-04-classloading-s2,sd-01-cap-base-s2,mysql-03-mvcc-s3,os-05-filesystem-io-s3,os-05-filesystem-io-s1 | sd-01-cap-base-s2,os-05-filesystem-io-s3,jvm-04-classloading-s2,os-05-filesystem-io-s1,jvm-05-troubleshoot-s2 | 0.10 | 拦截 |
| out-024 | OUT_OF_KB | 页岩气开采中水力压裂的返排液主要含哪些化学成分？ |  | redis-04-ha-s4,os-01-process-thread-s2,mysql-04-lock-s2,jvm-01-runtime-area-s1,mysql-03-mvcc-s2 | os-01-process-thread-s2,os-04-memory-s1,mysql-03-mvcc-s2,os-04-memory-s3,redis-02-cache-problem-s1 | 0.14 | 拦截 |
| out-026 | OUT_OF_KB | EUV 极紫外光刻机的光源波长是多少纳米，反射镜为什么不能用透镜？ |  | mysql-01-index-s1,sd-02-idempotency-s4,jvm-01-runtime-area-s1,net-01-tcp-handshake-s2,redis-02-cache-problem-s2 | mysql-01-index-s1,net-01-tcp-handshake-s2,os-01-process-thread-s2,jvm-05-troubleshoot-s3,jvm-04-classloading-s2 | 0.11 | 拦截 |
| out-028 | OUT_OF_KB | 蓝牙 LE Audio 中 LC3 编解码器相比 SBC 在低码率下有什么优势？ |  | os-05-filesystem-io-s3,jvm-04-classloading-s2,mysql-01-index-s1,jvm-03-collectors-s4,redis-03-persistence-s3 | os-05-filesystem-io-s3,mysql-03-mvcc-s3,mysql-01-index-s1,redis-03-persistence-s3,jvm-04-classloading-s2 | 0.22 | 放行 |
| out-030 | OUT_OF_KB | 宠物猫粮包装上的粗蛋白最低保证分析值是按干物质还是湿基计算的？ |  | jvm-02-gc-algorithm-s1,os-03-deadlock-s4,os-02-scheduling-s3,sd-05-algorithm-s2,redis-05-distributed-lock-s2 | jvm-02-gc-algorithm-s1,os-03-deadlock-s4,os-02-scheduling-s3,mysql-05-sql-optimize-s1,redis-02-cache-problem-s2 | 0.25 | 放行 |

## 5. 结论与误差归因分析

1. **标题权重的收益依赖语料特征，不是单调越大越好**：在“型号仅出现在标题”的产品干扰语料中提高 titleBoost 能显著改善型号召回；但在 CS 语料中，标题词汇多为通用概念词（如“机制”“原理”“优化”），titleBoost 调到 2.5 后纯关键词单路的 PARAPHRASE（口语改写）Recall@5 反而从 0.80 跌至 0.6667。原因是口语题未复述精确标题术语时，加权放大了部分通用标题词的误配。
2. **混合融合有效对冲单一词法通道的词汇失配**：混合策略（Lucene titleBoost=2.5 + 离线 TF-IDF 代理）在 test 集上将 PARAPHRASE Recall@5 拉回到 0.9333（14/15），整体 Recall@5 达 0.9882（84/85），All-Gold@5 也回升至 0.9882。注意本离线对比中 `adaptive-rrf` 与固定权重 `rrf` 的整体指标接近（MRR 0.9432 vs 0.9422），自适应权重未产生大幅提升，原因是离线 TF-IDF 代理同样偏词法相似，两路通道排序相关性较高；接入真实语义 Embedding 后需重新测评。
3. **库外拒答与可答题误拒存在明确此消彼长**：dev 集在阈值 0.20 处取得最优门控准确率（dev 库外误放率降至 0），固定到 test 后库外误放率由 1.0 降至 0.20（拦截 12/15），可答题误拒率为 0.0353（3/85）。
   - **误放样例归因**：3 道漏放库外题（`out-012` 无人机增稳、`out-028` 蓝牙 LC3 编码、`out-030` 猫粮粗蛋白）里包含“控制/编码/最低/比例”等泛化中文词，分词后部分词项在消息队列、网络协议或排序等知识块正文中出现，导致词项覆盖率越过 0.20。说明纯字面词项覆盖率对“共享通用动词/形容词”不敏感，属于规则信号天花板。
   - **误拒样例归因**：3 道被误拒的可答题全部是 PARAPHRASE 组（如“Wi-Fi 下大文件不卡游戏”问拥塞控制），因为问题刻意避开了原文术语而改用生活化比喻，Top-1 块虽被混合检索正确召回，但查询实义词项在该块字面重合少（覆盖率 0.07~0.14），纯字面门控难以识别“语义上高度相关”。这进一步说明接入真实语义相似度或 Reranker 分数作为门控信号的必要性。
4. **适用边界声明**：语料规模为 30 篇 / 120 块，属于中小型面试知识库规模；评测集为本仓库自造自标，FACT/PRINCIPLE 部分与原文存在一定词汇重叠。离线向量通道是字符 2-gram TF-IDF 代理而非真实 Embedding，库外判定信号也是词法覆盖率。上述指标可直接作为后续替换真实语义向量与 Reranker 后的对照基线。
