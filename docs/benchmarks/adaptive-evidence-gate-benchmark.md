# 三级约束覆盖度门控离线消融报告（无精排分场景）

- 语料：66 篇售后/保修/物流/会员政策条款；关键词检索：Lucene BM25F（SmartChineseAnalyzer + titleBoost=2.5）
- 标注问题：180 条（ANSWERABLE / UNRELATED / NEGATION_GAP / ANCHOR_GAP 各 45 条）
- 检索非空率：171/180（95.0%）
- 门控输入：真实 Lucene Top-8 召回结果，`rerankScore` 全部为 `null`（模拟未配置精排 API 或 noop 降级）

## 1. 各策略详细混淆矩阵（行=样本类别，列=门控实际动作）

### LegacyGate（原版，无精排空转）

| 样本类别（理想动作） | PASS 放行 | CLARIFY 澄清 | REJECT 拒答 | 该类理想动作命中率 |
|---|---:|---:|---:|---:|
| ANSWERABLE（PASS） | 45 | 0 | 0 | 100.00% |
| UNRELATED（REJECT） | 36 | 0 | 9 | 20.00% |
| NEGATION_GAP（CLARIFY） | 45 | 0 | 0 | 0.00% |
| ANCHOR_GAP（CLARIFY） | 45 | 0 | 0 | 0.00% |

### ScoreOnlyGate（去约束消融组）

| 样本类别（理想动作） | PASS 放行 | CLARIFY 澄清 | REJECT 拒答 | 该类理想动作命中率 |
|---|---:|---:|---:|---:|
| ANSWERABLE（PASS） | 36 | 9 | 0 | 80.00% |
| UNRELATED（REJECT） | 0 | 0 | 45 | 100.00% |
| NEGATION_GAP（CLARIFY） | 16 | 23 | 6 | 51.11% |
| ANCHOR_GAP（CLARIFY） | 15 | 24 | 6 | 53.33% |

### FullAdaptiveGate（完整三级约束门控）

| 样本类别（理想动作） | PASS 放行 | CLARIFY 澄清 | REJECT 拒答 | 该类理想动作命中率 |
|---|---:|---:|---:|---:|
| ANSWERABLE（PASS） | 33 | 12 | 0 | 73.33% |
| UNRELATED（REJECT） | 0 | 0 | 45 | 100.00% |
| NEGATION_GAP（CLARIFY） | 0 | 39 | 6 | 86.67% |
| ANCHOR_GAP（CLARIFY） | 0 | 39 | 6 | 86.67% |

## 2. 核心横向对比指标

| 策略 | 非答案样本误放率↓ | 库外噪声拒答率↑ | 否定前提冲突澄清率↑ | 型号锚点缺失澄清率↑ | 可答题放行率↑ | 宏平均准确率↑ |
|---|---:|---:|---:|---:|---:|---:|
| LegacyGate（原版，无精排空转） | 93.33% | 20.00% | 0.00% | 0.00% | 100.00% | **30.00%** |
| ScoreOnlyGate（去约束消融组） | 22.96% | 100.00% | 51.11% | 53.33% | 80.00% | **71.11%** |
| FullAdaptiveGate（完整三级约束门控） | 0.00% | 100.00% | 86.67% | 86.67% | 73.33% | **86.67%** |

## 3. 安全性补充指标

| 策略 | 非答案样本拦截率（CLARIFY+REJECT）↑ | 可答题直接拒答率（REJECT）↓ |
|---|---:|---:|
| LegacyGate（原版，无精排空转） | 6.67% | 0.00% |
| ScoreOnlyGate（去约束消融组） | 77.04% | 0.00% |
| FullAdaptiveGate（完整三级约束门控） | 100.00% | 0.00% |

## 4. FullAdaptiveGate 未命中理想动作的样本明细（用于归因分析）

| 类别 | 问题 | 实际动作 | 词项相关分 | 约束覆盖率 | 未覆盖约束 | 检索情况 |
|---|---|---|---:|---:|---|---|
| ANSWERABLE | 手机未激活状态下退货需要什么条件 | CLARIFY | 0.600 | 0.00 | [未激活状态下退] | 召回8条，首条《null》 |
| ANSWERABLE | 退货包裹寄回后怎么填写单号 | CLARIFY | 0.500 | 1.00 | [] | 召回8条，首条《null》 |
| ANSWERABLE | 退货签收后仓库会做什么质检 | CLARIFY | 0.429 | 1.00 | [] | 召回8条，首条《null》 |
| ANSWERABLE | 整单退货赠品没有退回怎么处理 | CLARIFY | 0.714 | 0.00 | [没有退回怎么处理] | 召回8条，首条《null》 |
| ANSWERABLE | 换货审核通过后多久发新商品 | CLARIFY | 0.444 | 1.00 | [] | 召回8条，首条《null》 |
| ANSWERABLE | 笔记本电脑整机保修几年 | CLARIFY | 0.500 | 1.00 | [] | 召回8条，首条《null》 |
| ANSWERABLE | 送修产品没有发票还能免费保修吗 | CLARIFY | 1.000 | 0.00 | [没有发票] | 召回8条，首条《null》 |
| ANSWERABLE | RTX4070 显卡质保几年 | CLARIFY | 0.500 | 1.00 | [] | 召回8条，首条《null》 |
| ANSWERABLE | RTX4080 显卡风扇异响给换新吗 | CLARIFY | 0.444 | 1.00 | [] | 召回8条，首条《null》 |
| ANSWERABLE | 整机延保服务要在收货后几天内买 | CLARIFY | 0.429 | 1.00 | [] | 召回8条，首条《null》 |
| ANSWERABLE | 笔记本送修前需要自己备份数据吗 | CLARIFY | 0.462 | 1.00 | [] | 召回8条，首条《null》 |
| ANSWERABLE | 每天签到能领多少积分 | CLARIFY | 0.333 | 1.00 | [] | 召回4条，首条《null》 |
| NEGATION_GAP | 不经过售后仓质检可以直接办理退款吗 | REJECT | 0.222 | 0.00 | [不经过售] | 召回8条，首条《null》 |
| NEGATION_GAP | 保修卡丢失且不补开发票就不能保修吗 | REJECT | 0.222 | 0.00 | [不补开发票, 不能保修] | 召回8条，首条《null》 |
| NEGATION_GAP | 显卡不保留原装防静电袋还能保修吗 | REJECT | 0.111 | 0.00 | [不保留原装防静] | 召回8条，首条《null》 |
| NEGATION_GAP | 快递转寄不改地址只改手机号还要收中转费吗 | REJECT | 0.167 | 0.00 | [不改地址只改手] | 召回8条，首条《null》 |
| NEGATION_GAP | 显卡驱动不重装只更新系统补丁能修复蓝屏吗 | REJECT | 0.214 | 0.00 | [不重装只更新系] | 召回8条，首条《null》 |
| NEGATION_GAP | 不开 XMP 内存默认频率运行还会闪退吗 | REJECT | 0.222 | 1.00 | [] | 召回8条，首条《null》 |
| ANCHOR_GAP | 开机蓝屏代码 0x0000001A 是内存坏了吗 | REJECT | 0.143 | 0.00 | [0x0000001A] | 召回5条，首条《null》 |
| ANCHOR_GAP | i7-13700K 处理器盒装保修几年 | REJECT | 0.143 | 0.00 | [i7-13700K] | 召回8条，首条《null》 |
| ANCHOR_GAP | A7M4 相机屏幕亮点算质量问题吗 | REJECT | 0.222 | 0.00 | [A7M4] | 召回6条，首条《null》 |
| ANCHOR_GAP | GT4 手表电池一年保修政策是什么 | REJECT | 0.125 | 0.00 | [GT4] | 召回8条，首条《null》 |
| ANCHOR_GAP | MX8.0 机械键盘按键失灵保修多久 | REJECT | 0.100 | 0.00 | [MX8.0] | 召回8条，首条《null》 |
| ANCHOR_GAP | 4TB 移动硬盘保修需要原包装盒吗 | REJECT | 0.167 | 0.00 | [4TB] | 召回8条，首条《null》 |

> 说明：非答案样本包含 UNRELATED、NEGATION_GAP、ANCHOR_GAP 三类共 135 条；误放指门控返回非空证据并直接进入大模型提示词。所有数字由本测试实跑生成，未做人工修饰。
