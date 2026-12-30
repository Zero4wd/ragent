# MVCC 与 ReadView 机制

> 语料来源：本项目原创整理的计算机基础知识点笔记（非转载第三方版权内容），用于检索与评测实验。

## MVCC 实现依赖的底层结构

InnoDB 的 MVCC 通过行隐藏字段、undo log 版本链和 ReadView 三者配合实现，让普通 SELECT 快照读不加锁就能读取到一致性历史版本。每行记录包含隐藏的事务 ID（DB_TRX_ID，记录最近修改该行的事务编号）和回滚指针（DB_ROLL_PTR，指向该行上一个版本的 undo log 记录），另外还有一个隐藏 row_id 用于无主键表聚簇索引。每次修改都会写入 undo log 并通过 DB_ROLL_PTR 串联成由新到旧的版本链。

## ReadView 的四个核心字段

ReadView 是事务进行快照读时生成的一致性视图，主要包含四个关键字段：creator_trx_id（创建该 ReadView 的事务 ID）、m_ids（生成 ReadView 时系统中活跃且未提交事务的 ID 集合）、min_trx_id（m_ids 中的最小事务 ID）、max_trx_id（系统预分配给下一个新事务的 ID，即高水位）。版本链可见性规则：若版本 DB_TRX_ID < min_trx_id 说明修改事务已提交则可见；若大于等于 max_trx_id 则生成视图后才开启事务不可见；介于 min 与 max 之间时若不在 m_ids 中则已提交可见，否则不可见。

## RC 与 RR 下 ReadView 生成时机差异

READ COMMITTED 与 REPEATABLE READ 底层都复用同一套 ReadView 可见性算法，根本差异在于生成 ReadView 的时机。RC 隔离级别下每一次 SELECT 快照读都会重新生成一个新的 ReadView，因此其他事务只要在本条查询前提交，就能被读到，造成同事务内两次查询结果不同。RR 隔离级别下只在事务的第一次 SELECT 快照读时生成一次 ReadView，后续快照读复用该视图（除非执行 START TRANSACTION WITH CONSISTENT SNAPSHOT 显式启动），从而保证可重复读。

## 当前读与快照读的边界

普通的 SELECT（不加 FOR UPDATE / LOCK IN SHARE MODE）在 InnoDB 中是快照读，通过 MVCC 读取可见版本链不加行锁；而 SELECT ... FOR UPDATE、SELECT ... FOR SHARE（旧语法 LOCK IN SHARE MODE）、UPDATE、DELETE 和 INSERT 都属于当前读，读取记录的最新已提交版本并对命中的记录加锁（排他锁或共享锁），防止其他事务并发修改。在 RR 级别下当前读需要 Next-Key Lock（记录锁加间隙锁）来阻止幻读行被并发插入，单纯的快照读与当前读混用时也可能读到不一致结果。
