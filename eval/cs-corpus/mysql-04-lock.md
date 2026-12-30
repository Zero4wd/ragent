# MySQL 锁机制与死锁排查

> 语料来源：本项目原创整理的计算机基础知识点笔记（非转载第三方版权内容），用于检索与评测实验。

## 行锁、间隙锁与 Next-Key Lock

InnoDB 的行级锁（Record Lock）锁的是索引记录而非物理行。在 REPEATABLE READ 隔离级别下为防止当前读幻读，InnoDB 引入间隙锁（Gap Lock，锁住索引记录之间的间隙不允许插入新值，间隙锁之间互不冲突）和 Next-Key Lock（临键锁，左开右闭区间即间隙加记录本身）。加锁基本原则是加在索引上而非主键表堆上，若查询条件无索引可用，InnoDB 会退化为全表扫描并对扫描到的聚簇索引记录加锁，造成锁范围急剧放大。

## 共享锁与排他锁及意向锁

共享锁（S 锁，读锁）允许多个事务同时持有读取同一数据，但阻塞他人加 X 锁；排他锁（X 锁，写锁）与任何其他 S/X 锁互斥。为了在行表共存场景快速判断表级加锁冲突，InnoDB 在表级引入意向锁（Intention Lock）：事务给某行加 S 锁前自动获取表级意向共享锁（IS），加 X 锁前自动获取表级意向排他锁（IX）。意向锁之间彼此兼容，只用于加速表锁加锁时的冲突检查，避免逐行扫描检查是否有行锁。

## MDL 元数据锁阻塞 DDL

MDL（Metadata Lock）是服务器层用于保护表结构元数据不被并发修改与查询破坏的锁。当某事务正在执行一个长时间未提交的查询时，它会持有该表的 MDL 共享读锁；此时若执行 ALTER TABLE 添加字段，DDL 请求获取 MDL 排他锁会被阻塞并进入等待队列，后续所有新的 SELECT 查询（即使普通读）也会被排在 DDL 后面的 MDL 队列阻塞，迅速打满连接池。执行 DDL 前必须检查 information_schema.metadata_locks 或使用在线 DDL 工具（如 gh-ost、pt-online-schema-change）。

## 死锁排查与 innodb_lock_waits

InnoDB 默认通过死锁检测器（wait-for graph 等待图环路检测）自动识别死锁并回滚代价较小（修改行数少）的事务，相关参数为 innodb_deadlock_detect（默认 ON）和 innodb_lock_wait_timeout（锁等待超时，默认 50 秒，超时只回滚最后一条 SQL 语句而非整个事务）。排查时可执行 SHOW ENGINE INNODB STATUS 查看 LATEST DETECTED DEADLOCK 段，或用 performance_schema.data_locks 与 data_lock_waits 查看当前锁持有者与被阻塞者关系。
