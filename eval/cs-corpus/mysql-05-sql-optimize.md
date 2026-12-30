# SQL 执行与慢查询优化

> 语料来源：本项目原创整理的计算机基础知识点笔记（非转载第三方版权内容），用于检索与评测实验。

## 一条 SQL 查询的执行流程

以 select 语句为例：连接器负责建立连接与管理权限认证；分析器（Parser）做词法分析提取表名、字段和语法树解析（Syntax Analysis）检查 SQL 语法合法性；优化器（Optimizer）基于统计信息决定使用哪个索引、表连接驱动顺序与 Join 算法，生成执行计划；执行器（Executor）调用 InnoDB 存储引擎接口逐行获取满足条件的记录，server 层再做聚合、排序和 LIMIT 处理。开启慢查询日志时，需经过慢查询阈值判断并在语句执行结束后记录。

## EXPLAIN 关键字段解读

EXPLAIN 执行计划重点关注 type 列，从差到好大致为 ALL（全表扫描）、index（全索引扫描）、range（索引范围扫描）、ref（非唯一索引等值匹配）、eq_ref（唯一索引等值连接）、const/system（常量单行匹配）。key 显示实际使用的索引（NULL 表示未走索引），rows 是优化器估算扫描行数（非精确值），Extra 列若出现 Using filesort 说明排序无法利用索引顺序而需额外排序文件、Using temporary 表示使用了临时表（常见于 GROUP BY 未走索引），而 Using index 则表示命中覆盖索引无需回表。

## 深分页性能瓶颈与优化

形如 SELECT * FROM t ORDER BY id LIMIT 1000000, 20 的深分页查询，MySQL 需要先扫描并回表处理前 1000020 行再丢弃前 100 万行，偏移量越大扫描回表开销越线性增长。常用优化有两种：一是延迟关联（先用覆盖索引查出主键再回表，SELECT a.* FROM t a JOIN (SELECT id FROM t LIMIT 1000000,20) b ON a.id=b.id）；二是游标分页（记住上一页最后一条 id，WHERE id > last_id LIMIT 20，依赖索引范围扫描复杂度与页深无关）。游标方案要求结果集顺序连续唯一。

## 慢查询日志与索引优化边界

通过设置 slow_query_log=ON、long_query_time（秒）和 log_queries_not_using_indexes 记录执行超时的 SQL，配合 mysqldumpslow 或 pt-query-digest 聚合分析按执行频次与总耗时排序找出最值得优化的 SQL。加索引并非越多越好：每增加一个二级索引都会增加 INSERT/UPDATE/DELETE 时的索引维护成本，占用更多 Buffer Pool 内存，并增加优化器选错索引的概率。因此应基于真实查询频率和选择性（Cardinality/表行数，区分度越接近 1 越适合建索引）设计联合索引。
