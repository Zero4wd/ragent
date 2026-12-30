# Redis 数据结构与适用场景

> 语料来源：本项目原创整理的计算机基础知识点笔记（非转载第三方版权内容），用于检索与评测实验。

## String 底层 SDS 与适用场景

Redis 的 String 类型底层采用简单动态字符串（SDS, Simple Dynamic String）而非 C 原生字符数组，SDS 头部保存长度 len、剩余可用空间 alloc 和编码 flags，获取字符串长度复杂度为 O(1)、通过预分配空间减少追加操作的内存重分配且二进制安全（允许包含空字符）。String 适合缓存序列化后的 JSON 对象、计数器（INCR/DECR 原子自增）、分布式锁占位和验证码存储，单 key 最大可存储 512MB。

## Hash 与 List 底层编码结构

Hash（哈希表）适合存储字段较多的结构化对象（如用户资料 hashKey=user:1001，field 为昵称/年龄），既避免频繁序列化整个大 JSON 又能单独修改单个字段；当元素少且字段值较小时底层用 listpack（早期 ziplist）紧凑存储，超过 hash-max-listpack-entries 或 size 阈值转为 hashtable。List 在 Redis 3.2 后底层采用 quicklist（由双向链表连接多个 listpack 节点组成），支持 LPUSH/RPOP 高效实现队列与栈、LPUSH+BRPOP 实现带阻塞的消息队列。

## Set 与 ZSet 的核心差异

Set（集合）存储无序且不重复的字符串元素，底层为 hashtable（纯整数且少时 intset），提供 SADD、SREM、SISMEMBER 以及交集 SINTER、并集 SUNION、差集 SDIFF 运算，适合标签去重、共同好友和随机抽奖。ZSet（有序集合）在 Set 基础上为每个 member 关联一个 double 类型 score 分数，底层编码为 listpack 或 skiplist（跳表）+ dict 组合，支持 ZRANGE/ZREVRANGE 按分数范围有序查询和 ZRANGEBYSCORE，适合排行榜、延迟任务队列（score 存时间戳）和带权重的热度排序。

## Redis 单线程为何仍然很快

Redis 核心命令执行阶段采用单线程模型（IO 多路复用线程处理 socket 读写），避免了多线程锁竞争与上下文切换开销。它快的根本原因还包括：数据主要驻留在内存中访问速度远高于磁盘；底层精心设计的数据结构（SDS、跳表、listpack）操作时间复杂度低；以及采用 I/O 多路复用（epoll/kqueue）让单个线程同时高效处理成千上万个连接事件。需要提醒的是 Redis 6.0 后引入了多线程 IO 读写与协议解析，但命令执行仍默认在主线程串行执行，因此执行 O(N) 大 key 慢命令依然会阻塞其他请求。
