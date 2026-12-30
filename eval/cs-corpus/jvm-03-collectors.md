# 垃圾收集器 G1 与并发标记

> 语料来源：本项目原创整理的计算机基础知识点笔记（非转载第三方版权内容），用于检索与评测实验。

## Serial、Parallel 与 CMS 特点

Serial 收集器是单线程、使用 STW（Stop The World，暂停所有用户线程）方式的收集器，新生代用复制算法，简单高效，适合客户端小内存应用；Parallel Scavenge 关注吞吐量（用户代码运行时间占总时间的比例），通过自适应调节策略常用于后台计算型服务。CMS（Concurrent Mark Sweep）是老年代收集器，目标获取最短回收停顿时间，流程分为初始标记（STW，仅标记 GC Roots 直接关联对象很快）、并发标记（与用户线程并发遍历对象图，耗时最长）、重新标记（STW 修正并发标记期间变动的引用）、并发清除。CMS 使用标记-清除算法会产生浮动垃圾（Concurrent Mode Failure 空间分配担保失败时退化为 Serial Old 单线程压缩，造成长时间 STW）。

## G1 收集器的 Region 分区思想

G1（Garbage First）面向服务端多核大内存机器，不再物理隔离连续的新生代和老年代空间，而是把整个 Java 堆划分为多个大小相等的独立 Region（默认约 2048 个，大小 1MB 到 32MB 之间取 2 的幂），每个 Region 可逻辑扮演 Eden、Survivor 或 Old 角色，另有专门存放大对象的 Humongous Region（超过 Region 一半大小的对象直接分配于此，避免频繁在新生代间复制）。G1 维护优先级列表（Collection Set）跟踪各 Region 回收价值（回收获得的空间大小与所需时间之比），在允许停顿时间内优先回收收益最大的多个 Region（Garbage First 命名由来）。

## G1 的垃圾回收阶段

G1 的收集周期包含 Young GC 和 Mixed GC。Young GC（年轻代回收）在 Eden 空间耗尽时触发，STW 将 Eden 和 Survivor 存活对象复制到新的 Survivor 或晋升 Old Region。当堆内存占用达到参数 IHOP（InitiatingHeapOccupancyPercent，默认约 45%）阈值时启动并发全局标记周期：初始标记（STW，标记根直接可达对象）、根区域扫描、并发标记（标记老年代存活对象并处理 SATB 快照）、重新标记（最终 STW 确认标记完成）和清理阶段（清理空 Region 并统计各 Region 存活对象）。后续 Mixed GC 会同时回收部分老年代 Region 与所有年轻代 Region。

## ZGC 与 Shenandoah 低延迟特性

传统收集器在并发标记后仍需 STW 进行对象移动压缩，随着堆增大和对象增多停顿时间难以压缩到毫秒级。ZGC（JDK 11 引入，JDK 17/21 持续增强）是一款以超低停顿为目标的收集器，采用染色指针（Colored Pointers，将对象存活阶段等标记信息直接存在指针地址位元中）和读屏障（Load Barriers），通过并发标记、并发转移（Relocation）和对象引用指针自修复（自愈指针）技术，把停顿控制在十毫秒甚至亚毫秒级别（官方目标 <1ms~10ms，与堆大小无关），支持 TB 级堆，适用于金融交易、实时推荐等对尾延迟敏感的业务。
