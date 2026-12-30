# JVM 调优与 OOM 排查

> 语料来源：本项目原创整理的计算机基础知识点笔记（非转载第三方版权内容），用于检索与评测实验。

## 常见 JVM 内存与 GC 参数

生产环境常用 JVM 参数：-Xms 与 -Xmx 分别设置堆初始容量和最大容量，生产通常将两者设为相等以避免运行期堆动态扩缩容带来的性能抖动；-Xmn 设置新生代大小（不推荐在 G1 下强制固定，以免抑制 G1 自适应调节停顿目标）或 -XX:NewRatio 设置老年代与新生代比例；-XX:+UseG1GC 指定 G1 收集器；-XX:MaxGCPauseMillis 设置期望的最大 GC 停顿目标（软目标非绝对保证）；-XX:+HeapDumpOnOutOfMemoryError -XX:HeapDumpPath=/path 在发生 OOM 时自动生成堆转储文件供事后分析。-Xss 调整单个线程栈大小（过小易 StackOverflowError，过大限制线程创建总数）。

## 四种常见 OOM 异常及成因

不同 OOM 的 message 指向不同内存区域，定位思路不同：Java heap space 表示堆内对象过多或内存泄漏（如静态集合 Map/List 只增不减、数据库一次查询几百万行未分页）；Metaspace 表示元空间满了（动态生成类过多、热部署框架反复 redeploy 产生大量新 ClassLoader 无法卸载）；Direct buffer memory 表示直接内存耗尽（ByteBuffer.allocateDirect 分配过多或 Netty 堆外内存泄漏）；GC overhead limit exceeded 表示 GC 开销超限（JVM 花费 98% 以上时间在垃圾回收却只能回收不到 2% 的堆空间，系统濒临崩溃且回收无效）。此外还有 unable to create native thread（线程创建过多超出系统限制）。

## 内存泄漏的定位流程与工具

定位 Java 内存泄漏标准流程：先用 jstat -gcutil 间隔 1s 观察堆内存曲线是否在 Full GC 后仍持续阶梯式上涨（老年代回收后占用基线不断抬升即疑似泄漏），再使用 jmap -histo:live <pid> 查看存活对象实例数和占用字节排行定位异常类；关键步骤是用 jmap -dump:format=b,file=heap.hprof <pid> 或 MAT（Eclipse Memory Analyzer）打开堆快照，通过 Dominator Tree（支配树）找出保留堆（Retained Heap）最大的对象，并用 Path to GC Roots（排除弱/软引用）查看是什么 GC Roots 链条在阻止其回收（常见如未关闭 ThreadLocal、静态缓存无上限、连接未 close）。

## CPU 飙高与频繁 Full GC 排查

Java 进程 CPU 占用率 100% 时，先用 top 找到占用最高的 Java 进程 PID，再 top -Hp <pid> 找出最耗 CPU 的具体线程 TID，将十进制 TID 转为十六进制（printf %x <TID>），最后执行 jstack <pid> | grep -A 30 <hex_tid> 查看该线程当前调用的 Java 堆栈定位死循环或频繁正则计算代码。若怀疑频繁 GC 导致 CPU 高，执行 jstat -gcutil <pid> 1000 观察 YGC/FGC 次数与耗时，若老年代占用极高（如 99%）且 Full GC 后降不下来，优先 dump 堆分析是否老年代存在大对象或内存泄漏；若是请求瞬时流量增大则结合限流与扩容处理。
