# JVM 内存区域划分

> 语料来源：本项目原创整理的计算机基础知识点笔记（非转载第三方版权内容），用于检索与评测实验。

## 程序计数器与虚拟机栈

JVM 运行时数据区中，程序计数器（Program Counter Register）是一块较小的内存空间，记录当前线程下一条要执行的字节码指令地址，线程私有且是唯一不会发生 OutOfMemoryError 的区域（执行本地 Native 方法时计数器值为空）。Java 虚拟机栈同样线程私有，方法调用时创建栈帧（Stack Frame）压栈，返回时出栈，每个栈帧包含局部变量表、操作数栈、动态链接和方法返回地址。局部变量表存放编译期可知的八大基本类型和对象引用，栈空间不足抛出 StackOverflowError。

## 堆内存与 Java 堆分配特点

Java 堆（Heap）是 JVM 管理的最大一块内存区域，由所有线程共享，几乎存放所有通过 new 创建的对象实例与数组（逃逸分析开启后部分对象可栈上分配或标量替换优化）。堆在逻辑上划分为新生代（Young Generation，含 Eden 区与两个 Survivor 区）和老年代（Old/Tenured Generation），物理上 JDK 8 之后可堆外连续内存不一定连续。当堆内存耗尽无法再分配新对象且垃圾回收无法腾出足够空间时抛出 java.lang.OutOfMemoryError: Java heap space。

## 方法区、元空间与运行时常量池

方法区是线程共享的逻辑内存区域，用于存储已被虚拟机加载的类型信息（类名、修饰符、字段、方法字节码）、常量、静态变量以及即时编译器（JIT）编译后的机器码。JDK 8 之前使用永久代（PermGen，位于堆内）实现，字符串常量池和静态变量在 JDK 7 起被移到堆中，容易触发 PermGen OOM；JDK 8 彻底移除永久代改用元空间（Metaspace），将类元数据移至本地原生内存（Native Memory），大小只受物理内存与 -XX:MaxMetaspaceSize 限制，但加载过多动态生成类（反射/代理热部署）仍会导致 Metaspace OOM。运行时常量池存放编译期生成的符号引用和字面量。

## 直接内存与对象访问定位

直接内存（Direct Memory）不属于 JVM 运行时数据区规范的一部分，是 Java 通过 NIO 的 ByteBuffer.allocateDirect 直接向操作系统申请的堆外内存（基于 Unsafe 或 Cleaner 回收），不受堆大小限制，在高性能网络 IO（如 Netty）中避免了堆内 buffer 到 native buffer 的额外拷贝，但分配与释放成本较高且默认受 MaxDirectMemorySize 约束。对象在堆中存储分对象头（Mark Word 存储哈希码、GC 分代年龄、锁状态标志；Klass Pointer 类型指针指向类元数据）、实例数据和对齐填充三部分，主流对象访问方式有使用句柄池（reference 存句柄）和直接指针（reference 直接存堆地址，HotSpot 默认采用，少一次间接寻址）。
