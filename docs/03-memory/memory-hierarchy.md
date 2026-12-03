---
outline: 2
---

<script setup>
import MicroarchDiagram from "../.vitepress/theme/MicroarchDiagram.vue"
</script>

# 1.3 · 数据路径、缓存与同步

在 1.1 的向量加法中，CPU 把数组 A、B 复制到 DCU，然后启动 Kernel。拿线程 7 举例，它从设备数组读取 `A[7]` 和 `B[7]`，把两个值放进寄存器，算完再写到 `C[7]`。这一节沿着这三个数走一遍，再看相邻线程需要互相传数据时要做什么。

## 1. 数据分别放在哪里

| 位置 | 用向量加法理解 | 谁决定放什么 |
|---|---|---|
| 主机内存 | CPU 初始化的 `a`、`b` 和最终用来校验的 `c` | Host 程序分配，`hipMemcpy` 在主机和设备之间复制 |
| 设备全局内存（本例由 HBM 显存提供） | `hipMalloc` 分配的设备端 A、B、C 数组，可被各 Block 访问 | 程序分配数组，通过全局地址访问 |
| L1 / L2 缓存 | 读 `A[7]` 时，硬件可能从已经缓存的数据中取值。L1 靠近 CU，L2 可服务多个 CU | 硬件根据访问路径和缓存策略管理 |
| 寄存器 | 线程 7 加载到的两个输入和加法结果可暂存在自己对应的 VGPR lane 位置，数组基地址等统一值可用 SGPR | 编译器按数据和指令分配 |
| LDS（片上共享存储） | 向量加法各算各的。若线程 7 要把自己的值交给同一 Block 的线程 8，可以用 `__shared__` 数组暂存 | Kernel 决定谁写、谁读，以及何时同步 |

这里的“全局内存”描述程序用什么地址访问数组。一次全局加载能否由缓存直接响应，要看当时的访问情况。LDS 则有程序明确指定的读写位置，同一个 CU 上的不同 Block 各用自己的 LDS 分配区。

::: info 单位约定

本站容量一律采用二进制单位（`1 KiB = 1024 B`，`1 MiB = 1024 KiB`）；带宽与算力遵循行业习惯采用十进制单位（`1 GB/s = 10⁹ B/s`，`1 TFLOPS = 10¹² FLOPs/s`）。

:::

<MicroarchDiagram kind="pyramid" />

<MicroarchDiagram kind="memory" />

## 2. 从全局地址到加法 {#跟一条加载指令}

先看一行 HIP 代码 `c[i] = a[i] + b[i]`。按 [1.1 的命令](../01-overview/software-stack.md#动手运行)编译后，在 BW100 的设备汇编里可以沿着寄存器找这五步。以下片段省略了地址计算等指令。

```asm
global_load_dword  v4, v[2:3], off
; 此处省略了为第二个输入数组计算地址的指令，v[2:3] 已更新
global_load_dword  v2, v[2:3], off
s_waitcnt vmcnt(0)
v_add_f32_e32      v2, v4, v2
global_store_dword v[0:1], v2, off
```

1. 两条 `global_load_dword` 分别读取 A、B，把结果带回 `v4`、`v2`。每个有效 lane 都有自己的数据。
2. `s_waitcnt vmcnt(0)` 等这个 wave 的相关向量访存完成。发出加载指令到数据可用之间有一段时间。
3. `v_add_f32_e32` 读取这两个值，把加法结果放回 `v2`，`global_store_dword` 再把它写到 C。

回到线程 7。主机把 A 初始化为下标，把 B 初始化为下标的两倍，因此这两个输入是 7 和 14。等它们到齐后，加法得到 21，写回 C[7]。沿着汇编可以确定数据进入哪个寄存器；要知道加载可能在哪一级缓存命中，还要看设备和访问方式。

像这样按 lane 访问数组的加载称为向量访存（VMEM）。如果编译器能证明一个地址和结果由整个 wave 共用，也可使用标量访存（SMEM），例如 E06 的 `s_load_dword`。想练习跟踪指令，可以在 1.1 生成的设备端 `.s` 中圈出两次加载的目标寄存器，再看加法是否读取了它们。

## 3. BW100 的 L1 和 L2 有多大

在 **BW100（gfx936）、DTK 26.04** 上，`rocminfo` 的 BW100 设备条目打印 `L1: 32 KB` 和 `L2: 8192 KB`。按二进制单位写就是 **32 KiB** 和 **8 MiB**。其中 L2 也与 [HIP 设备属性记录](../baselines/bw100-gfx936.md)一致。

`rocminfo` 的摘要每层只显示一个数。再看 Linux KFD 驱动（向运行时提供设备拓扑）的缓存明细，可以看到一级缓存分了几类。

| BW100 驱动报告 | 每条记录的容量 | 条目数 |
|---|---:|---:|
| L1 数据缓存 | 32 KiB | 64 |
| L1 数据缓存 | 16 KiB | 64 |
| L1 指令缓存 | 32 KiB | 64 |
| L2 数据缓存 | 8 MiB | 1 |

指令缓存服务取指，数据缓存服务数据读取。L1 表中的容量对应单条拓扑记录。驱动在这里将两类 L1 都标为数据缓存，结合 E06 实测与常见的 GCN/CDNA 架构设计，这两类一级数据缓存正好分别对应：**16 KiB 标量 L1（sL1 / sCache，服务 `s_load_dword` 等标量访存）** 与 **32 KiB 向量 L1（vL1 / TCP，服务 `global_load_dword` 等向量访存）**。工作集的转折也会随地址间距变化，缓存的共享范围和替换行为仍以对应架构手册和专项对照为准。[KFD 拓扑实现](https://kernel.googlesource.com/pub/scm/linux/kernel/git/torvalds/linux/+/69050f8d6d075dc01af7a5f2f550a8067510366f/drivers/gpu/drm/amd/amdkfd/kfd_topology.c#1618) · [E06 完整结果](../labs/lab08-memory-latency-ladder.md)

BW100 的 HIP 设备属性另有一个 **每 Block 最多 64 KiB LDS** 的报告值。LDS 是第 1 节里给线程交换数据的共享空间，这个上限和上表的缓存容量是两项不同的设备属性。[HIP 设备属性探测源码](https://github.com/mantuoluozk/dcu-microarch-guide/blob/main/experiments/01_device_info_and_isa.hip)

::: details 查看自己机器的缓存报告

先运行 `rocminfo`，找到 `Marketing Name` 为 BW100 且 `Name` 为 gfx936 的设备条目，查看 `Cache Info`。要看驱动明细，把下面的 8 换成同一条目里显示的 `Node` 编号。这个步骤适用于能访问该拓扑的 Linux DTK 环境。

```bash
rocminfo
node=8
grep -h -E '^(level|size|type) ' /sys/class/kfd/kfd/topology/nodes/"$node"/caches/*/properties |
  paste - - - | sort | uniq -c
```

每行开头是同类记录的数量，`level` 是缓存级别，`size` 在此报告以 KiB 计。`type 9` 对应设备数据缓存，`type 10` 对应设备指令缓存。

:::

## 4. 谁在等什么 {#区分三种等待}

假设一个 128 线程的 Block 要交换数据。在 BW100 上，线程 0 和线程 64 属于不同 wave。让每个线程先写入自己的 `tile[threadIdx.x]`，全 Block 一起执行 `__syncthreads()`，之后线程 64 才能读线程 0 写的 `tile[0]`。同一个 Block 的线程需要到达同一个屏障，尾部线程也要参与同步，可用条件控制屏障前后的读写。

| 谁在等 | 等什么 | 在本节的例子 |
|---|---|---|
| 一个 wave | 自己已经发出的异步访存完成 | `s_waitcnt vmcnt(0)` 等全局访存（VMEM）；`s_waitcnt lgkmcnt(0)` 等 LDS 与标量访存（SMEM） |
| 同一个 Block 的线程 | 其他线程到达共同的同步点，以便安全读取这轮写入的数据 | 写 LDS 后执行 `__syncthreads()`，再读另一 wave 写的数据 |
| CPU 上的 Host | 已提交的设备工作完成 | 1.1 中，`hipDeviceSynchronize()` 返回后，Host 复制 C 回来校验 |

::: tip 两条写算子最常遇到的底层机制：`s_waitcnt` 流水重叠 与 L1 一致性边界

1. **双缓冲软件流水线的本质就是推迟 `s_waitcnt`：** GPU 的全局加载和 LDS 读取都是**异步发射**的。高性能 GEMM / Attention 会趁第 $k$ 轮矩阵计算正在执行时，提前发射第 $k+1$ 轮的 `global_load`，等算完再执行 `s_waitcnt vmcnt(1)`（允许最新 1 笔加载继续在途飞行），把几百周期的显存延迟“藏”在计算背后。
2. **不同 CU 的 L1 通常不自动保持一致性：** `__syncthreads()` 只保证同一 Block 内线程可见。如果两个不同 Block（可能跑在不同 CU 上）需要通过全局内存交换信号量或累加结果，不能依赖各自私有的向量 L1，而必须经由**全卡共享的 L2 Cache**（例如使用全局原子操作或绕过 L1 的缓存策略）。

:::

<MicroarchDiagram kind="pipeline" />

同一 wave 内交换值还可以用 Shuffle，例如 `__shfl_down`。需要把 Block 内所有 wave 的结果汇总时，可以先各 wave 自己规约，再通过 LDS 和 Block 屏障合并。[E05 Wave Shuffle 实验](../labs/lab05-wave-shuffle-reduction.md)

## 5. 动手实战 · 看数据变多后加载何时变慢

这个小实验让一个线程沿一组打乱顺序的地址反复读取，每次读到的值是下一次要访问的位置。后一跳必须等待前一跳。我们只改这组数据占用的地址范围，观察完成一跳平均要等多久。这里的**工作集**就是这些地址所覆盖的范围。

在 BW100 的 DTK 环境中，从仓库根目录运行。

```bash
cd experiments
hipcc -O3 -std=c++17 --offload-arch=gfx936 07_memory_latency_ladder.hip -o 07_memory_latency_ladder
./07_memory_latency_ladder 16 42 64 scalar
./07_memory_latency_ladder 24 42 64 scalar
./07_memory_latency_ladder 32 42 64 lane
./07_memory_latency_ladder 48 42 64 lane
```

第一个参数是工作集大小（KiB），`42` 固定地址随机顺序的种子，`64` 是节点间距（字节）。`scalar` 和 `lane` 分别让编译器生成标量和向量加载。每个配置输出五轮，比较最后一列 `clock64_ticks_per_hop` 的中位数。

| 路径 | 小工作集 | 较大工作集 | BW100 复测中位数 |
|---|---:|---:|---:|
| 标量加载 | 16 KiB | 24 KiB | 约 58 → 220 tick/跳 |
| 向量加载 | 32 KiB | 48 KiB | 约 153 → 285 tick/跳 |

没有卡时也可以读上表。先比较**同一行**的两个数，再把变慢前的工作集大小和驱动报告对照。稳定的延迟上升提示原来能更快取得的数据现在更难复用。每跳也包含循环和地址计算开销，读数会随设备配置变化。这个实验问的是等一次读取要多久。若要看许多线程一起工作时每秒能搬多少字节，可以做 E01 的带宽实验。[E06 完整扫点和源码](../labs/lab08-memory-latency-ladder.md) · [E01 带宽实验](../labs/lab01-memory-coalescing.md)

## 6. 写高性能 Kernel 绕不开的三大访存优化

读懂上面的存储层级后，实际写算子最先碰到的性能差距几乎都来自这三点：

1. **合并访存（Memory Coalescing）：** 看同一个 wave 的 64 个相邻 lane 是否访问相邻地址。Lane 0–3 读 `a[0..3]`，硬件可以把它们合并成极少数连续 Cache Line 事务；一旦跨步访问，带宽会断崖式暴跌（E01 中 `stride 1 → 32` 从 `530.35 GB/s` 跌至 `33.62 GB/s`）。
2. **向量化访存（`float4` / 128-bit）：** 看单个 lane 的一条指令能搬多少字节。满足对齐条件且编译为 `global_load_dwordx4` 时，搬运同样数据只需 `1/4` 的访存指令，E01 实测从 `1094.63` 提速到 **`1367.01 GB/s`**。[E01 两组对照](../labs/lab01-memory-coalescing.md)
3. **消除 LDS Bank Conflict：** LDS 通常按 32 个 4 字节宽度的 Bank 交叉编址（`Bank = (字节地址 / 4) % 32`）。若 32 个线程同时读同一 Bank 的不同地址（例如按列读 `float tile[32][32]`），访问会被迫串行，E02 实测慢约 **3.97 倍**。工业界常用 **Padding（`[32][33]`）** 或零额外空间开销的 **XOR Swizzle（`tile[row][col ^ row]`）** 将冲突计数彻底清零（多 lane 读同一地址时硬件可广播，不构成冲突）。[E02 LDS 实测](../labs/lab02-lds-bank-conflict.md)

<MicroarchDiagram kind="swizzle" />

## 7. 思考题

Wave A 写 LDS，Wave B 读这批数据。如果只让 Wave A 等待自己的写操作完成，Wave B 什么时候才可以安全读？

::: details 查看答案

Wave B 可能比 Wave A 更早到达读取位置。让同一 Block 的所有线程在写入后执行 `__syncthreads()`，再开始读取，就能协调读写双方。

:::

[继续 1.4 · CU 如何减少等待造成的空闲](../04-scheduling/occupancy-and-roofline.md)
