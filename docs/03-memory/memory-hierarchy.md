---
outline: 2
pageClass: part-one
---

<script setup>
import TrialCompare from "../.vitepress/theme/TrialCompare.vue"
import MicroarchDiagram from "../.vitepress/theme/MicroarchDiagram.vue"
</script>

# 1.3 · 数据路径、缓存与同步

**加法只有一条，为什么还要花这么多时间读写数据？** 打开 1.1 生成的汇编，找到 `v_add_f32`。往前看有两条加载，往后看还有一条存储。每个有效线程做一次加法，就要读两个数、写一个数。三个数都是 32 位浮点数（FP32），合计 12 字节。

读写量相同，速度也可能差得很远。本节沿着线程 7 的数据看一次加载怎样完成，再把视野扩大到整个 wave，看看相邻线程选了哪些地址，以及我们能怎样改进它们的访问方式。

::: info 先认识这几个词

- **HBM** 高带宽显存。本例中，设备上的数组存放在这里。
- **L1** 靠近 CU 的一级缓存，可以保留最近用过的数据。
- **L2** 多个 CU 可以共享的二级缓存。
- **VGPR** 向量寄存器。加法从这里取数，也把结果写到这里。
- **LDS** 片上共享存储。同一个 Block 的线程可以用它交换数据。

:::

## 1. 数据分别放在哪里

在第一个示例中，线程 7 读到 `A[7] = 7`、`B[7] = 14`，写回 `C[7] = 21`。如果同事问你「这两个输入是从显存里读出来的吗」，先分清他想问的是哪件事。

1. **数组放在哪里？** 在 1.1 的程序里，CPU 准备好输入，`hipMemcpy` 把它们复制到设备上的数组。
2. **读的时候去哪里取？** 设备按地址发出请求。如果缓存里已经有这份数据，就有机会直接取到，这叫**缓存命中**。如果相应的缓存都没有，就需要从显存取。

| 位置 | 用向量加法理解 | 谁决定放什么 |
|---|---|---|
| 主机内存 | CPU 初始化的 `a`、`b` 和最终用来校验的 `c` | Host 程序分配，`hipMemcpy` 在主机和设备之间复制 |
| 设备全局内存（本例由 HBM 显存提供） | `hipMalloc` 分配的设备端 A、B、C 数组，可被各 Block 访问 | 程序分配数组，通过全局地址访问 |
| L1 / L2 缓存（BW100 摘要为 32 KiB / 8 MiB，详见第 3 节） | 读 `A[7]` 时，硬件可能从已经缓存的数据中取值。L1 靠近 CU，L2 可服务多个 CU | 硬件根据访问路径和缓存策略管理 |
| 寄存器 | 线程 7 加载到的两个输入和加法结果可暂存在自己对应的 VGPR lane 位置，数组基地址等统一值可用 SGPR | 编译器按数据和指令分配 |
| LDS（片上共享存储） | 向量加法各算各的。若线程 7 要把自己的值交给同一 Block 的线程 8，可以用 `__shared__` 数组暂存 | Kernel 决定谁写、谁读，以及何时同步 |

**看图时先找向量加法这条路。** 每个线程只用自己的输入，加载后就可以在寄存器里做加法。再看分块运算那条路。如果同一个 Block 有多个线程要复用这份数据，可以先把它写进 LDS。不同 Block 各有自己的 LDS 分配区。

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

先只看线程 7。把五条指令和刚才手算的三个数对在一起。

| 步骤 | 先看哪个操作 | 线程 7 发生了什么 |
|---|---|---|
| 1 | 第一条 `global_load_dword` | 请求读取 `A[7]`，返回的 7 放入 `v4` |
| 2 | 第二条 `global_load_dword` | 请求读取 `B[7]`，返回的 14 放入 `v2` |
| 3 | `s_waitcnt vmcnt(0)` | 等这个 wave 的相关访存完成，确保加法能用到两个输入 |
| 4 | `v_add_f32_e32 v2, v4, v2` | 把 7 和 14 相加，再把 21 写回 `v2` |
| 5 | `global_store_dword` | 把 `v2` 里的 21 写给 `C[7]` |

**为什么加法里出现两次 `v2`？** 这条指令把目标写在最前面。最右边的 `v2` 提供旧值 14，最左边的 `v2` 接收新值 21。等到 1.5 读矩阵乘加指令时，还会见到这种写法。

像这样按 lane 访问数组的加载称为向量访存（VMEM）。如果编译器能证明一个地址和结果由整个 wave 共用，也可使用标量访存（SMEM），例如 E06 的 `s_load_dword`。想练习跟踪指令，可以在 1.1 生成的设备端 `.s` 中圈出两次加载的目标寄存器，再看加法是否读取了它们。

## 3. BW100 的 L1 和 L2 有多大

::: info 单位约定

本站容量一律采用二进制单位（`1 KiB = 1024 B`，`1 MiB = 1024 KiB`）；带宽与算力遵循行业习惯采用十进制单位（`1 GB/s = 10⁹ B/s`，`1 TFLOPS = 10¹² FLOPs/s`）。

:::

在 **BW100（gfx936）、DTK 26.04** 上，`rocminfo` 的 BW100 设备条目打印 `L1: 32 KB` 和 `L2: 8192 KB`。按二进制单位写就是 **32 KiB** 和 **8 MiB**。其中 L2 也与 [HIP 设备属性记录](../baselines/bw100-gfx936.md)一致。

`rocminfo` 的摘要每层只显示一个数。再看 Linux KFD 驱动（向运行时提供设备拓扑）的缓存明细，可以看到一级缓存分了几类。

| BW100 驱动报告 | 每条记录的容量 | 条目数 |
|---|---:|---:|
| L1 数据缓存 | 32 KiB | 64 |
| L1 数据缓存 | 16 KiB | 64 |
| L1 指令缓存 | 32 KiB | 64 |
| L2 数据缓存 | 8 MiB | 1 |

**如何读这张表**　指令缓存服务取指。两类 L1 数据缓存的容量按单条记录列出，不能把 16 和 32 相加就说每个线程有 48 KiB 可用。

**实测和推断**　在 E06 的 64 B 间距实验里，标量加载从 16 到 24 KiB、向量加载从 32 到 48 KiB 时都变慢了。由此可以推测，16 KiB 与标量路径、32 KiB 与向量路径有关。驱动表只标了数据缓存，改变地址间距也会改变转折位置，具体对应关系和共享范围还需要额外证据。[KFD 拓扑实现](https://kernel.googlesource.com/pub/scm/linux/kernel/git/torvalds/linux/+/69050f8d6d075dc01af7a5f2f550a8067510366f/drivers/gpu/drm/amd/amdkfd/kfd_topology.c#1618) · [E06 完整结果](../labs/lab08-memory-latency-ladder.md)

BW100 的 HIP 设备属性另有一个 **每 Block 最多 64 KiB LDS** 的报告值。LDS 是第 1 节里给线程交换数据的共享空间，这个上限和上表的缓存容量是两项不同的设备属性。[HIP 设备属性探测源码](https://github.com/mantuoluozk/dcu-microarch-guide/blob/main/experiments/01_device_info_and_isa.hip)

### 查看自己机器的缓存报告

先运行 `rocminfo`，找到 `Marketing Name` 为 BW100 且 `Name` 为 gfx936 的设备条目，查看 `Cache Info`。要看驱动明细，把下面的 8 换成同一条目里显示的 `Node` 编号。这个步骤适用于能访问该拓扑的 Linux DTK 环境。

```bash
rocminfo
node=8
grep -h -E '^(level|size|type) ' /sys/class/kfd/kfd/topology/nodes/"$node"/caches/*/properties |
  paste - - - | sort | uniq -c
```

每行开头是同类记录的数量，`level` 是缓存级别，`size` 在此报告以 KiB 计。`type 9` 对应设备数据缓存，`type 10` 对应设备指令缓存。

## 4. 谁在等什么 {#区分三种等待}

刚才线程 7 等的是自己要用的两个数。现在换一个任务，让线程 64 读取线程 0 写进 LDS 的数据。它们分属两个 wave，线程 64 有可能先到读取位置。

只让线程 0 等自己的写入完成，能阻止线程 64 抢先读取吗？不能。这里需要两个 wave 共同经过一个同步点。HIP 里的 `__syncthreads()` 就是这样的 **Block 屏障**。把它放在写与读之间，整个 Block 的线程都到达后，大家才能继续执行。

| 谁在等 | 等什么 | 在本节的例子 |
|---|---|---|
| 一个 wave | 自己已经发出的异步访存完成 | `s_waitcnt vmcnt(0)` 等全局访存（VMEM）；`s_waitcnt lgkmcnt(0)` 等 LDS 与标量访存（SMEM） |
| 同一个 Block 的线程 | 其他线程到达共同的同步点，以便安全读取这轮写入的数据 | 写 LDS 后执行 `__syncthreads()`，再读另一 wave 写的数据 |
| CPU 上的 Host | 已提交的设备工作完成 | 1.1 中，`hipDeviceSynchronize()` 返回后，Host 复制 C 回来校验 |

**动手试一试**　设一个 Block 有 128 个线程。尾部只有前 40 个有输入，线程 64 还能读到线程 0 的值吗？下面假设 `count` 在 0 到 128 之间，`out` 至少有一个位置。

```cpp
__shared__ float tile[128];
int t = threadIdx.x;
tile[t] = t < count ? a[t] : 0.0f;
__syncthreads();
if (t == 64) out[0] = tile[0];
```

当 `count = 40` 时，线程 64 给自己的位置填 0，和大家一起经过屏障，再读线程 0 写入的 `a[0]`。如果把屏障放到 `if (t < count)` 里，只有部分线程到达，同步就不再可靠。跨 Block 交换数据时，可以把生产和消费拆成同一 stream 中依次提交的两个 Kernel。

::: tip 进阶阅读 · 怎样让加载和计算重叠

给两个数据块各留一个位置。第一块就绪后，一边算它，一边预取下一块。读取第二块前仍要确认它已就绪，覆盖第一块前也要确认旧数据已用完。`vmcnt(1)` 表示允许相关计数器还剩至多 1 个未完成项。能否安全使用某个寄存器，取决于具体指令的计数和完成顺序。

:::

<MicroarchDiagram kind="pipeline" />

::: warning 避坑：LDS 双缓冲不是“开了必赚”——盯紧 32 KiB 驻留悬崖

启用双缓冲会把每 Block 的 LDS 用量直接翻倍：`block_lds = stages × tile_size + fixed_workspace`。如果翻倍后越过了 **32 KiB**（单 CU 64 KiB 只能从 2 个 Block 跌成 1 个 Block）或把 VGPR 推到溢出，性能反而会倒退。在 **BW100（`gfx936`）** 的零溢出 FP32 GEMM 对照实测中：
- 低寄存器的单缓冲 + Padding（`8.5 KiB` LDS、`66` VGPR、`7 blk/CU`）跑出 **`1.060 ms`（`8.10 TFLOPS`，最快）**；
- 双缓冲恰好卡在 `32 KiB`（`2 blk/CU`）耗时 `1.949 ms`；而仅仅多加 `512 B` Padding 变成 `32.5 KiB`（`1 blk/CU`），即使零寄存器溢出，耗时也会立刻跳涨到 **`3.410 ms`（慢 `1.75×`）**。

:::

同一 wave 内交换值还可以用 Shuffle，例如 `__shfl_down`。需要把 Block 内所有 wave 的结果汇总时，可以先各 wave 自己规约，再通过 LDS 和 Block 屏障合并（BW100 实测 `Wave64 __shfl_down + LDS` 比纯 LDS 树规约快约 **1.81×**）。[E05 Wave Shuffle 实验](../labs/lab05-wave-shuffle-reduction.md)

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

把每组的五个读数从小到大排列，取第三个。先比较自己测出的两组标量结果，再比较两组向量结果。最后把变慢前的工作集大小和驱动报告对照。稳定的延迟上升提示原来能更快取得的数据现在更难复用。每跳也包含循环和地址计算开销，读数会随设备配置变化。这个实验问的是等一次读取要多久。若要看许多线程一起工作时每秒能搬多少字节，可以做 E01 的带宽实验。[E06 完整扫点和源码](../labs/lab08-memory-latency-ladder.md) · [E01 带宽实验](../labs/lab01-memory-coalescing.md)

## 6. 同样搬一组数，为什么有快有慢 {#_6-写高性能-kernel-绕不开的三大访存优化}

**先看相邻 lane 的地址。** Lane 0、1、2 连续读 `A[0]、A[1]、A[2]`，硬件有机会把多个请求合并。把步长改成 32，前三个地址变成 `A[0]、A[32]、A[64]`。取出的数一样多，地址却分散得多，这就是合并访存要关注的问题。

<TrialCompare experiment="E01" />

**再看每个 lane 一次搬多少。** 在另一组对照中，每个线程都复制四个 float。地址对齐并生成相应的宽指令时，`float4` 能一次搬 16 B。BW100 上，四次标量读写和一次 `float4` 读写分别测得 1094.63 和 1367.01 GB/s。这组实验的线程数与上方步长实验不同，请在各组内比较。[E01 两组对照](../labs/lab01-memory-coalescing.md)

**最后看 LDS 里有没有争用。** 可以把 Bank 看成能并行服务的存储分区。先看下图的四个 Bank。四个线程读同一列的不同地址，恰好都要找 Bank 0。把列号与行号做按位异或（XOR），让四个地址分到四个 Bank，就能避开这次冲突。

<MicroarchDiagram kind="swizzle" />

[E02 的 BW100 对照](../labs/lab02-lds-bank-conflict.md)用 32 个 Bank 建模。对齐的 float 数组从 Bank 0 开始时，元素下标对 32 取余就得到 Bank 编号。行跨度为 32 时，第 0 列的下标是 0、32、64……全落在 Bank 0。每行多留一个位置（Padding）后，下标变成 0、33、66……依次落在 Bank 0、1、2。32 路布局的只读循环耗时约为 1 路的 3.97 倍（高迭代压测下最高接近 9.84 倍），在这次测试中，Padding 和 XOR 两种布局的冲突计数都降到了 0。

::: tip 两条很容易忽略的实测访存细节（BW100 `gfx936`）

- **LDS 广播无冲突，且尽量用 `ds_read_b128`：** 当所有 lane 读**同一个 LDS 地址**时，硬件走 Broadcast 路径，实测与无冲突完全持平；同时把每次 LDS 读取从 32-bit（`ds_read_b32`）加宽到 128-bit（`ds_read_b128`），BW100 实测片上聚合带宽可从 `3.92 TB/s` 跃升至 **`18.39 TB/s`（快 `4.69×`）**。
- **保护 8 MiB L2，避免流式冷数据冲刷热点：** 当 Kernel 一边反复复用小块热点（如 `2 MiB` 激活/查找表），一边顺序流式扫描远大于 L2 的大权重（如 `64 MiB`）时，普通加载会把热点挤出 L2（BW100 实测耗时翻倍：`0.205 → 0.408 ms`）。对只用一次的大权重改用 `__builtin_nontemporal_load`（编译器生成带 `glc slc` 提示的 `global_load_dwordx4`），实测可将耗时拉回 **`0.326 ms`（提速 `1.25×`）**。

:::

### 把访存分析用回残差加法

现在拿 1.1 中的 128 行输入试一遍。单独做一次 FP32 加法，按程序需要的数据量计算，共读写 `128 × 4096 × 12 B = 6 MiB`。切换 Block 大小时，读写量保持不变。再看地址，三种配置里相邻 lane 都在访问相邻的 float。E01 里步长从 1 变成 32 的现象，在这个例子里也没有发生。

回到实际模型，如果加法后面紧跟着归一化，值得先看性能报告里它们是不是两个独立的 Kernel。假设加法结果只给下一步使用，融合就有机会省去一次中间数组的写入和读回。每个元素能少搬 `4 + 4 = 8 B`，这组输入就能少搬 **4 MiB 逻辑数据**。如果后面还有其他算子要用这份残差，就得把保留它的成本算回来。验证时应比较两步的总时间，并核对所有需要保留的输出。[E08 融合实验](../labs/lab06-triton-lightop-rmsnorm.md)

## 7. 思考题

Wave A 写 LDS，Wave B 读这批数据。如果只让 Wave A 等待自己的写操作完成，Wave B 什么时候才可以安全读？

::: details 查看答案

Wave B 可能比 Wave A 更早到达读取位置。让同一 Block 的所有线程在写入后执行 `__syncthreads()`，再开始读取，就能协调读写双方。

:::

从发出加载到拿到数据，中间隔了一段时间。线程 7 必须等，CU 在这段时间还能做什么？

[继续 1.4 · CU 如何减少等待造成的空闲](../04-scheduling/occupancy-and-roofline.md)
