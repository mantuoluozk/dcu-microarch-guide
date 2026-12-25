---
outline: 2
pageClass: part-one
---

<script setup>
import WavePractice from "../.vitepress/theme/WavePractice.vue"
import MicroarchDiagram from "../.vitepress/theme/MicroarchDiagram.vue"
</script>

# 1.2 · CU、Wavefront 与计算路径

**每个线程都要检查边界，值得专门去掉这个判断吗？** 读上一节的代码时，你可能已经注意到，每次加法前都有一句 `if (i < count)`。在 1000 个元素的例子里，前 15 个 wave 的线程都通过了检查，只有最后一个 wave 出现了两种结果。

想判断这条分支的代价，我们得区分两件事。哪些线程会执行读写？编译器为了做这个选择，究竟生成了哪些指令？这一节先从 CU 内部看起，再用上一节留下的汇编核对。

::: info 先认识这几个词

- **CU** 计算单元。它为 Block 分配资源，安排各个 wave 执行。
- **寄存器** 指令存放输入和结果的地方。
- **ALU** 算术逻辑单元。它能做加法、比较等运算。
- **执行掩码** 一组开关，每一位决定对应的 lane 是否参与当前向量指令。

:::

## 1. CU 怎么组织执行

把最后一个 Block 展开。它的 256 个线程分成 4 个 wave，都在同一个 CU 上执行。虽然四组线程跑着同一段代码，它们的进度可以不同。

比如 Wave 0 刚发出读取 A、B 的请求，Wave 1 已经拿到了两个输入。此时 CU 里的**调度器**可以先把 Wave 1 的加法指令送去执行。这个动作叫**发射**。等 Wave 0 的数据返回，它也有机会继续。

调度器选好了要执行的指令，这条加法指令又从哪里拿到两个输入？

## 2. 先看寄存器，再看执行路径 {#cu-内各路径做什么}

回到 Block 0 的第一个 wave。Lane 0 要读 `A[0]`，Lane 1 要读 `A[1]`。两者用的是同一个数组，起始地址相同，读到的值却分别是 0 和 1。

**同一个寄存器编号能同时存下这两个值吗？** 看汇编里的 `v4`。它是向量寄存器的编号，Lane 0 和 Lane 1 在里面各有自己的位置。以后读到 `v4`，还要问一句「现在看的是哪个 lane？」

| 寄存器 | 谁用这份值 | 向量加法里的例子 |
|---|---|---|
| SGPR（标量通用寄存器） | 一个 wave 共用一份 | 整个 wave 统一的数组起始地址 |
| VGPR（向量通用寄存器） | 各个 lane 可以有不同的值 | 每个线程的下标、读到的数和加法结果 |

知道数据存在哪儿，再看哪条路径处理它。先找表中的 **VMEM** 和 **VALU**。VMEM 发出读取请求，数据回到 VGPR 后，VALU 做加法，最后再通过 VMEM 写回。实际分配哪些寄存器由编译器决定。

| 功能 | 主要职责 |
|---|---|
| **SALU**（Scalar Arithmetic Logic Unit，标量算术逻辑单元） | 处理 wave 级的标量运算和部分控制，例如统一的地址或循环状态。 |
| **VALU**（Vector Arithmetic Logic Unit，向量算术逻辑单元） | 对有效 lane 各自的数据运算，例如向量加法中的 FP32 加法。 |
| **VMEM**（Vector Memory Operations，向量访存） | 发出按 lane 的内存操作，例如读取 A、B 或写回 C。 |
| 特殊函数路径（常称 **SFU**，Special Function Unit） | 部分目标提供指数、倒数或平方根倒数等专门指令。具体映射看目标 ISA。 |

矩阵块的乘加还有专门的指令路径，称为 **MMAC**（Matrix Multiply-Accumulate），见 [1.5 MMAC](mmac.md)。

::: tip 写算子必知：VALU 上浮点计算与整数计算几乎不能“重叠隐藏”

不少有其他 GPU 经验的读者会默认：循环里的整数地址计算（`IMAD` / `IADD`）可以藏在浮点 `FMA` 的执行空隙里“白嫖”。但在 **BW100（`gfx936`）** 上实测 `8× FP32 FMA`（`2.339 ms`）与 `8× INT32 IMAD`（`3.298 ms`）混跑，实测耗时 **`5.587 ms`**——相当于 **99.1% 完全串行**（`FMA + IADD` 也达 **98.1% 串行**）。因此写热循环时，要尽量把与线程无关的公共地址偏移提到循环外或交给 `SALU` / `SGPR`，不要指望 VALU 自动把整数开销隐藏掉。

:::

<MicroarchDiagram kind="compute" />

## 3. SIMT 与 SIMD 对应哪一层

- **SIMT**（Single Instruction, Multiple Threads，单指令多线程）描述编程模型。HIP 里每个线程有自己的编号和数据，硬件把同一个 wave 中参与的线程组织在一条指令流中。
- **SIMD**（Single Instruction, Multiple Data，单指令多数据）描述执行方式。一条指令对多份数据做同一种操作。向量加法里，参与的 lane 执行同一种加法，各自用自己的操作数。

现在用这两个视角看同一个例子。写代码时，每个线程都执行 `if (i < 1000)`。换到硬件的视角，最后一组 64 个线程一起比较，结果却有真有假。

**先找两个相邻线程。** Block 3 从 768 开始，前三个 wave 占了 `3 × 64 = 192` 个位置。最后一个 wave 的起点就是 `768 + 192 = 960`。

| 全局下标 i | 块内线程号 | wave 内的位置 | i < 1000 |
|---|---|---|---|
| 999 | 999 − 768 = 231 | 999 − 960 = 39 | 通过 |
| 1000 | 1000 − 768 = 232 | 1000 − 960 = 40 | 越界 |

换成任意一维 Block，也能从块内线程号算出这两个编号。`threadIdx.x / warpSize` 取整数商得到 wave 编号，`threadIdx.x % warpSize` 取余数得到 lane 编号。例如 `231 = 3 × 64 + 39`，所以块内线程 231 属于 Wave 3 的 Lane 39。

## 4. 尾部 wave 如何处理不同条件 {#一个-wave-怎么执行}

在 1.1 的最后一个 wave 中，40 个 lane 的索引满足 `i < count`。同一 wave 中条件不同时，参与向量指令的 lane 可由执行掩码控制。

**动手试一试**　把掩码想成一排开关，每个 lane 对应一位。先选「检查前」，再选「i < 1000」。在 Lane 39 和 40 之间切换，找出第一个被关掉的位置。

<WavePractice mode="mask" />

| 名称 | 作用 |
|---|---|
| **EXEC**（Execution Mask） | 保存当前参与向量执行的 lane 掩码。 |
| **VCC**（Vector Condition Code） | 可保存向量比较等操作的逐 lane 结果。 |
| **SCC**（Scalar Condition Code） | 保存某些标量指令产生的条件状态，可用于标量控制流。 |

本例在 BW100 上用向量比较产生 VCC，再用 `s_and_saveexec_b64` 保存旧 EXEC，并保留原先参与且比较通过的 lane。

再加一个条件试试。假设有效线程要按奇偶分别执行两段代码，这叫**分支发散**。在上方练习中切换奇偶条件，每条路径各剩 20 个 lane。下图单独画出前 16 个 lane，演示编译器怎样分两次执行，再恢复到分支前的掩码。

<MicroarchDiagram kind="divergence" />

如果条件对整个 wave 一致，编译器可能生成标量跳转，直接跳过另一条路径。分支很短时，也可能两路都算，再用 `v_cndmask_b32` 按条件选值。检查汇编才能知道实际走法，单凭分支数量推不出耗时倍数。[向量加法编译命令](../01-overview/software-stack.md#动手运行) · [E03 分支实验](../labs/lab03-branch-divergence.md) · [LLVM AMDGPU 寄存器参考](https://llvm.org/docs/AMDGPUUsage.html)

## 5. 动手实战 · 找出尾部线程的执行掩码

先按 [1.1 向量加法](../01-overview/software-stack.md#动手运行)编译并运行。在同一个 `experiments/` 目录里，用下面的命令筛选 BW100 的设备汇编。在自己的输出里先找 `global_store`，再往前找产生比较结果和更新掩码的两条指令。下面是本次编译得到的片段。

```bash
grep -nE 'v_cmp|saveexec|global_load|global_store' *tutorial*-hip-amdgcn-*-gfx936.s
```

```asm
v_cmp_gt_i32_e32  vcc, s1, v0
s_and_saveexec_b64 s[0:1], vcc
```

这一对指令在本例中对应 `count > i`。先把逐 lane 的比较结果写入 VCC，再把它和原 EXEC 取交集。自己算一下最后一个 wave 哪些位会保留。这里的合法索引是 960–999，因此 EXEC 的低 40 位保留，高 24 位被清掉。后面的数组读写只由有效 lane 参与，1.1 的 `24 untouched` 是从主机端验证的结果。

::: info 进阶阅读 · 一个 wave 与物理执行宽度

以 [HIP 文档中的 GCN 示例](https://rocm.docs.amd.com/projects/HIP/en/docs-6.3.3/understand/hardware_implementation.html) 为例，一个 CU 包含 4 组 SIMD，每组向量算术单元的物理宽度是 16，一条覆盖 64 个逻辑 lane 的普通向量指令可以分批处理。这个例子解释了为什么逻辑宽度和物理宽度可以不同。观察 BW100 时要分别核对 wave 的逻辑宽度、具体指令的物理执行方式、等待结果的延迟、以及单位时间能完成的吞吐。[HIP 编程模型](https://rocm.docs.amd.com/projects/HIP/en/docs-6.3.3/understand/programming_model.html)

:::

### 回到优化问题 · 要不要去掉边界检查

对于 1000 个元素的版本，直接删除判断会让最后 24 个线程越界读取 A、B，还会改写预留的输出位置。对于 [1.1 的整行测量](../01-overview/software-stack.md#add-blocks)，每一行有 4096 个元素，三种块大小都能整除它。三个版本的所有 lane 都在有效范围内。**因此，最后一个 wave 没有填满，解释不了那次 3.45 倍的时间差。**

如果希望了解判断本身的开销，可以给长度整除的输入单独写一个省去判断的版本，其他输入仍走原来的安全路径。固定线程分组，核对两份汇编，再看多轮耗时。也可以先读 [E03 的实测](../labs/lab03-branch-divergence.md)，看看为什么两种不同的分支写法，最后的耗时几乎相同。

## 6. 思考题

仍看向量加法的最后一个 wave。假设编译器先比较 `i < 1000`，再按比较结果更新 EXEC，哪几个 lane 会执行数组读写？数组里每个线程拿到的 `a[i]` 用 SGPR 还是 VGPR 表示更合适？

::: details 查看答案

这个 wave 从索引 960 开始，Lane 0–39 对应索引 960–999，会执行数组读写。Lane 40–63 对应越界索引。`a[i]` 随 lane 变化，适合用 **VGPR** 表示；可以证明整个 wave 统一的值才有机会走 SGPR。

:::

既然完整的 wave 也可能跑得慢，就把注意力移到每个有效线程都要做的事上。为了完成这一次加法，DCU 要搬多少数据？

[继续 1.3 · 数据从哪里来](../03-memory/memory-hierarchy.md)
