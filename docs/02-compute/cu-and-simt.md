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

想判断这条分支的代价，得先把 CU 的盖子打开：CU 内部怎么同时安排多个 wave、数据存在哪、不同分支在硬件上怎么跑，最后再用上一节留下的 `.s` 汇编亲眼核对。

::: info 先认识这几个词

- **CU** 计算单元。它为 Block 分配资源，安排各个 wave 执行。
- **SIMD** CU 内部的向量执行单元，一个 CU 通常包含 **4 组**独立的 SIMD。
- **寄存器** 指令存放输入和结果的地方。
- **ALU** 算术逻辑单元，负责加法、比较等运算。
- **执行掩码** 一组 64 位开关，每一位决定对应的 lane 是否参与当前向量指令。

:::

## 1. 打开 CU：调度器与 4 组 SIMD

把一个 256 线程的 Block 展开。它拆成 4 个 wave，全部分到同一个 CU 上执行。虽然四个 wave 跑着同一段代码，但它们的进度可以彼此独立：比如 Wave 0 刚发出读取 `A`、`B` 的请求还在等数据，Wave 1 已经拿到了两个输入，此时 CU 里的**调度器**就可以先把 Wave 1 的加法指令送去执行——这个动作叫**发射**。

为什么上一节说“常规算子从 256 线程（4 个 wave）起步，更容易把 CU 铺满”？因为在 GCN / CDNA 及海光 DCU 这类架构里，**1 个 CU 内部通常包含 4 组独立的 SIMD 执行单元**：
- 同一个 Block 里的 4 个 wave 会被轮流分到这 4 组 SIMD 上，并在整个生命周期里**绑定在所分配的 SIMD 上执行**，各自从该 SIMD 对应的寄存器池划拨空间；
- 如果一个 Block 只有 64 线程（仅 1 个 wave），它最多只能占满 1 组 SIMD，必须靠硬件同时塞进更多 Block 才能喂饱整个 CU。

::: info 补充：为什么 Wave 是 64 宽，而物理 SIMD 宽度可以是 16？

以 [HIP 文档中的 GCN 结构](https://rocm.docs.amd.com/projects/HIP/en/docs-6.3.3/understand/hardware_implementation.html) 为例，1 个 CU 的 4 组 SIMD 每组物理宽度可以是 16，一条覆盖 64 个逻辑 lane 的普通向量指令会分 4 拍送过物理流水线。也就是说，**逻辑宽度（Wave64）和单拍物理执行宽度可以不同**，看具体芯片性能时要分别核对逻辑宽度、单条指令延迟与整卡稳态吞吐。

:::

## 2. 寄存器与执行路径 {#cu-内各路径做什么}

调度器选好了一条要发射的加法指令，它去哪里取输入、又交给谁来算？

回到 Block 0 的第一个 wave：Lane 0 要读 `A[0]`，Lane 1 要读 `A[1]`。两者用的是同一个数组，起始地址完全相同，读到的值却分别是 `0` 和 `1`。硬件因此把寄存器分成两类：

| 寄存器 | 谁用这份值 | 向量加法里的例子 |
|---|---|---|
| **SGPR**（标量通用寄存器） | 整个 wave 共用一份 | 大家统一的数组基地址、循环计数 |
| **VGPR**（向量通用寄存器） | 64 个 lane 各自独立存一份 | 每个线程的下标、读到的 `a[i]` / `b[i]` 和结果 |

看汇编里的 `v4` 时，要习惯多问一句“现在看的是哪个 lane？”——同一个 VGPR 编号下，64 个 lane 各自存着自己的 32 位值。

数据有了落脚点，再看 CU 内部四条主要执行路径：

| 执行路径 | 主要职责 |
|---|---|
| **SALU**（标量算术逻辑单元） | 处理 wave 级的标量运算与控制，例如统一的地址偏移、循环边界 |
| **VALU**（向量算术逻辑单元） | 对有效 lane 各自的数据做运算，例如向量加法中的 FP32 加法 |
| **VMEM**（向量访存路径） | 发出按 lane 的内存读写请求，例如读取 `A`、`B` 或写回 `C` |
| **SFU**（特殊函数路径） | 部分目标提供指数、倒数、平方根倒数等专门指令（具体映射看目标 ISA） |

矩阵块的乘加还有专门的计算路径 **MMAC**（Matrix Multiply-Accumulate），留到 [1.5 MMAC](mmac.md) 拆解。把上面所有部件放进同一个 CU，就得到这张结构图：

<MicroarchDiagram kind="compute" />

::: tip 对着图记一条实战铁律：VALU 上浮点与整数几乎不能“重叠隐藏”

不少人会默认：循环里的整数索引计算（`IMAD` / `IADD`）可以藏在浮点 `FMA` 的执行空隙里“白嫖”。但在 **BW100（`gfx936`）** 上实测 `8× FP32 FMA`（`2.339 ms`）与 `8× INT32 IMAD`（`3.298 ms`）混跑，实测耗时 **`5.587 ms`**——相当于 **99.1% 完全串行**（`FMA + IADD` 也达 **98.1% 串行**）。因此写热循环时，尽量把整个 wave 相同的公共地址计算交给图里的另一条路（**SALU / SGPR**），不要指望 VALU 自动把整数开销藏起来。

:::

## 3. SIMT 与 SIMD 对应哪一层

- **SIMT**（Single Instruction, Multiple Threads，单指令多线程）是**写代码时的视角**：HIP 里每个线程有自己的编号和数据，你按单线程逻辑写 `if (i < count)`。
- **SIMD**（Single Instruction, Multiple Data，单指令多数据）是**硬件执行时的视角**：同一个 wave 的 64 个 lane 共用一条指令流，一起比较、一起算加法，各自用自己的数据。

用 1000 个元素的最后一个 Block（Block 3，起点 `3 × 256 = 768`）定位两个相邻线程：前 3 个 wave 占了 `3 × 64 = 192` 个位置，最后一个 wave 从 `768 + 192 = 960` 开始。

| 全局下标 `i` | 块内线程号 `threadIdx.x` | wave 内位置 `lane_id` | `i < 1000` |
|---:|---:|---:|---|
| 999 | `999 − 768 = 231` | `999 − 960 = 39` | 通过 |
| 1000 | `1000 − 768 = 232` | `1000 − 960 = 40` | 越界 |

任意一维 Block 都可以用整除和取余定位：`wave_id = threadIdx.x / warpSize`，`lane_id = threadIdx.x % warpSize`。例如 `231 = 3 × 64 + 39`，所以块内线程 231 属于 Wave 3 的 Lane 39。

## 4. 执行掩码（EXEC）与分支发散 {#一个-wave-怎么执行}

在 1000 个元素的最后一个 wave 里，Lane 0–39 满足 `i < 1000`，Lane 40–63 已经越界。同一个 wave 共用一条指令流，怎么做到只让前 40 个 lane 读写数组？答案是**执行掩码（EXEC）**。

**动手试一试：** 把掩码想成一排 64 个开关，每个 lane 对应一位。先选「检查前」，再选「i < 1000」，在 Lane 39 和 40 之间切换，找出第一个被关掉的开关。

<WavePractice mode="mask" />

| 寄存器 / 状态位 | 作用 |
|---|---|
| **EXEC**（Execution Mask） | 64 位执行掩码，决定当前哪些 lane 真正参与向量执行 |
| **VCC**（Vector Condition Code） | 保存向量比较（如 `v_cmp_gt_i32`）产生的逐 lane 真假结果 |
| **SCC**（Scalar Condition Code） | 保存标量比较结果，用于整个 wave 一致时的标量跳转 |

在 BW100 上，编译器先用向量比较把逐 lane 结果写进 `VCC`，再用 `s_and_saveexec_b64` 备份旧 `EXEC` 并关掉未通过的 lane。

如果代码里同时有较重的 `if` 和 `else` 两条分支（比如按奇偶拆开算），同一个 wave 没法同时跳往两个地址，硬件只能**先把 `else` 的 lane 关掉跑完 `if`，再翻转 `EXEC` 关掉 `if` 的 lane 跑 `else`**，最后恢复原掩码——这就是**分支发散（Branch Divergence）**：

<MicroarchDiagram kind="divergence" />

如果条件对整个 wave 的 64 个 lane 完全一致（Wave-uniform），编译器可以直接生成走 `SCC` 的标量跳转跳过另一支；分支很短时，也可能两路都算再用 `v_cndmask_b32` 选值。

### 回到开头的问题：边界检查值得删吗？

答案很明确：**保住边界检查，消灭重型波内发散。**
- 像 `if (i < count)` 这种只有单侧分支、且绝大多数 wave 全员通过的边界检查，代价微乎其微，**千万不要为了省这几条比较指令去冒越界读写风险**；
- 真正伤性能的是**同一个 Wave64 内部的重型多路发散**：在 BW100 上实测同一段计算按奇偶拆成 **2 路发散**慢 **1.24×**，拆成 **4 路发散**慢 **2.34×**，拆成 **64 路发散**直接慢 **2.83×**（也可对照 [E03 分支实验](../labs/lab03-branch-divergence.md) 查看不同写法生成的汇编差异）。优化原则是尽量让同一个 wave 的 64 个线程走同一条路径。

## 5. 动手实战 · 在汇编里亲眼找到执行掩码

先按 [1.1 动手实战](../01-overview/software-stack.md#动手运行) 编译 `vector_add_tutorial.hip`（带 `-save-temps`）。在 `experiments/` 目录下筛选 BW100 生成的 `.s` 汇编，先找 `global_store`，再往前看产生比较和更新掩码的两条指令：

```bash
grep -nE 'v_cmp|saveexec|global_load|global_store' *tutorial*-hip-amdgcn-*-gfx936.s
```

```asm
v_cmp_gt_i32_e32   vcc, s1, v0
s_and_saveexec_b64 s[0:1], vcc
```

这一对指令正好对应 `count > i`：先逐 lane 比较写入 `VCC`，再和原 `EXEC` 取交集。对最后一个 wave（索引 960–1023），`EXEC` 低 40 位保留、高 24 位清零，后面的 `global_load` 与 `global_store` 只对前 40 个 lane 生效，完美解释了 1.1 终端输出的 `24 untouched`。

## 6. 思考题

仍看向量加法的最后一个 wave。假设编译器先比较 `i < 1000`，再按比较结果更新 EXEC，哪几个 lane 会执行数组读写？数组里每个线程拿到的 `a[i]` 用 SGPR 还是 VGPR 表示更合适？

::: details 查看答案

这个 wave 从索引 960 开始，Lane 0–39 对应索引 960–999，会执行数组读写。Lane 40–63 对应越界索引。`a[i]` 随 lane 变化，适合用 **VGPR** 表示；只有整个 wave 统一的值才有机会走 SGPR。

:::

看清了指令怎么在 CU 里执行，下一步该追数据了：为了完成一次简单的 `a[i] + b[i]`，DCU 究竟从哪里搬数据、为什么同样的读写量速度能差出十几倍？

[继续 1.3 · 数据从哪里来](../03-memory/memory-hierarchy.md)
