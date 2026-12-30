---
outline: 2
pageClass: part-one
---

<script setup>
import WavePractice from "../.vitepress/theme/WavePractice.vue"
import MicroarchDiagram from "../.vitepress/theme/MicroarchDiagram.vue"
</script>

# 1.2 · CU、Wavefront 与计算路径

在 1.1 的残差加法中，每个线程只做了边界检查 `if (i < count)` 和一次 `a[i] + b[i]`。如果把算子往前推进一步，变成大模型推理每层必跑的 **Fused Residual Add + RMSNorm**：

```text
h[i] = x[i] + residual[i]                    // 残差加法（VALU 浮点加）
var  = sum(h[i] * h[i]) / N                  // 平方累加与规约（VALU 乘加 + 跨线程规约）
rstd = rsqrt(var + eps)                      // 倒数平方根（SFU 特殊函数）
y[i] = h[i] * rstd * weight[i]               // 归一化缩放（VALU 浮点乘）
```

同一个 Kernel 里立刻同时出现了数组基址与循环步进、浮点算术、特殊函数以及边界判断。要看懂这些操作在硬件上如何争抢资源、以及 `if (i < count)` 是否有必要优化掉，必须先拆开 CU 内部的计算组织。

::: info 先认识这几个词

- **CU** 计算单元，负责为分派进来的 Block 分配寄存器与 LDS，并调度各 wave 发射指令。
- **SIMD** 单指令多数据向量执行单元，1 个 CU 内部包含 **4 组**独立的 SIMD。
- **寄存器** 位于执行单元旁的高速片上存储（SGPR / VGPR），指令直接从寄存器取操作数并写回结果。
- **ALU / SFU** 算术逻辑单元（加减乘除、比较、位运算）与特殊函数单元（倒数平方根、指数等超越函数）。
- **执行掩码** 64 位硬件位掩码（`EXEC`），逐位控制 Wave64 中哪几个 lane 的指令真正生效。

:::

## 1. CU 内部组织：调度器与 4 组 SIMD

把 1.1 中的一个 256 线程 Block 放入单个 CU。硬件按每 64 线程切分成 4 个 Wave64，并由 CU 内的资源分配器将这 4 个 wave **分别绑定到 CU 内部的 4 组独立 SIMD 执行单元**上。每个 wave 在整个生命周期内固定使用所绑定 SIMD 的寄存器池，不会迁移到另一组 SIMD。

虽然 4 个 wave 执行同一份 Kernel 代码，但它们的指令进度彼此独立：当 Wave 0 刚发出显存读取指令、正在等待数据返回时，如果 Wave 1 的操作数已经就绪，CU 调度器就可以把 Wave 1 的算术指令送往执行单元——这个动作称为**发射（Issue）**。

这也直接解释了 1.1 为什么建议常规算子从 `256` 线程（4 个 wave）起步：如果单 Block 只有 `64` 线程（仅 1 个 wave），该 Block 最多只能占用 1 组 SIMD；只有硬件把至少 4 个不同的 Block 塞进同一个 CU，4 组 SIMD 才都有任务可执行。

::: info Wave64 与 16 宽物理 SIMD 如何对应？

在 GCN / CDNA 与海光 DCU 架构中，逻辑执行组宽度是 **64（Wave64）**，而每组 SIMD 的物理算术通道宽度通常是 **16**：
- 硬件向某组 SIMD 发射一条 Wave64 向量指令后，该 SIMD 在 **1 个时钟周期内并行计算 16 个 lane**，连续 **4 个时钟周期**完成全部 64 个 lane（`16 × 4 = 64`）。
- 这意味着单条 Wave64 向量指令在单组 SIMD 上的最小发射间隔是 **4 个周期**；CU 内 4 组 SIMD 交错发射，从而在每个时钟周期维持满载吞吐。[HIP 硬件实现参考](https://rocm.docs.amd.com/projects/HIP/en/docs-6.3.3/understand/hardware_implementation.html)

:::

## 2. 寄存器分类与五条执行路径 {#cu-内各路径做什么}

在 `Fused Add + RMSNorm` 中，同一 wave 的 64 个线程处理的都是同一行 token 的特征：
- 大家共享同一个行首地址、相同的隐藏维度 `N = 4096`、相同的 `eps` 和相同的循环迭代次数；
- 但 Lane 0 读的是 `x[0]`、Lane 1 读的是 `x[1]`，每个线程拿到的数值和下标各不相同。

硬件因此将寄存器严格划分为两类，避免为全波相同的数据浪费 64 倍存储空间：

| 寄存器类型 | 物理归属与位宽 | `Fused Add + RMSNorm` 中的典型数据 | BW100（`gfx936`）实测约束 |
|---|---|---|---|
| **SGPR**（标量寄存器，`s0, s1, ...`） | 全 wave 共用 1 份，单寄存器 32 位（4 B） | 数组基地址（64 位占 2 个连续 SGPR `s[0:1]`）、维度 `N`、循环计数器、`EXEC` 备份 | 单 wave 硬上限 `.sgpr_count = 100`（用户可用 96） |
| **VGPR**（向量寄存器，`v0, v1, ...`） | 64 个 lane 各自持有独立 32 位存储，1 个 VGPR 编号在物理上占 `64 × 4 B = 256 B` | 每线程全局下标 `i`、读入的 `x[i]` / `residual[i]` / `weight[i]`、局部平方和 | 单线程硬上限 `256` VGPR；物理池 `192 KiB/SIMD`（1.4 展开） |

不同精度的张量元素按固定位宽规则装入 32 位 VGPR：
- **`float`（FP32）与 `int`（INT32）**：占 32 位，恰好占满 **1 个** VGPR（如 `v4`）。
- **`double`（FP64）与 64 位显存指针**：占 64 位，占用 **2 个连续** VGPR（汇编写作 `v[2:3]`）。
- **`FP16` / `BF16`（16 位）与 `INT8`（8 位）**：位宽小于 32 位，可在 **1 个 VGPR 内打包存放多个元素**（2 个 `FP16`/`BF16` 或 4 个 `INT8`），配套打包指令（如 `v_pk_fma_f16`）或矩阵指令（见 [1.5 MMAC](mmac.md#vgpr-packing)）可显著提升寄存器与指令密度。

操作数进入寄存器后，由 CU 内五条主要执行路径分别处理：

| 执行路径 | 主要职责 | 在大模型推理算子中的对应操作 |
|---|---|---|
| **SALU**（标量算术逻辑单元） | wave 级标量计算、循环控制与条件跳转 | 行偏移计算、循环计数递增、`s_and_saveexec_b64` 掩码操作 |
| **VALU**（向量算术逻辑单元） | 逐 lane 浮点/整数/位运算与比较 | 残差加法 `v_add_f32`、RMSNorm 平方与缩放、每线程下标偏移、低比特权重反量化 |
| **SFU**（特殊函数路径） | 超越函数计算（具体指令映射取决于目标 ISA） | RMSNorm 的 `rsqrt`、Softmax / FlashAttention 的 `exp` 与倒数 |
| **VMEM / SMEM / LDS 路径** | 显存与片上共享内存加载/写回 | 读写 HBM 激活/权重张量，及 Block 内 LDS 规约与分块复用（1.3 展开） |
| **MMAC**（矩阵乘加路径） | 整 wave 协作完成小块矩阵乘加 | Linear 线性层与 Attention 的 `Q×K^T`、`P×V`（1.5 展开） |

将调度器、寄存器池与各执行路径汇总到同一张 CU 结构图：

<MicroarchDiagram kind="compute" />

::: warning BW100 实测红线 · VALU 浮点与整数指令串行竞争

很多人会假设芯片内部为“浮点算术”和“整数下标计算”配备了可同时发射的两套向量单元。但在 **BW100（`gfx936`，DTK 26.04.1）** 上实测将纯 FP32 `FMA` 与整数 `IMAD` 交错发射时，混合耗时达到两者单独运行耗时之和的 **99.1%**（`FMA + IADD` 为 **98.1%**）——两者共用同一条 VALU 流水线，几乎完全串行排队，无法互相掩盖延迟。

对大模型算子优化有两条直接约束：
1. **减少最内层循环的逐线程整数运算**：若偏移量在全 wave 内一致，尽量保持为标量交由独立的 **SALU / SGPR** 计算，避免抢占 VALU 发射槽位。
2. **警惕 Decode 量化反量化开销**：在 W4A16 / W8A16 权重量化推理中，如果权重解包（移位、位掩码、整数转浮点、乘缩放因子）生成大量 VALU 指令，会直接与向量计算争抢发射带宽；工程上常结合打包指令或提前做权重内存重排（Pre-shuffle）压缩反量化指令数。

:::

## 3. SIMT 编程视角与 SIMD 硬件执行

- **SIMT（Single Instruction, Multiple Threads）** 是编程模型视角：写 HIP 代码时，开发者按单个线程的逻辑编写 `if (i < count)` 与 `c[i] = a[i] + b[i]`。
- **SIMD（Single Instruction, Multiple Data）** 是硬件执行视角：进入 CU 后，64 个线程组成一个 Wave64，共享同一条指令流，只是各自读取不同的 VGPR 数据。

以 1.1 中 1000 个元素的最后一个 Block（Block 3，起点 `3 × 256 = 768`）为例：前 3 个 wave 覆盖 `768 ~ 959`，最后一个 wave（Wave 3）覆盖 `960 ~ 1023`。对任意一维 Block，波内编号由整除与取余确定：`wave_id = threadIdx.x / warpSize`，`lane_id = threadIdx.x % warpSize`。

| 全局下标 `i` | 块内线程号 `threadIdx.x` | wave 内位置 `lane_id` | `i < 1000` |
|---:|---:|---:|---|
| 999 | `999 − 768 = 231` | `999 − 960 = 39` | 成立 |
| 1000 | `1000 − 768 = 232` | `1000 − 960 = 40` | 越界 |

## 4. 同一 Wave 内的 `if / else`：EXEC 掩码与分支发散 {#一个-wave-怎么执行}

一个 Wave64 只有 1 个程序计数器（PC），同一拍只能向 64 个 lane 发射同一条指令。当最后一个 wave 执行到 `if (i < 1000)` 时，Lane `0 ~ 39` 条件为真，Lane `40 ~ 63` 条件为假。硬件的解决机制是 **64 位执行掩码 `EXEC`**：
- 先由向量比较指令计算 64 个 lane 的真假结果；
- 再把结果按位与到 `EXEC` 掩码中：对应位为 `1` 的 lane 正常执行加载、算术与写回；对应位为 `0` 的 lane 屏蔽所有寄存器修改和显存写回副作用。

**动手试一试：** 下方 64 个格子对应 `EXEC` 掩码的 64 位。先点击「检查前」，再点击「i < 1000」，在 Lane 39 与 Lane 40 之间切换，观察掩码从哪一位开始置 `0`。

<WavePractice mode="mask" />

### 单侧边界检查 vs 多路分支发散

- **只有 `if` 没有 `else`（如边界保护 `if (i < count)`）**：硬件只需关闭越界 lane 的掩码位并执行一次循环体，不会增加额外执行轮次。对绝大多数满波而言，`EXEC` 全为 `1`，代价微乎其微。
- **同时存在较重的 `if { A } else { B }` 且同波分叉**：硬件无法在同一拍让部分 lane 跑 `A`、另一部分跑 `B`，只能**串行执行两轮**——先仅开启走 `A` 的掩码位跑完 `A`，再翻转掩码仅开启走 `B` 的位跑完 `B`，最后恢复原始 `EXEC`。这种现象称为**分支发散（Branch Divergence）**。如果整个 wave 的 64 个线程走向完全一致（Wave-uniform），硬件可通过标量跳转直接跳过未命中分支，不产生串行代价。

<MicroarchDiagram kind="divergence" />

::: info 汇编中控制分支的三个硬件状态寄存器

- **`EXEC`（Execution Mask）**：64 位活动线程掩码，决定每条向量指令对哪些 lane 生效。
- **`VCC`（Vector Condition Code）**：64 位向量条件码，保存逐 lane 比较指令（如 `v_cmp_gt_i32`）的布尔结果。
- **`SCC`（Scalar Condition Code）**：1 位标量条件码，保存标量比较结果，用于全波一致的标量跳转（`s_cbranch_scc`）。

:::

### 实测代价与大模型推理启示

- **不要为了省指令删除边界检查**：单侧 `if (i < count)` 几乎零损耗，删掉只会导致显存越界破坏。
- **警惕同波多路重型发散**：BW100（DTK 26.04.1）重型分支探针实测按波内拆分时，**2 路发散**慢 **1.24×**、**4 路发散**慢 **2.34×**、**64 路发散**慢 **2.83×**。相反，当分支体极短（仅 1–2 条算术指令）时，编译器会自动做 **Predicated If-Conversion**（两路都算完再用 `v_cndmask_b32` 选值），详见 [E03 分支实验](../labs/lab03-branch-divergence.md)。
- **在 MoE 推理中的映射**：如果直接让一个 wave 内的 64 个线程各自按不同 token 的路由结果跳进不同专家权重路径，会触发严重的波内分支发散与非连续访存。因此主流推理框架会先执行 **Token 分组重排（Permute / Sort by Expert）**，把命中同一专家的 token 聚到连续区间，再交由 Grouped GEMM 统一执行。

## 5. 动手实战 · 用两行 `.s` 汇编核对 `EXEC` 掩码

按 [1.1 动手实战](../01-overview/software-stack.md#动手运行) 带 `-save-temps` 编译 `vector_add_tutorial.hip` 后，在 `experiments/` 目录下筛选设备端汇编：

```bash
grep -nE 'v_cmp|saveexec|global_load|global_store' *tutorial*-hip-amdgcn-*-gfx936.s
```

核心四条指令按执行顺序如下（分号 `;` 后为注释）：

```asm
v_cmp_gt_i32_e32   vcc, s1, v0      ; ① 64 个 lane 并行比较：s1(1000) > v0(下标 i)，64 位结果写入 vcc
s_and_saveexec_b64 s[0:1], vcc      ; ② 原 EXEC 备份至 s[0:1]，同时执行 EXEC = EXEC & vcc
global_load_dword  ...              ; ③ 仅 EXEC 为 1 的 lane 从显存读取 a[i]、b[i]
global_store_dword ...              ; ④ 仅 EXEC 为 1 的 lane 将结果写回 c[i]
```

拆解指令前缀与操作数位置：
- **`v_cmp_gt_i32_e32 vcc, s1, v0`**：`v_` 表示向量指令（64 个 lane 并行），`cmp_gt_i32` 表示 32 位有符号整数大于比较。最左侧 `vcc` 为目标寄存器，右侧 `s1` 为全波共享的标量长度 `1000`（SGPR），`v0` 为各线程下标 `i`（VGPR）。该指令将 `i < 1000` 等价表达为 `1000 > i`，结果写入 64 位 `vcc`。
- **`s_and_saveexec_b64 s[0:1], vcc`**：`s_` 表示标量指令（全波执行一次），`and_saveexec_b64` 完成两件事——先用 2 个 32 位 SGPR（`s[0:1]`）备份旧 `EXEC` 以便 `if` 结束后恢复，再将旧 `EXEC` 与 `vcc` 按位与，更新当前活动线程掩码。

代回 1000 元素示例的最后一个 wave（全局下标 `960 ~ 1023`）：Lane `0 ~ 39` 的 `EXEC` 位为 `1`，正常执行加载和写回；Lane `40 ~ 63` 的 `EXEC` 位被清零，`global_load` 与 `global_store` 自动屏蔽这 24 个越界通道，与 1.1 实机输出的 `24 untouched` 完全一致。

## 6. 思考题

继续看 1000 元素向量加法的最后一个 wave。编译器执行 `v_cmp_gt_i32_e32` 并更新 `EXEC` 后，哪几个 lane 会真正发起显存读写？在 `Fused Add + RMSNorm` 中，隐藏维度 `N = 4096` 与每个线程读到的 `x[i]` 分别应存放在 SGPR 还是 VGPR 中？

::: details 查看答案

最后一个 wave 从全局下标 960 开始，**Lane 0–39**（对应下标 `960 ~ 999`）的 `EXEC` 位为 `1`，会执行显存读写；Lane 40–63 越界被屏蔽。隐藏维度 `N = 4096` 对全 wave 所有线程完全一致，适合放在 **SGPR** 中；`x[i]` 随每个 lane 变化，必须存放在 **VGPR** 中。

:::

明确了 CU 内部的计算路径与掩码机制后，下一节正式展开双算子的数据流动：一方面看 **`Fused Add + RMSNorm`** 如何减少 HBM 往返并利用 Wave Shuffle / LDS 完成行规约，另一方面看 **`Tiled FP16 GEMM`** 如何通过 LDS 分块复用、消除 Bank Conflict 与双缓冲把数据供给拉满。

[继续 1.3 · 数据路径、缓存与同步](../03-memory/memory-hierarchy.md)
