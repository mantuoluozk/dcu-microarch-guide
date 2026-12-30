# 4.4 Persistent Kernel 范式拆解：LSTM MMAC 硬件协同

本节作为 **Persistent Kernel（片上常驻核函数）设计范式的架构参考案例**，拆解一个基于海光 DCU 的 `H128` LSTM Persistent MMAC Kernel（`adaptive_lstm_mmac_packed_kernel`），展示如何在单个常驻 Kernel 中联合组织 **MMAC、VGPR、LDS 双缓冲、VALU/SFU 与调度器**——其“用单次启动换片上常驻、同时警惕驻留与并行度”的权衡同样直接适用于大模型推理中的 Persistent GEMM 与 MoE Grouped GEMM。

> **口径说明**：本节基于项目设计笔记整理线程配置、数据结构与计算流；具体的 Batch 与 Wave 映射细节仍需以实际源码核对为准。

---

## 1. LSTM 的计算结构

LSTM 当前时间步 $t$ 依赖当前输入 $x_t$、上一时间步隐状态 $h_{t-1}$ 与细胞状态 $c_{t-1}$，核心矩阵乘加为：

$$
G_t = x_t W_{ih}^{T} + h_{t-1} W_{hh}^{T} + b
$$

按数据依赖可分为两部分：
- **Input Projection**（$x_t W_{ih}^{T}$）：输入序列已知时，各时间步彼此独立，可提前合并为大矩阵 GEMM 批量计算。
- **Recurrent Projection**（$h_{t-1} W_{hh}^{T}$）：严格依赖上一时间步输出 $h_{t-1}$，必须按时间步串行递推，属于典型的低延迟、高频小矩阵场景。

## 2. 四个 Gate 与矩阵维度

对于隐藏维度 $H$ 的 LSTM，门控输出 $G_t \in \mathbb{R}^{4H}$ 包含 Input Gate（$g_i$）、Forget Gate（$g_f$）、Cell Candidate（$g_c$）与 Output Gate（$g_o$），逐元素激活与状态更新为：

$$
i_t = \sigma(g_i), \quad f_t = \sigma(g_f), \quad \tilde{c}_t = \tanh(g_c), \quad o_t = \sigma(g_o)
$$

$$
c_t = f_t \odot c_{t-1} + i_t \odot \tilde{c}_t, \quad h_t = o_t \odot \tanh(c_t)
$$

其中 $\odot$ 表示逐元素乘法。以 `H = 128` 为例：
- Hidden State、Cell State 与 Recurrent 输入维度均为 `128`；
- 四个 Gate 拼接后的总输出维度为 `4 × 128 = 512`；
- 单样本 Recurrent Projection 的矩阵乘法形状为：

$$
[1, 128] \times [128, 512] \rightarrow [1, 512]
$$

（权重矩阵是否转置以具体实现的内存排布为准。）

## 3. 为何使用 MMAC 与输出 Tile 划分

Recurrent Projection 主体是矩阵乘法。采用 MMAC 专用路径时，按输出列宽 `16` 划分 Tile：
- 单个 Gate 的 `128` 维输出对应 `128 / 16 = 8` 个 16 列 Tile；
- 四个 Gate 合计 `512` 维输出共对应 `512 / 16 = 32` 个 16 列 Tile。

分析循环次数时需区分单 Gate（8 Tile）与全四 Gate（32 Tile），并核对实现是否采用了 Gate 融合、多 Batch 合并或更大的 Wave 输出分块。

## 4. 线程配置：为何选择每 Block 256 线程

Kernel 启动配置为：

```cpp
__global__ void __launch_bounds__(256)
adaptive_lstm_mmac_packed_kernel(...)
```

在 BW100（Wave64）下：

$$
256 = 4 \times 64
$$

单个 Block 包含 **4 个 Wavefront**，刚好分别绑定至单个 CU 内的 4 组 SIMD。假设每个 Wave 负责一个 16 列输出 Tile，4 个 Wave 一轮覆盖 4 个 Tile（以单个 Gate 的 128 维为例）：

```text
第 1 轮：Wave 0 → Tile 0 (0..15) | Wave 1 → Tile 1 (16..31) | Wave 2 → Tile 2 (32..47) | Wave 3 → Tile 3 (48..63)
第 2 轮：Wave 0 → Tile 4 (64..79) | Wave 1 → Tile 5 (80..95) | Wave 2 → Tile 6 (96..111) | Wave 3 → Tile 7 (112..127)
```

若单个 Block 同时处理多个 Batch 样本，读代码时首要核对的便是如下索引映射：

$$
(\text{Block},\; \text{Wave},\; \text{Lane}) \longrightarrow (\text{Batch},\; \text{Gate},\; \text{Output Tile})
$$

## 5. LDS 组织：为何用片上共享存储保存状态

Kernel 在 LDS 中维护三组核心缓冲区：

```cpp
__shared__ half h_buf[2][...];
__shared__ float cell_lds[...];
__shared__ float recur_h[...];
```

- **`h_buf[2][...]`**：双缓冲保存 Hidden State，使当前步写入的新状态 $h_t$ 与正在读取的旧状态 $h_{t-1}$ 位于不同缓冲区，避免读写覆盖冲突，同时减少额外屏障。
- **`cell_lds[...]`**：片上保存 Cell State $c_t$，避免每个时间步写回 HBM。
- **`recur_h[...]`**：存放 Recurrent 计算阶段需要块内跨线程交换的中间结果。

落地到 BW100 时，需确保三组数组总字节数严守 [1.3 与 1.4 的 LDS 约束](../03-memory/memory-hierarchy.md)（单 CU 64 KiB 上限、32 KiB 双块驻留台阶），并检查访问步长是否触发 32-bank 冲突。

## 6. Persistent Kernel 的工作机制与设计取舍

![LSTM Persistent MMAC Kernel 与硬件协同图解（图文笔记图 2）](../assets/images/dcu_note_fig2.webp)

如果采用传统逐时间步启动模式，每个时间步 $t$ 都要经历“Kernel 启动（~3 µs 固定开销）→ 从 HBM 读 $h_{t-1}, c_{t-1}$ → 计算 → 写回 HBM”，在长序列小 Batch 场景下，启动延迟与显存往返会占据绝大部分耗时。

**Persistent Kernel** 将整个时间步循环收进单次常驻启动的 Kernel 中：

```text
单次 Kernel 启动
  └─ Block 分配至 CU，在 LDS 初始化 Hidden / Cell 状态
       └─ for t = 0 .. T-1:
            ├─ 从 LDS 读取 h_{t-1}，经 VGPR 送入 MMAC 计算 Recurrent Projection
            ├─ VALU / SFU 完成 4 个 Gate 激活与 c_t、h_t 更新
            └─ 新状态写回 LDS 双缓冲并执行 __syncthreads()
  └─ 全部时间步结束后一次性将最终结果写回 HBM
```

**收益与代价权衡**：
- **收益**：彻底消除逐时间步的 Kernel Launch 开销，融合 Recurrent / Gate / 状态更新，把 $h_t$ 与 $c_t$ 留在片上 LDS 消除 HBM 往返。
- **反面代价与边界条件**：Persistent Kernel 往往消耗更多 VGPR 与 LDS，容易压低单 CU 并发驻留的 Block 数甚至触发 VGPR Spill；同时，若 Batch 过小导致启动的 Block 总数远少于 BW100 的 64 CU，常驻设计反而可能因并行度不足而不及大批量非 Persistent 实现。这一“用单次启动换片上常驻、同时警惕驻留与并行度”的权衡，同样直接适用于大模型推理中的 **Persistent GEMM 与 MoE Grouped GEMM**。

## 7. 单时间步硬件组件协同流程

1. **Scheduler（调度器）**：调度块内 4 个 Wave64 轮流发射指令，掩盖访存与指令延迟。
2. **VMEM / LDS**：从 LDS 取上一时间步隐状态，从全局内存/L2 读取或复用权重矩阵。
3. **VGPR**：按目标架构 MMAC Lane 布局打包输入片段并保存 FP32 累加器（严守 `.vgpr_spill_count == 0`）。
4. **MMAC**：执行高吞吐矩阵乘加计算 4 个 Gate 的线性项。
5. **VALU / SFU**：执行 `sigmoid`、`tanh` 与逐元素乘加更新 $c_t$、$h_t$。
6. **LDS 同步**：写回双缓冲并执行 `__syncthreads()`，进入下一时间步 $t+1$。

## 8. 针对性优化检查清单

| 硬件组件 | 重点检查项 | 对应优化方向 |
|---|---|---|
| **Scheduler / Wavefront** | 4 个 Wave 的负载划分与等待来源 | 调整 Wave 数量与 Tile 分工，对照 E04 平衡 TLP 与 ILP |
| **MMAC** | 是否生成 `v_mmac_*`、累加器独立链数量 | 增加波内独立输出子块，核对目标架构写回布局 |
| **VGPR** | 是否超 256 触发 Spill（`scr > 0`）、是否因 `__launch_bounds__` 强压导致溢出 | 严守 `scr == 0`，必要时缩小单步寄存器分块 |
| **LDS** | 总用量是否越过 32 KiB 悬崖、是否存在 32-bank 冲突 | 改用 XOR Swizzle 消冲突、使用 `ds_read_b128` 宽加载 |
| **VMEM / L2** | Recurrent 权重是否常驻 8 MiB L2 | `H128` 权重 `128×512×2 B = 128 KiB` 远小于 8 MiB L2，确保合并读取复用 L2 |
| **VALU / SFU** | Gate 激活与整数下标指令占比 | 减少内层逐线程整数运算，将公共偏移交由 SALU/SGPR |
