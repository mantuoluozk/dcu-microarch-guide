# 4.2 GEMM、量化与 MoE 算子微架构优化

线性层 GEMM 与 MoE Grouped GEMM 是大模型推理中计算量与权重访存量的绝对大户。本节结合第一部分沉淀的 BW100（`gfx936`）实测红线，拆解 Prefill、Decode 量化以及 MoE 稀疏路由三类场景的优化要点。

---

## 1. Prefill 大 `M` GEMM vs Decode 小 `M` GEMM

根据 [1.4 Roofline 对照](../04-scheduling/occupancy-and-roofline.md#_6-5-roofline-模型与-bw100-对照) 与 [1.5 Tiled GEMM 解剖](../02-compute/mmac.md#_3-从读取-tile-到写回结果)，同一线性层在两个阶段必须采用不同策略：

| 优化维度 | Prefill（大 `M`，Compute-bound） | Decode（小 `M`，Memory-bound） |
|---|---|---|
| **Tile 切分** | 采用大块（如 `128×128×32`），最大化 HBM/LDS 数据复用与波内 MMAC 累加器 ILP | 采用窄 `BM`（如 `16` 或 `32`），避免 [1.5 第 10 节](../02-compute/mmac.md#mmac-in-llm) 中 `16×16` 块行槽位大面积零填充 |
| **防 64 CU 波量化** | 输出块通常远大于 64（如 `4096³` 为 1024 块），尾波占比低 | 输出块数极易跌破 64 或略高于 64（触发 1.4 实测的 **`1.89×`** 尾波惩罚），需启用 **Split-K** 沿 `K` 维拆分并行度，再做轻量归约 |
| **L2 与 LDS 策略** | 调整 `GROUP_M` 提升 8 MiB L2 复用（E09 实测 TCC 命中率 `75.0% → 86.6%`）；双缓冲严控 `≤ 32 KiB` 防 `1.75×` 悬崖，XOR Swizzle 消 Bank Conflict | 权重几乎只用一次，重点追求合并 128-bit 读取逼近 BW100 `1.29 ~ 1.37 TB/s` 带宽，必要时用非临时加载（`glc slc`）防止冷权重驱逐 L2 中的热激活 |
| **寄存器约束** | 宁可用较高 VGPR（如 `rocBLAS 212 VGPR`）换取充分的寄存器分块，严守 `scr == 0`，禁用盲目 `__launch_bounds__` | 同样严守 `scr == 0`，减少循环内复杂整数地址计算 |

---

## 2. 低比特量化（W8A8 / W4A16 / FP8）的微架构权衡

在 Decode 阶段，权重读取受限于 HBM 带宽，采用低比特权重可直接把 HBM 搬运量压缩为 FP16 的 `1/2`（INT8/FP8）或 `1/4`（INT4）。但量化在 DCU 上必须同步核对两条实测约束：

1. **硬件原生指令支持边界（跨代差异）**：
   - **BW100（`gfx936`）**：支持原生 **INT8 `16×16×32` MMAC**（实测 **`662.75 TOPS`**，为 FP16 的 `2×`），适合 W8A8 推理（如 `lightop.gemm_w8a8_asm`）；但 **`gfx936` 不支持原生 FP8 MMAC**。
   - **BW1100（`gfx938`）**：新增原生 **FP8 `v_mmac_f32_16x16x32_fp8_fp8`**（注意编译器若未识别对应 builtin 需通过内联汇编调用并逐项校验）与 INT4 路径。
2. **W4A16 / W8A16 反量化与 VALU 串行竞争**：
   - 仅权重量化（W4A16）在计算前需要把打包的 INT4 权重解包并反量化回 FP16 再送入 MMAC。
   - 结合 [1.2 实测红线](../02-compute/cu-and-simt.md#cu-内各路径做什么)，BW100 的 VALU 浮点与整数指令 **99.1% 串行执行**。如果解包时的位移、掩码、整数转浮点与缩放乘法生成过长的 VALU 指令序列，反量化开销会反噬 HBM 带宽省下来的时间。
   - **工程解法**：离线对权重矩阵做与 MMAC Lane 布局对齐的 **预重排（Pre-shuffle / Weight Packing）**，使设备端能用极少数 128-bit 加载与打包位运算直接解包到目标 VGPR，并与后续 MMAC 流水交错。

---

## 3. MoE Grouped GEMM 的三大微架构瓶颈

MoE 层把一批 token 按门控路由分发给少数激活专家，典型内核如 `lightop.m_grouped_bf16_gemm_nt_masked`。相比普通 Dense GEMM，它额外面临三个底层问题：

1. **避免波内分支发散**：如 [1.2 第 4 节](../02-compute/cu-and-simt.md#一个-wave-怎么执行)所述，绝不能让同一 Wave64 内的线程按不同专家 ID 走分支跳往不同权重矩阵；必须先通过 **Token 分组重排（Permute / Sort by Expert）** 将同一专家的 token 聚合为连续行块。
2. **专家负载不均与极小 `M_e`**：每个专家分到的 token 数 `M_e` 往往很小且分布不均（尤其 Decode 阶段许多专家只有 1–8 个 token）。如果为每个专家单独发起一次小 GEMM Launch，会瞬间撞上 `~3 µs/次` 启动开销；必须采用 **Single-Launch Grouped GEMM（Persistent Tile 调度）**，单次 Kernel 启动内由各 Block 动态领取不同专家的输出 Tile。
3. **动态偏移与 SGPR/VALU 开销**：各专家的起始行偏移与权重指针存储在索引表中，Block 读取专家元数据时应尽量通过标量访存（`s_load` → SGPR）全波共享，避免 64 个 lane 各自用 VGPR 重复寻址。

---

## 4. 后续实机验证清单（待补充 BW100 压测数据）

- [ ] **E10 Triton GEMM 调优与 `lightop` 对比**：补齐 `4096³` 与典型 Decode 小 `M`（`M = 1, 8, 16, 64`）形状下 `rocBLAS` / `lightop` / `Triton` 的无 profiler 计时、`.s` 与 PMC 消融。
- [ ] **W8A8 / W4A16 量化对照**：量化实测带宽收益与 VALU 反量化占比。
- [ ] **MoE Grouped GEMM 拆解**：统计真实 MoE 模型路由分布下的专家尾波浪费与融合收益。
