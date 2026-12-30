# 面向 AI Agent 的微架构约束卡与自动优化闭环

用 AI Coding Agent（或自定义 Optimization Skill）辅助编写、重构与调优 DCU 算子时，最常见的问题不是“不会写语法”，而是 **Agent 套用通用 GPU 经验导致踩中海光 DCU 的硬件暗坑**——例如按 40 wave/CU 估算驻留、强行添加 `__launch_bounds__` 诱发 36 倍溢出暴跌、在 `gfx936` 上误调 `gfx938` 专属的 `_lit_lts` / FP8 builtin，或仅凭单个 PMC 计数器下降就误判优化生效。

本页将第一部分与 [BW100 基线档案](../baselines/bw100-gfx936.md) 沉淀的实测机制收束为三份可直接喂给 Agent（或写入仓库 Skill / System Prompt）的工程资产：
1. **机器可读硬件约束档案**（严格区隔 `gfx936` 与 `gfx938`，可直接下载 YAML）；
2. **9 条不可违背的硬红线（Guardrails，G1–G9）**；
3. **PMC + `.s` 汇编诊断决策树** 与 **四步自动验证闭环协议**。

---

## 1. 机器可读硬件约束卡（`dcu-arch-profile.yaml`）

[下载原始 YAML 文件（`/data/dcu-arch-profile.yaml`）](/data/dcu-arch-profile.yaml)，供自动化脚本或 Agent 直接解析：

<<< ../public/data/dcu-arch-profile.yaml{yaml}

---

## 2. Agent 严禁触碰的 9 条硬红线（Hard Guardrails）

在把算子优化或推理部署任务委托给 Agent 之前，直接将下列 9 条硬约束写入提示词或 Skill 规则中，可拦截绝大多数无效甚至负优化改法：

| 编号 | 硬红线规则 | BW100（`gfx936`）实测后果 | 静态/动态校验方式 |
|---|---|---|---|
| **G1** | **严禁出现 VGPR Spill**（单线程 VGPR 必须 ≤ 256） | 重度溢出（400 累加器）性能暴跌 **22.9×**（`10.53 → 0.46 TFLOPS`） | 检查 `.s` 中 `.vgpr_spill_count == 0` 且 `hipprof` `scr == 0` |
| **G2** | **禁止盲目用 `__launch_bounds__` 强压寄存器换占用率** | 对 `105 VGPR` Kernel 强压至 8 blk/CU 诱发溢出，性能暴跌 **18× ~ 36×** | 任何带 `__launch_bounds__` 的改动必须先通过 G1 与无 profiler 计时 |
| **G3** | **Block 大小必须为 `64`（Wave64）的整数倍**，常规起步 `256` 或 `512` | `block=65` 比 `64` 慢 **2.21×**；`block=129` 比 `128` 慢 **1.38×** | 代码静态检查 `blockDim.x % 64 == 0` |
| **G4** | **双缓冲或加 Padding 时严盯 `32 KiB` LDS 驻留台阶** | `32768 B → 33280 B` 使驻留从 2 块跌至 1 块，零溢出 GEMM 慢 **1.75×** | 检查 `.s` 中 `.group_segment_fixed_size`；优先用零额外空间的 XOR Swizzle |
| **G5** | **按 `32 wave/CU` 封顶与 `192 KiB/SIMD` VGPR 堆建模** | 按标称 40 wave 或 256 KiB/SIMD 建模会导致分块与驻留估算系统性偏差 | 用 `hipOccupancyMaxActiveBlocksPerMultiprocessor` 实查核对 |
| **G6** | **严禁跨代混用 MMAC builtin、写回布局与算子库** | `gfx936` 无原生 FP8、不支持 `*_lit_lts`，`aiter.gemm_a8w8_opus` 仅支持 `gfx938/946` | 先查 `gcnArchName`，再用非对称小矩阵对拍校验 |
| **G7** | **MMAC 累加器启动新块前必须显式清零** | 硬件严格执行 `D = A × B + C`，不清零直接引入历史脏值 | 检查累加器初始化代码与参考实现误差校验 |
| **G8** | **禁止凭单个 PMC 指标下降宣称提速** | E09 `BK=16` 使 VGPR 降 22%、LDS 等待降 29%，但独立计时反而慢 **6%** | 最终决策必须以无 profiler 态中位数计时为准 |
| **G9** | **`gfx936` 与 `gfx938` PagedAttention `page_size` 均须为 `64` 的整数倍** | 双代实测 SGLang 默认 `--page-size 1` 或 `page_size=16` 均报错 / `VMFault` | 部署必设 `--page-size 64`（vLLM `--block-size 64`），自定义内核按 64 对齐分页 |

---

## 3. PMC + `.s` 汇编诊断决策树（Observe → Diagnose → Mutate） {#agent-decision-tree}

Agent 采集完 `hipcc -save-temps`（或 Triton `compiled.asm`）与 `hipprof --pmc --pmc-type 3` 之后，按以下决策表定位第一瓶颈并选择合法改动，避免漫无目的地穷举超参：

| 观测信号（静态 `.s` / `hipprof` PMC / 计时） | 根因定位 | 允许执行的改动动作 | 禁止动作 |
|---|---|---|---|
| `scr > 0` 或 `.vgpr_spill_count > 0` | VGPR 超过 256 溢出至 HBM Scratch（或动态局部数组落私有内存） | 减小单 wave 累加器分块 / 降低循环展开度 / 移除过严的 `__launch_bounds__` / 将静态查表移入寄存器或 LDS | 禁止继续加大 `BK`、增加 `num_stages` 或强压 `__launch_bounds__` |
| `sgpr >= 96` 且 `arch_vgpr` 异常偏高 | SGPR 触及 100 硬上限并向 VGPR 溢出 | 合并冗余指针参数、将只读常量结构体通过指针加载或合并标量偏移 | 禁止盲目把标量拆成每线程独立数组 |
| Compute-bound 矩阵算子 `.s` 中**无 `v_mmac_*`** | 未命中矩阵硬件路径（回退到 VALU） | 核对 `gcnArchName` 支持的 dtype/形状、检查 `M/N/K` 对齐、在 Triton 核对 `tl.dot` 精度与版本，必要时换用内联汇编或 `lightop` | 禁止在 VALU 路径上微调分块妄图逼近 300 TFLOPS |
| `SQ_LDS_BANK_CONFLICT > 0` 且偏高 | 32-bank 存储体串行冲突 | 改用 **XOR Swizzle**（零额外 LDS）或 **Padding**（确认不跨 32 KiB 悬崖），同时改用 `ds_read_b128` 宽加载 | 禁止在已接近 32 KiB LDS 时直接加 Padding |
| `SQ_WAIT_INST_LDS` 极高且无明显 Bank Conflict | LDS 数据供给未与计算重叠，或单轮 `BK` 过小导致循环/同步过密 | 增加计算/访存交错、检查双缓冲与 `s_waitcnt vmcnt(1)` 调度、对照 `BK=32/64` 与 `num_stages` 消融 | 禁止未做独立计时仅因等待计数下降就保留变体 |
| Memory-bound 算子有效带宽远低于 `1.3 TB/s` 且 `TCP_TCP_TA_DATA_STALL_CYCLES` 高 | 非合并跨步访存、未向量化或中间张量反复回写 HBM | 调整线程映射确保相邻 lane 访问连续地址；改用 128-bit `float4` 加载（`global_load_dwordx4`）；将相邻 Elementwise / Norm / Add 融合 | 禁止只调 Block 大小而不减少 HBM 往返次数 |
| `TCC_HIT` 偏低 / `TCC_MISS` 过高 | L2（8 MiB）局部性差，或冷权重冲刷热激活 | GEMM 增大 `GROUP_M`（如 `1 → 8`）；流式只读冷权重使用 `__builtin_nontemporal_load`（`glc slc`） | 禁止把超过 8 MiB 的冷数据当成 L2 常驻假设 |
| 单算子耗时 `~3 µs` 或随 Block 数线性暴涨（`~3.86 ns/块`） | Kernel 启动固定开销或海量短命碎 Block 堵死派发器 | 算子融合减少启动次数、推理框架开启 **HIP Graph**、提高单线程工作量（`float4` / 循环 coarsening）压低总 Block 数 | 禁止把短算子拆成 64 线程/块的碎 Block |
| Grid Block 数略大于 `64` 的整数倍（如 65~72）或 Decode 小 `M` 利用率低 | **64 CU 波量化**尾波空转（实测慢 `1.89×`） | 启用 **Split-K** 切分增加并行 Block 数、减小 `BM/BN` 匹配小 `M`、或对齐到 64 的整数倍 | 禁止直接套用 Prefill `128×128` 大 Tile 跑 Decode batch=1~16 |
| W4A16 / 复杂寻址 Kernel 的 VALU 占比异常高 | BW100 VALU 浮点与整数 **99.1% 串行**，反量化与地址计算挤占算力 | 将全波一致偏移提至 SALU/SGPR；离线做权重布局预重排（Pre-shuffle）并改用打包反量化指令 | 禁止在内层热循环为每个线程反复执行整数除法/取模 |

---

## 4. Agent 算子优化标准四步闭环协议

以下协议可直接作为 Agent / Skill 的执行规范，确保每一轮自动迭代都可复现、可归因、不回退：

```text
[Step 0 · 基线建档与 Roofline 分类]
1. 读取目标架构约束卡（如 dcu-arch-profile.yaml 中 gfx936 条目），锁定 CU 数、Wave64、实测 32 wave/CU、192 KiB/SIMD 与可用 MMAC 列表。
2. 明确输入形状 (M, N, K) / (B, S, H)、数据类型、推理阶段（Prefill vs Decode），计算理论 FLOPs、最少逻辑读写字节数与计算强度，确定位于 BW100 Roofline 拐点左侧（Memory-bound）还是右侧（Compute-bound）。
3. 采集基线三件套：FP32 参考结果、无 profiler 态中位数耗时、独立进程 hipprof PMC + 设备端 .s 汇编。

[Step 1 · 单变量假设与补丁生成]
1. 按第 3 节决策树，根据基线 .s 与 PMC 锁定唯一首要瓶颈。
2. 每次只修改 1 个正交变量（如仅改 XOR Swizzle、仅改 GROUP_M、仅融合某两个相邻算子），并静态自检不违背 G1–G7 红线。

[Step 2 · 强制四道门禁验证（缺一不可）]
- Gate 1（正确性）：与 FP32 参考实现逐元素对拍，误差超出 dtype 阈值立刻回滚。
- Gate 2（静态 ISA 审查）：导出 .s，强制核对 .vgpr_count <= 256、.vgpr_spill_count == 0、LDS 是否跨 32 KiB 台阶、是否生成预期关键指令（v_mmac_* / global_load_dwordx4 / ds_read_b128）。
- Gate 3（无 profiler 独立计时）：固定预热次数，多轮 HIP Event 取中位数，禁止把带 hipprof 的耗时当作性能结果。
- Gate 4（独立 PMC 归因）：另起进程采集 hipprof --pmc --pmc-type 3 并用 experiments/parse_hipprof_pmc.py 聚合，验证目标瓶颈计数器按预期变化。

[Step 3 · 决策与沉淀]
- 仅当 Gate 1 通过且 Gate 3 实测提速时保留补丁；若 Gate 3 变慢但某计数器下降（如 E09 BK=16 案例），记录反例原因并回滚。
- 输出本轮变更日志：改动变量、Before/After 计时与带宽/TFLOPS、.s 资源变化、PMC 变化与因果解释。
```

---

## 5. 配套离线诊断工具与演进计划

仓库已内置三款零依赖 Python CLI 工具，直接落地本页的硬红线（G1–G9）与诊断决策树：
1. **Roofline + `.s` + PMC 联合诊断（`experiments/diagnose_kernel.py`）**：直接读取本页 `dcu-arch-profile.yaml` 作为单一数据源（支持 `--profile` 指定自定义档案、零外部依赖），输入理论 `(FLOPs, Bytes)`、无 profiler 耗时、设备端 `.s` 文件、`--page-size`（校验 G9）及 `hipprof` PMC CSV，自动判定 Roofline 区间、校验红线告警并输出推荐改动（支持 `--json` 直接对接 Agent 流水线）。
2. **多版本 PMC 自动 Diff（`experiments/diff_hipprof_pmc.py`）**：对比优化前后两份 `hipprof` CSV，自动高亮资源/等待/L2 命中率变化与 `G1/G4/G8` 告警。
3. **SGLang / vLLM Trace 热点聚合（`experiments/parse_sglang_trace.py`）**：自动解析 `.trace.json.gz`，按 `GEMM / Attention / MoE / Norm+RoPE+Act / Comm / KV` 统计占比与 GPU 忙碌率（直接识别 HIP Graph 收益空间）。

```bash
# 示例：对 E09 Triton GEMM 基准执行联合体检（支持 --json 输出）
python3 experiments/diagnose_kernel.py --arch gfx936 \
  --flops 137438953472 --bytes 100663296 --time-ms 1.4120 \
  --block-size 256 --grid-blocks 1024 \
  --isa e09-base.s --pmc e09-base-pmc.csv --kernel gemm_kernel --expect-mmac

# 示例：对比 E09 基准与 BK=16 变体的 PMC 差异
python3 experiments/diff_hipprof_pmc.py e09-base-pmc.csv e09-bk16-pmc.csv --kernel gemm_kernel
```

后续自动化演进方向：
- **一键微架构体检与 YAML 自动生成**：串联 `experiments/run_bw100_baseline.sh`、`run_bw100_lds_occupancy.sh` 与 14 项微架构探针，在新卡（如 BW1100 `gfx938` 及下一代 DCU）上自动产出同口径 `dcu-arch-profile.yaml` 与跨代 Diff 报告。

---

## 6. 开箱即用的 AI Agent Skill（`skills/dcu-kernel-opt/SKILL.md`）

仓库已将本页全部规范、L0→L3 四层漏斗、G1–G9 红线与三款 CLI 工具命令打包为标准 Agent Skill：[skills/dcu-kernel-opt/SKILL.md](https://github.com/mantuoluozk/dcu-microarch-guide/blob/main/skills/dcu-kernel-opt/SKILL.md)。可直接将该目录链接或复制到你的 Agent 技能目录（如 `~/.gemini/config/skills/`、`~/.claude/skills/` 或 `~/.agents/skills/`）中加载使用，让 Agent 在优化 HIP / Triton / SGLang 算子时自动遵守 BW100 / BW1100 实测约束。
