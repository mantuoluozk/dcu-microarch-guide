# 2.2 PMC 采集、解析与自动诊断工具

## 1. `hipprof` 常用采集模式

在海光 DTK-26.04 / 26.04.1 中，`/opt/dtk/bin/hipprof` 支持 Trace、硬件性能计数器（PMC）以及代码对象寄存器分析（其中 `--pmc-type 3` 对应预设的常用微架构计数器组，覆盖 SQ 指令/等待、LDS 冲突、TCC L2 命中与 TCP L1 停顿）：

```bash
# 1. 导出硬件 PMC 计数器 CSV（最常用）
hipprof --pmc --pmc-type 3 -o prof_out/exp ./my_app

# 2. 按指定 Kernel 名称过滤抓取
hipprof --pmc --pmc-type 3 --kernel-name gemm_kernel -o prof_out/gemm python3 run.py

# 3. 导出 HIP API 与 Kernel 时间线（Chrome/Perfetto Trace）
hipprof --hip-trace --stats -o prof_out/trace ./my_app

# 4. 分析 ELF/Code Object 的寄存器压力
hipprof --codeobj-analyze my_kernel.hsaco
```

::: warning 严禁将带 `hipprof --pmc` 的耗时作为性能结果（Gate 3 铁律）

硬件 PMC 采集通常需要多轮重放（Replay）与额外插桩，会显著拉长并扭曲 Kernel 运行时间。**必须将“无 profiler 独立计时”与“独立进程 PMC 采集”拆成两次运行**，分别用于判断快慢与定位根因。

:::

### 核心硬件 PMC 指标速查表

| 指标列名 | 物理含义 | 异常阈值 / 诊断方向 |
|---|---|---|
| `scr` | Scratch 栈溢出字节数 | **`> 0` 说明发生寄存器 Spill**，严重拖慢性能 |
| `arch_vgpr` / `sgpr` | 向量/标量寄存器占用数 | 结合分配粒度判断是否触发 Occupancy 悬崖 |
| `SQ_INSTS_VMEM_RD / WR` | 全局访存读/写指令数 | 检查是否成功向量化（如 `float4` 降为 `1/4`） |
| `SQ_LDS_BANK_CONFLICT` | LDS Bank 冲突次数 | 非 0 且数值巨大时，需改用 Padding 或 XOR Swizzle |
| `SQ_WAIT_INST_LDS` | 等待 LDS 返回的停顿周期 | 偏高通常由 LDS 冲突或过多 LDS 读写引起 |
| `TCC_HIT[0..31]` / `TCC_MISS[0..31]` | L2 Cache 32 通道命中与未命中 | 评估工作集复用率与 L2 Swizzle 效果 |
| `TCP_TCP_TA_DATA_STALL_CYCLES` | L1 / TA 数据停顿周期 | 暴涨通常意味着非合并访存或带宽打满 |

---

## 2. 按配置采集并解析 PMC

先把参数或实现变体拆成独立采集，再用解析器读取每份 CSV。解析器按 kernel 名称和资源字段分组，汇总每组最后五条记录，缺失字段显示为 `N/A`。同名、同资源的变体仍需分开采集。可用预期 dispatch 数量检查某份 CSV 是否包含了指定的采集样本。

```bash
python3 experiments/parse_hipprof_pmc.py e09-base-pmc.csv --kernel gemm_kernel --expect-dispatches 6
```

归因时确认计数器的设备、单位和聚合范围。跨 CU 或通道求和的计数应按相同工作量比较。对于 GEMM，把无 profiler 计时、静态 ISA 和 PMC 保持为同一配置的三份证据。见 [E09](../labs/lab07-triton-gemm-vs-rocblas.md)。

::: details 查看解析器源码

<<< ../../experiments/parse_hipprof_pmc.py

:::

---

## 3. 多版本 PMC Diff 与一键红线诊断

仓库已配套两款纯 Python 标准库脚本（零额外依赖），可直接接入人工调优或 AI Agent 闭环：

### 多版本 PMC Diff（`diff_hipprof_pmc.py`）
直接对比优化前后的两份 `hipprof --pmc --pmc-type 3` CSV，逐项输出绝对差值与变化百分比，并在触发 `scr > 0`（G1）、跨过 32 KiB LDS 悬崖（G4）或“计数器下降但耗时反增”（G8）时自动告警：

```bash
python3 experiments/diff_hipprof_pmc.py e09-base-pmc.csv e09-bk16-pmc.csv --kernel gemm_kernel
```

示例输出（自动捕获 G8 反直觉告警）：

```text
Metric                      Baseline       Candidate         Delta
duration_us                  1412.00         1497.30        +6.04%
arch_vgpr                     144.00          112.00       -22.22%
scr                             0.00            0.00        +0.00%
SQ_WAIT_INST_LDS        212540000.00    151180000.00       -28.87%
[WARN G8] SQ_WAIT_INST_LDS dropped by 28.9%, yet duration increased (+6.0%). Verify unprofiled timing!
```

### Roofline + `.s` + PMC 联合自动诊断（`diagnose_kernel.py`）
结合 [dcu-arch-profile.yaml](/data/dcu-arch-profile.yaml) 的实测红线（G1–G9），输出 Roofline 区间、静态 ISA 体检结果与下一步推荐改动（支持 `--json` 供 Agent 直接解析）：

```bash
python3 experiments/diagnose_kernel.py --arch gfx936 \
  --flops 137438953472 --bytes 100663296 --time-ms 1.4120 \
  --block-size 256 --grid-blocks 1024 \
  --isa e09-base.s --pmc e09-base-pmc.csv --kernel gemm_kernel --expect-mmac
```

示例输出摘要：

```text
[Roofline] AI = 1365.3 FLOPs/B (ridge 244.0) -> Compute-bound | Achieved = 97.34 TFLOPS (29.2% of MMAC peak)
[Static ISA] vgpr=144 (spill=0, OK) | lds=8704 B (<= 32 KiB, OK) | v_mmac=detected
[PMC Findings] SQ_WAIT_INST_LDS high (212.5M) -> Check LDS bank conflicts & double-buffer overlap
```

### SGLang / vLLM `torch.profiler` 热点自动聚合（`parse_sglang_trace.py`）
直接读取框架导出的 `.trace.json` 或 `.trace.json.gz`，按算子大类（`GEMM / MoE / Attention / Norm+RoPE+Act / Comm / KV`）汇总耗时占比、Top-K 内核及 **GPU 忙碌率（`GPU busy / Wall span`）**，一眼识别 Host 派发气泡（见 [4.1 `Qwen3-8B` 实测](../llm-opt/01-framework-profiling.md)）：

```bash
python3 experiments/parse_sglang_trace.py prof/qwen3_b16*_prefill.trace.json.gz prof/qwen3_b16*_decode.trace.json.gz
```

[继续 2.3 · 设备端 ISA（`.s`）反汇编审查](03-isa-and-sim.md)
