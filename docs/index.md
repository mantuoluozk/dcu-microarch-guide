---
layout: home

hero:
  name: 海光 DCU 微架构指南
  text: 从底层执行机制到实机算子调优
  tagline: 以 Fused Add + RMSNorm 与 Tiled FP16 GEMM 两个大模型推理核心算子为主线，结合 BW100（gfx936）与 BW1101（gfx938）双代实测拆解 DCU 微架构，并沉淀面向人工与 AI Agent 的算子优化约束卡。
  image:
    src: /hero-dcu.svg
    alt: DCU 微架构与 Roofline 示意图
  actions:
    - theme: brand
      text: 阅读优化方法论总纲
      link: /00-plan/methodology
    - theme: alt
      text: 从 1.1 开始读原理
      link: /01-overview/software-stack
    - theme: alt
      text: 双代实测基线对照
      link: /baselines/bw1100-gfx938
    - theme: alt
      text: Agent 微架构约束卡
      link: /05-modeling/auto-analysis

features:
  - title: 第一部分 · 微架构原理
    details: 以 Fused Add + RMSNorm（访存密集）与 Tiled FP16 GEMM（计算密集）两个具体算子贯穿 1.1–1.6，逐层拆解线程分组、SIMD、LDS、Occupancy、Roofline 与 MMAC。
    link: /01-overview/software-stack
    linkText: 进入原理篇
  - title: 第二部分 · Profiling 工具链
    details: 梳理 torch.profiler、hipprof 硬件 PMC 采集、自研 CSV 聚合解析器与设备端 ISA 汇编检查点，建立从耗时到根因的定位闭环。
    link: /profiling/01-toolchain-overview
    linkText: 查看工具链
  - title: 第三部分 · 双代底层与算子实战
    details: 覆盖合并访存、LDS 冲突、64 路分支发散、Occupancy/ILP、延迟阶梯、MMAC 峰值、融合 Add+RMSNorm 四门禁闭环与推理 Shape GEMM 调优，附可复跑源码与归档数据。
    link: /labs/
    linkText: 打开实验索引
  - title: 第四部分 · 大模型推理优化与 Agent 约束
    details: 覆盖 Prefill/Decode 热点与 HIP Graph、PCIe vs HSW 多卡通信、W8A8/FP8/MoE、FA2/PagedAttention，并沉淀面向 AI Agent 的双代硬件约束卡与诊断决策树。
    link: /cases/llm-operators-playbook
    linkText: 查看案例与方法论
---

## BW100（`gfx936`）& BW1101（`gfx938`）双代实测一览 {#bw100-gfx936-实测锚点一览}

<div class="kpi-grid">
  <div class="kpi-card">
    <div class="kpi-value">64 CU · Wave64</div>
    <div class="kpi-label">并行硬件与显存</div>
    <div class="kpi-sub">两代实测均 32 wave/CU · 64 → 96 GiB HBM</div>
  </div>
  <div class="kpi-card">
    <div class="kpi-value">1367 → 1798 GB/s</div>
    <div class="kpi-label">float4 有效拷贝带宽</div>
    <div class="kpi-sub">E01 逻辑 512 MiB · BW1101 提升 +31.5%</div>
  </div>
  <div class="kpi-card">
    <div class="kpi-value">333.5 / 642.8 TF</div>
    <div class="kpi-label">MMAC 峰值算力</div>
    <div class="kpi-sub">BW100 FP16 · BW1101 解锁原生 FP8</div>
  </div>
  <div class="kpi-card">
    <div class="kpi-value">257 → 308.8 TF</div>
    <div class="kpi-label">4096³ 端到端 GEMM</div>
    <div class="kpi-sub">FP16 rocBLAS · INT8 W8A8 达 476.4 TOPS</div>
  </div>
  <div class="kpi-card">
    <div class="kpi-value">47.5 → 116.1 GB/s</div>
    <div class="kpi-label">8 卡多卡互联带宽</div>
    <div class="kpi-sub">RCCL 64 MiB · PCIe vs HSW 全互联（2.45×）</div>
  </div>
</div>

::: details 查看完整双代数据口径与来源链接

| 观测维度 | BW100（`gfx936`） | BW1101（`gfx938`） | 口径与来源 |
|---|---|---|---|
| **硬件规模** | `64 CU` · `1300 MHz` · `64 GiB` · 实测 `32 wave/CU` | `64 CU` · `1350 MHz` · **`96 GiB`** · 实测 `32 wave/CU` | [BW100 档案](baselines/bw100-gfx936.md) · [BW1101 档案](baselines/bw1100-gfx938.md) |
| **缓存层级** | L1 向量 `32K` / 标量 `16K` · L2 `8 MiB` · LDS `64 KiB` | L1 向量 `32K` / 标量 `16K` · L2 `8 MiB` · LDS `64 KiB` | KFD 拓扑 + [E06 延迟阶梯](labs/lab08-memory-latency-ladder.md) |
| **有效拷贝带宽** | `1367.01 GB/s`（`stride=32` 跌至 `33.62 GB/s`） | **`1798.00 GB/s`**（+31.5%，`stride=32` `55.91 GB/s`） | 256 MiB 读 + 256 MiB 写 · [E01](labs/lab01-memory-coalescing.md) |
| **MMAC 指令吞吐** | FP16 `333.49 TFLOPS` · INT8 `662.75 TOPS`（无 FP8） | FP16 `327.80 TFLOPS` · **原生 FP8 `642.81 TFLOPS`** | 寄存器常驻 8 路独立链 · [E07](labs/lab09-mmac-builtin-and-valu.md) |
| **端到端 GEMM** | `rocBLAS 260.2` · `Triton 130.8 TF` · `W8A8 464.9 TOPS` | **`rocBLAS 308.8`** · `Triton 143.6 TF` · **`W8A8 476.4 TOPS`** | `4096³` 无 profiler 计时 · [E10](labs/lab10-triton-gemm-tuning.md) · [4.2](llm-opt/02-gemm-and-moe.md) |
| **Attention / KV** | FA2 Prefill `114.2 TF` · Paged Decode `916.5 GB/s` | **FA2 Prefill `196.8 TF`** · **DTK 26.10 Decode `1280.9 GB/s`** | GQA 32:8, `S=8192` · [4.3](llm-opt/03-attention-kvcache.md) · [BW1101 档案](baselines/bw1100-gfx938.md) |
| **8 卡多卡互联** | PCIe `TP=8` `AllReduce 47.49 GB/s` | **HSW 全互联 `TP=8` `116.11 GB/s`（`2.45×`）** · `EP=8` `All-to-All 84.81 GB/s` | `64 MiB` BF16 · [4.1](llm-opt/01-framework-profiling.md) · [BW1101 档案](baselines/bw1100-gfx938.md) |

:::

## 推荐阅读顺序

- **先看全局架构与方法论：** 直接阅读 [海光 DCU 大模型推理性能优化方法论总纲](00-plan/methodology.md)（四层流水线气泡消除漏斗 + 四条工程支柱）。
- **第一次接触 DCU 微架构：** 先跑 [1.1 的线程分组对照](01-overview/software-stack.md#add-blocks)，带着自己的结果读完 [1.2](02-compute/cu-and-simt.md) 到 [1.4](04-scheduling/occupancy-and-roofline.md#add-limits)，再试试 [1.5 矩阵乘加](02-compute/mmac.md) 和 [1.6 白板复述](01-overview/whiteboard-review.md)。
- **已有算子开发经验、想直接查数据或跨代对照：** 先看 [BW100 基线档案](baselines/bw100-gfx936.md)、[BW1101 跨代基线档案](baselines/bw1100-gfx938.md) 与 [Profiling 工具链](profiling/01-toolchain-overview.md)，再按问题到 [实验索引](labs/index.md) 对照 PMC 与 ISA 证据。
- **需要直接指导 AI Agent 编写/调优 DCU 算子：** 直接取用 [面向 Agent 的微架构约束卡与诊断决策树](05-modeling/auto-analysis.md)（含可机读的 `dcu-arch-profile.yaml` 与 9 条硬红线 G1–G9）。
- **关注专题目标与跨代规划：** 参见 [专题实施方案](00-plan/research-plan.md) 与 [研究路线图](roadmap.md)。
