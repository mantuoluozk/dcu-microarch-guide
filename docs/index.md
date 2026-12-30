---
layout: home

hero:
  name: 海光 DCU 微架构指南
  text: 从底层执行机制到实机算子调优
  tagline: 以 Fused Add + RMSNorm 与 Tiled FP16 GEMM 两个大模型推理核心算子为主线，结合 BW100 实测拆解 DCU 微架构，并沉淀面向人工与 AI Agent 的算子优化约束卡。
  image:
    src: /hero-dcu.svg
    alt: BW100 DCU 微架构与 Roofline 示意图
  actions:
    - theme: brand
      text: 阅读优化方法论总纲
      link: /00-plan/methodology
    - theme: alt
      text: 从 1.1 开始读原理
      link: /01-overview/software-stack
    - theme: alt
      text: 浏览 E01–E10 实验
      link: /labs/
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
  - title: 第三部分 · BW100 实战实验
    details: 覆盖合并访存、LDS Bank Conflict、分支发散、Occupancy/ILP、延迟阶梯、HCU Builtin MMAC、Triton 融合算子与 GEMM 消融，附可复跑源码与归档数据。
    link: /labs/
    linkText: 打开实验索引
  - title: 第四部分 · 大模型推理优化与 Agent 约束
    details: 覆盖 Prefill/Decode 热点与 HIP Graph、GEMM/量化/MoE、FlashAttention/PagedAttention，并沉淀面向 AI Agent 的机器可读硬件约束卡与诊断决策树。
    link: /cases/llm-operators-playbook
    linkText: 查看案例与方法论
---

## BW100 / gfx936 实测数据一览 {#bw100-gfx936-实测锚点一览}

<div class="kpi-grid">
  <div class="kpi-card">
    <div class="kpi-value">64 CU · Wave64</div>
    <div class="kpi-label">并行硬件规模</div>
    <div class="kpi-sub">实测 32 wave/CU（标称 40）· 64 KiB LDS</div>
  </div>
  <div class="kpi-card">
    <div class="kpi-value">16K / 32K / 8M</div>
    <div class="kpi-label">驱动报告的缓存容量</div>
    <div class="kpi-sub">两类 L1 数据缓存 · L2</div>
  </div>
  <div class="kpi-card">
    <div class="kpi-value">1367.0 GB/s</div>
    <div class="kpi-label">float4 有效拷贝带宽</div>
    <div class="kpi-sub">E01 逻辑 512 MiB · stride=32 跌至 33.6</div>
  </div>
  <div class="kpi-card">
    <div class="kpi-value">333.5 TFLOPS</div>
    <div class="kpi-label">MMAC 指令吞吐</div>
    <div class="kpi-sub">E07 16×16×16 FP16→FP32（VALU 20.2）</div>
  </div>
  <div class="kpi-card">
    <div class="kpi-value">257.1 TFLOPS</div>
    <div class="kpi-label">4096³ FP16 GEMM</div>
    <div class="kpi-sub">E09 rocBLAS · E10 Triton 调优 130.8 · W8A8 464.9 TOPS</div>
  </div>
</div>

::: details 查看完整数据口径与来源链接

| 观测维度 | BW100 实测锚点 | 口径与来源 |
|---|---|---|
| **硬件规模** | `64 CU` · `Wave64` · 实测上限 `32` wave/CU（标称 `40`） | HIP 属性 + 2026-12-25 探针 · [基线档案](baselines/bw100-gfx936.md) |
| **一级/二级缓存** | L1 数据缓存记录 `16 KiB` 和 `32 KiB` · L2 `8 MiB` · LDS 上限 `64 KiB/Block` | KFD 拓扑 + [E06 延迟阶梯](labs/lab08-memory-latency-ladder.md) |
| **有效拷贝带宽** | `1367.01 GB/s`（`float4`），跨步 `stride=32` 跌至 `33.62 GB/s` | 256 MiB 读 + 256 MiB 写（共 512 MiB） · [E01 合并访存](labs/lab01-memory-coalescing.md) |
| **MMAC 指令吞吐** | `333.49 TFLOPS`（FP16→FP32，`16×16×16`），VALU FP32 `20.21 TFLOPS` | 寄存器常驻 8 路独立链 · [E07 MMAC](labs/lab09-mmac-builtin-and-valu.md) |
| **端到端 GEMM** | `rocBLAS 257.08 TFLOPS` · `E09 Triton 基准 97.33` · `E10 Triton 调优 130.79` · `W8A8 464.92 TOPS` | 无 profiler 独立计时 · [E09](labs/lab07-triton-gemm-vs-rocblas.md) · [E10](labs/lab10-triton-gemm-tuning.md) · [4.2](llm-opt/02-gemm-and-moe.md) |

:::

## 推荐阅读顺序

- **先看全局架构与方法论：** 直接阅读 [海光 DCU 大模型推理性能优化方法论总纲](00-plan/methodology.md)（四层流水线气泡消除漏斗 + 四条工程支柱）。
- **第一次接触 DCU 微架构：** 先跑 [1.1 的线程分组对照](01-overview/software-stack.md#add-blocks)，带着自己的结果读完 [1.2](02-compute/cu-and-simt.md) 到 [1.4](04-scheduling/occupancy-and-roofline.md#add-limits)，再试试 [1.5 矩阵乘加](02-compute/mmac.md) 和 [1.6 白板复述](01-overview/whiteboard-review.md)。
- **已有算子开发经验、想直接查数据或排障：** 先看 [BW100 基线档案](baselines/bw100-gfx936.md) 与 [Profiling 工具链](profiling/01-toolchain-overview.md)，再按问题到 [实验索引](labs/index.md) 对照 PMC 与 ISA 证据。
- **需要直接指导 AI Agent 编写/调优 DCU 算子：** 直接取用 [面向 Agent 的微架构约束卡与诊断决策树](05-modeling/auto-analysis.md)（含可机读的 `dcu-arch-profile.yaml` 与 9 条硬红线 G1–G9）。
- **关注专题目标与跨代规划：** 参见 [专题实施方案](00-plan/research-plan.md) 与 [研究路线图](roadmap.md)。
