---
layout: home

hero:
  name: 海光 DCU 微架构指南
  text: 从底层执行机制到实机算子调优
  tagline: 以真实 BW100（gfx936）实测、ISA 汇编与 hipprof 硬件计数器为锚点，打通微架构原理与大模型推理优化。
  image:
    src: /hero-dcu.svg
    alt: BW100 DCU 微架构与 Roofline 示意图
  actions:
    - theme: brand
      text: 从 1.1 开始读原理
      link: /01-overview/software-stack
    - theme: alt
      text: 浏览 E01–E10 实验
      link: /labs/
    - theme: alt
      text: 查看 BW100 基线
      link: /baselines/bw100-gfx936

features:
  - title: 第一部分 · 微架构原理
    details: 用同一个 1000 元素向量加法串起 Grid/Block/Wave64/CU、EXEC 分支掩码、存储层级、Occupancy 与 Roofline，再拆透 MMAC 64-Lane 矩阵布局。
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
  - title: 第四部分 · 大模型推理优化
    details: 面向 vLLM / SGLang 推理场景的 GEMM、MoE、Attention 与 KV Cache 优化路线，以及 LSTM Persistent MMAC 案例拆解与通用优化检查清单。
    link: /cases/llm-operators-playbook
    linkText: 查看案例与方法论
---

## BW100 / gfx936 实测锚点一览

<div class="kpi-grid">
  <div class="kpi-card">
    <div class="kpi-value">64 CU · Wave64</div>
    <div class="kpi-label">并行硬件规模</div>
    <div class="kpi-sub">每 CU 最多 40 wave · 64 KiB LDS</div>
  </div>
  <div class="kpi-card">
    <div class="kpi-value">16K / 32K / 8M</div>
    <div class="kpi-label">实测缓存层级</div>
    <div class="kpi-sub">标量 L1 · 向量 L1 · 共享 L2</div>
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
    <div class="kpi-sub">E09 rocBLAS · Triton 基准 97.3</div>
  </div>
</div>

::: details 查看完整数据口径与来源链接

| 观测维度 | BW100 实测锚点 | 口径与来源 |
|---|---|---|
| **硬件规模** | `64 CU` · `Wave64` · 每 CU 最多 `40` wave | HIP 运行时属性 · [基线档案](baselines/bw100-gfx936.md) |
| **一级/二级缓存** | 标量 L1 `16 KiB` · 向量 L1 `32 KiB` · L2 `8 MiB` · LDS `64 KiB/Block` | KFD 拓扑 + [E06 延迟阶梯](labs/lab08-memory-latency-ladder.md) |
| **有效拷贝带宽** | `1367.01 GB/s`（`float4`），跨步 `stride=32` 跌至 `33.62 GB/s` | 256 MiB 逻辑读写 · [E01 合并访存](labs/lab01-memory-coalescing.md) |
| **MMAC 指令吞吐** | `333.49 TFLOPS`（FP16→FP32，`16×16×16`），VALU FP32 `20.21 TFLOPS` | 寄存器常驻 8 路独立链 · [E07 MMAC](labs/lab09-mmac-builtin-and-valu.md) |
| **端到端 GEMM** | `rocBLAS 257.08 TFLOPS` vs `Triton 基准 97.33 TFLOPS`（`4096³` FP16） | 无 profiler 独立计时 · [E09 GEMM](labs/lab07-triton-gemm-vs-rocblas.md) |

:::

## 推荐阅读顺序

- **第一次接触 GPU / DCU 微架构：** 按顺序通读 [1.1](01-overview/software-stack.md) → [1.6 白板复述](01-overview/whiteboard-review.md)，跟着每节的动手命令跑一遍 `tutorial_add` 和 `tutorial_mmac_tile`。
- **已有算子开发经验、想直接查数据或排障：** 先看 [BW100 基线档案](baselines/bw100-gfx936.md) 与 [Profiling 工具链](profiling/01-toolchain-overview.md)，再按问题到 [实验索引](labs/index.md) 对照 PMC 与 ISA 证据。
- **关注专题目标与跨代规划：** 参见 [专题实施方案](00-plan/research-plan.md) 与 [研究路线图](roadmap.md)。
