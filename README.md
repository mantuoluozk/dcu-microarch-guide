<p align="center">
  <img src="docs/public/dcu-icon.png" width="56" height="56" alt="海光 DCU 微架构指南">
</p>

<h1 align="center">海光 DCU 微架构指南</h1>

<p align="center">从 DCU 微架构执行机制、实机微基准到大模型推理全流程与 AI Agent 算子优化</p>

<p align="center">
  <a href="https://mantuoluozk.github.io/dcu-microarch-guide/"><strong>在线阅读</strong></a> ·
  <a href="https://mantuoluozk.github.io/dcu-microarch-guide/00-plan/methodology.html">优化方法论总纲</a> ·
  <a href="https://mantuoluozk.github.io/dcu-microarch-guide/01-overview/software-stack.html">从 1.1 开始学习</a> ·
  <a href="https://mantuoluozk.github.io/dcu-microarch-guide/05-modeling/auto-analysis.html">Agent 约束卡</a>
</p>

> **第一部分「微架构原理」已完成双算子主线改版**（1.1–1.6），已完成 **BW100（`gfx936`）与 BW1101（`gfx938`）双代同软件栈全量实测**，同步提供**面向 AI Agent 的机器可读硬件约束卡**（`dcu-arch-profile.yaml`）与诊断决策树。

## 项目简介

《海光 DCU 微架构指南》面向大模型推理工程师、底层算子开发者及 AI Coding Agent 辅助优化工作流。全站以 **Fused Add + RMSNorm（访存密集）** 与 **Tiled FP16 GEMM（计算/访存双模态）** 两个大模型推理核心算子贯穿始终，结合 BW100（`gfx936`）与 BW1101（`gfx938`，96 GiB HBM / HSW 全互联）实机压测、设备端 AMDGCN `.s` 汇编与 `hipprof` 硬件 PMC 计数器，建立从现象定位到单变量验证的完整闭环。

## 教程内容

| 模块 | 主要内容 | 状态 |
| --- | --- | :---: |
| [优化方法论总纲](https://mantuoluozk.github.io/dcu-microarch-guide/00-plan/methodology.html) | 四层流水线气泡消除漏斗（L0→L3）+ 四门禁反直觉验证法、硬件档案跨代迁移、Agent 人机协同与软硬反哺机制。 | **已发布** |
| [跨代基线 · BW100 & BW1101](https://mantuoluozk.github.io/dcu-microarch-guide/baselines/bw1100-gfx938.html) | `gfx936` vs `gfx938` 同版 `DTK 26.04.1` 逐项对照：HBM 带宽（`1367 → 1798 GB/s`）、原生 FP8 MMAC（`642.8 TFLOPS`）、HSW 全互联 RCCL（`116.1 GB/s`，`2.45×`）与 Triton 跨代分块反转。 | **已实测** |
| [第一部分 · 微架构原理](https://mantuoluozk.github.io/dcu-microarch-guide/01-overview/software-stack.html) | 双算子主线拆解启动映射、4 组 SIMD、SGPR/VGPR、LDS/Bank Conflict/双缓冲、时间片与三级流水线、32 wave/CU 驻留与 Roofline、MMAC 与 Tiled GEMM 解剖。 | **已完成** |
| [第二部分 · Profiling 工具链](https://mantuoluozk.github.io/dcu-microarch-guide/profiling/01-toolchain-overview.html) | `torch.profiler` 框架热点、`hipprof` PMC 采集与自研 Diff/诊断 CLI、设备端 `.s` ISA 反汇编审查闭环。 | **已完成** |
| [第三部分 · 双代实战实验](https://mantuoluozk.github.io/dcu-microarch-guide/labs/) | E01–E10 全量覆盖合并访存、LDS 冲突、64 路分支发散、Occupancy/ILP、Wave Shuffle、延迟阶梯、MMAC 峰值、融合 Add+RMSNorm 四门禁闭环与推理 Shape GEMM 调优。 | **已实测** |
| [第四部分 · 大模型推理优化](https://mantuoluozk.github.io/dcu-microarch-guide/cases/llm-operators-playbook.html) | SGLang `Qwen3-8B` Dense & `Qwen3.6-35B-A3B` MoE 热点拆解、PCIe TP=2/4/8 RCCL AllReduce 与 IPC 对比、W8A8（465 TOPS）、MoE Grouped GEMM（3.75×）、FA2/PagedAttention（916 GB/s）与六步优化法。 | **已实测** |
| [Agent 微架构约束卡](https://mantuoluozk.github.io/dcu-microarch-guide/05-modeling/auto-analysis.html) | 机器可读 `dcu-arch-profile.yaml`（`gfx936`/`gfx938`）、G1–G9 红线、诊断决策树、零依赖 CLI 工具及开箱即用的 [`skills/dcu-kernel-opt/SKILL.md`](https://github.com/mantuoluozk/dcu-microarch-guide/blob/main/skills/dcu-kernel-opt/SKILL.md)。 | **已发布** |

最新内容与实验归档同步发布至[在线教程](https://mantuoluozk.github.io/dcu-microarch-guide/)，欢迎通过 [Issues](https://github.com/mantuoluozk/dcu-microarch-guide/issues) 反馈问题或提交实测建议。
