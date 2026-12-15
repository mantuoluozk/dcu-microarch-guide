<p align="center">
  <img src="docs/public/dcu-icon.png" width="56" height="56" alt="海光 DCU 微架构指南">
</p>

<h1 align="center">海光 DCU 微架构指南</h1>

<p align="center">从理解硬件执行原理到优化大模型推理性能</p>

<p align="center">
  <a href="https://mantuoluozk.github.io/dcu-microarch-guide/"><strong>在线阅读</strong></a> ·
  <a href="https://mantuoluozk.github.io/dcu-microarch-guide/01-overview/software-stack.html">从 1.1 开始学习</a> ·
  <a href="https://mantuoluozk.github.io/dcu-microarch-guide/roadmap.html">更新计划</a>
</p>

> **第一部分「微架构原理」已完成**，共 6 节（1.1–1.6）。第二至第四部分已开放部分内容，后续将陆续更新。

## 项目简介

《海光 DCU 微架构指南》是一套面向初学者和算子开发者的中文教程。我们从 DCU 如何执行一段程序讲起，逐步介绍怎样分析性能瓶颈、选择优化方法，并在真实硬件上验证效果。

教程结合交互式图解、HIP 与 Triton 源码和海光 BW100 实测数据。即使没有 DCU 编程经验，也可以从第一部分循序渐进地学习。

## 教程内容

| 章节 | 主要内容 | 进度 |
| --- | --- | :---: |
| [第一部分 · 微架构原理](https://mantuoluozk.github.io/dcu-microarch-guide/01-overview/software-stack.html) | 理解线程如何协作、数据如何在存储层次间流动，以及硬件如何完成矩阵运算。 | **已完成** |
| [第二部分 · 性能分析工具](https://mantuoluozk.github.io/dcu-microarch-guide/profiling/01-toolchain-overview.html) | 从性能报告中找到耗时较长的算子，结合硬件计数器和汇编分析原因。 | 编写中 |
| [第三部分 · 算子优化实战](https://mantuoluozk.github.io/dcu-microarch-guide/labs/) | 用 HIP 和 Triton 编写算子，学习设计对照实验、衡量优化效果。 | 编写中 |
| [第四部分 · 大模型推理优化](https://mantuoluozk.github.io/dcu-microarch-guide/cases/llm-operators-playbook.html) | 结合算子案例，梳理矩阵乘法、注意力机制和混合专家模型中的优化思路。 | 编写中 |

最新内容和后续计划会同步到[在线教程](https://mantuoluozk.github.io/dcu-microarch-guide/)，欢迎通过 [Issues](https://github.com/mantuoluozk/dcu-microarch-guide/issues) 反馈问题或建议。
