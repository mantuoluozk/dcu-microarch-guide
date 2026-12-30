# 2.1 框架级热点与软件栈探测

在动手优化任何算子之前，必须先建立<strong>“从上层框架 → 底层共享库 → 硬件规格 → 汇编与计数器”</strong>的完整可观测闭环。第二部分按由宏观到微观的排查顺序组织为三节：
- **[2.1 本节] 框架级热点与软件栈探测**：用 `torch.profiler` 定位热点算子与 GPU 忙碌率，并用探测脚本核对 DTK/HSA 动态库与硬件规格；
- **[2.2 PMC 采集与自动诊断](02-hipprof-and-parser.md)**：用 `hipprof --pmc` 采集硬件计数器，结合仓库自研三款 CLI 工具完成自动 Diff 与红线诊断；
- **[2.3 设备端 ISA（`.s`）反汇编审查](03-isa-and-sim.md)**：导出 AMDGCN `.s` 汇编，逐项核对 `v_mmac`、`vgpr_spill_count`、LDS 与 `s_waitcnt` 流水重叠。

---

## 1. 海光 DCU 性能分析工具矩阵

| 层级 | 实战工具 | 主要用途 | 对应章节 |
|---|---|---|---|
| **框架级（L1）** | `torch.profiler` + `parse_sglang_trace.py` | 抓取 PyTorch / vLLM / SGLang 算子耗时占比、GPU 忙碌率与底层实际派发 Kernel | [本节第 4 节](#_4-框架级热点抓取-torch-profiler-最小用法) · [4.1](../llm-opt/01-framework-profiling.md) |
| **Kernel / PMC 级（L2–L3）** | `/opt/dtk/bin/hipprof`（`--pmc` / `--hip-trace`） | 抓取 HIP API 时间线与硬件性能计数器，定位 Spill、Bank Conflict、L2 Miss 与 Stall | [2.2 PMC 采集与自动诊断](02-hipprof-and-parser.md) |
| **指令 / 汇编级（Gate 2）** | `hipcc -save-temps` / Triton `compiled.asm` | 导出设备端 AMDGCN ISA（`.s`），静态核对 `.vgpr_count`、`s_waitcnt` 与 `v_mmac` | [2.3 设备端 ISA 反汇编审查](03-isa-and-sim.md) |
| **自研自动诊断 CLI** | `parse_hipprof_pmc.py` / `diff_hipprof_pmc.py` / `diagnose_kernel.py` | 自动聚合 PMC CSV、对比优化前后差异并按 `dcu-arch-profile.yaml` 触发 G1–G9 告警 | [2.2](02-hipprof-and-parser.md) · [Agent 约束卡](../05-modeling/auto-analysis.md) |

---

## 2. 软件栈链路与算子库探测（`09_hygon_ops_and_stack.py`）

通过读取 `/proc/self/maps` 与 Python 模块元数据，快速摸清当前容器加载的 HIP/DTK/HSA 动态库以及已安装的算子库：

```python title="experiments/advanced/09_hygon_ops_and_stack.py"
import importlib
import os
import torch


def trace_loaded_libs():
    print("=== 1. Software Stack Probe (PyTorch -> HIP/DTK -> HSA) ===")
    print(f"  torch.__version__ : {torch.__version__}")
    print(f"  torch.version.hip : {getattr(torch.version, 'hip', None)}")
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        print(f"  Device 0          : {props.name}")
        print(f"  gcnArchName       : {getattr(props, 'gcnArchName', 'N/A')}")
        print(f"  CU count          : {props.multi_processor_count}")

    maps_path = "/proc/self/maps"
    if os.path.exists(maps_path):
        keywords = ("libamdhip64", "libhsa-runtime64", "librocblas", "libhipblas", "librccl", "libMIOpen")
        found = set()
        with open(maps_path, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                for kw in keywords:
                    if kw in line and ".so" in line:
                        path = line.strip().split()[-1]
                        found.add((kw, path))
        print("\n  Loaded Runtime Shared Libraries:")
        for kw, path in sorted(found):
            print(f"    {kw:<18s} -> {path}")
```

### BW100 实验环境输出

```text
$ python3 advanced/09_hygon_ops_and_stack.py
=== 1. Software Stack Probe (PyTorch -> HIP/DTK -> HSA) ===
  torch.__version__ : 2.5.1
  torch.version.hip : 6.3.26093
  Device 0          : BW100
  gcnArchName       : gfx936:sramecc+:xnack-
  CU count          : 64

  Loaded Runtime Shared Libraries:
    libMIOpen          -> /opt/dtk-26.04/lib/libMIOpen-recommend.so
    libMIOpen          -> /opt/dtk-26.04/lib/libMIOpen.so.1.0
    libhipblas         -> /opt/dtk-26.04/lib/libhipblas.so.2.3
    libhipblas         -> /opt/dtk-26.04/lib/libhipblaslt.so.0.10
    libhsa-runtime64   -> /opt/hyhal/lib/libhsa-runtime64.so.1.11.0
    librccl            -> /opt/dtk-26.04/lib/librccl.so.1.0
    librocblas         -> /opt/dtk-26.04/lib/librocblas.so.4.3

=== 2. HYGON / ROCm Operator Libraries Probe ===
  [INSTALLED] triton     | ver=3.1.0
  [INSTALLED] lightop    | ver=0.6.0
  [INSTALLED] vllm       | ver=0.11.0
```

---

## 3. 硬件基础规格探测（`01_device_info_and_isa.hip`）

运行 [01_device_info_and_isa.hip](https://github.com/mantuoluozk/dcu-microarch-guide/blob/main/experiments/01_device_info_and_isa.hip) 获取 `hipDeviceProp_t` 全量参数：

```text
$ ./01_device_info_and_isa
=== Device 0: BW100 ===
  gcnArchName                : gfx936:sramecc+:xnack-
  CU count (multiProcessor)  : 64
  warpSize (Wavefront size)  : 64
  Max threads / CU           : 2560 (Max Waves/CU = 40)
  Max threads / Block        : 1024
  LDS (sharedMemPerBlock)    : 64 KB
  Regs / Block (32-bit)      : 196608
  L2 Cache Size              : 8192 KB
  Global Mem                 : 63.98 GB
  Memory Bus Width           : 4096-bit
  Memory Clock Rate          : 1800.00 MHz
  Core Clock Rate            : 1300.00 MHz
  Theoretical Peak HBM BW*   : 1843.2 GB/s (DDR approx)
```

> **口径注记**：运行时属性报告的 `Max Waves/CU = 40` 为硬件标称上限；在 BW100（`gfx936`，DTK 26.04.1）上，HIP Occupancy API 与硬件 `hw_id` 实测驻留上限均封顶在 **`32 wave/CU`（`2048 线程/CU`）**，建模与调优统一按 32 wave/CU 核算（详见 [1.4 驻留口径](../04-scheduling/occupancy-and-roofline.md) 与 [BW100 基线档案](../baselines/bw100-gfx936.md)）。

---

## 4. 框架级热点抓取：`torch.profiler` 最小用法

在优化具体算子前，先用 `torch.profiler` 确认耗时大户、底层实际派发的 Kernel 名称以及 GPU 忙碌率（`ProfilerActivity.CUDA` 在海光 ROCm/DTK PyTorch 中自动映射至 DCU 设备流）：

```python
import torch

activities = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
with torch.profiler.profile(activities=activities) as prof:
    y = torch.matmul(x, w)
    torch.cuda.synchronize()

print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=10))
# 导出 Chrome / Perfetto 时间线，配合 experiments/parse_sglang_trace.py 自动聚合
prof.export_chrome_trace("trace.json")
```

真实大模型推理框架（SGLang / vLLM）的端到端 Trace 采集与 Prefill/Decode 热点拆解实战，请见 [4.1 推理热点分析与系统级瓶颈](../llm-opt/01-framework-profiling.md)。
