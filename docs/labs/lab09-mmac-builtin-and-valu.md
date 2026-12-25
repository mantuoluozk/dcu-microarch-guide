# E07 · MMAC 与 VALU 指令吞吐

**研究问题**　用寄存器常驻操作数和独立累加链，在 BW100 上能测到多少指令吞吐？

本次复测的 MMAC 吞吐约为 333 TFLOPS，口径为 FP16 输入、FP32 累加、16×16×16 指令。结果用于与同卡型、同指令形状的微基准对照。[适用环境](../baselines/bw100-gfx936.md)

## BW100 结果

| 路径 | HIP event 耗时 (ms) | 实测吞吐 (TFLOPS) |
|---|---:|---:|
| VALU FP32，8 路独立链 | 0.8499 | 20.21 |
| MMAC FP16 → FP32，8 路独立链 | 3.2970 | 333.49 |

单依赖链结果为 **10.01 clock64 tick/指令**。[下载原始记录与 ISA](/data/bw100-20261118.zip)

## 复现命令

```bash
cd experiments
hipcc -O3 -std=c++17 --offload-arch=gfx936 08_mmac_builtin_bench.hip -o 08_mmac_builtin_bench
./08_mmac_builtin_bench
```

> **源码：** [08_mmac_builtin_bench.hip](https://github.com/mantuoluozk/dcu-microarch-guide/blob/main/experiments/08_mmac_builtin_bench.hip)
>
> **关联理论：** [1.5 MMAC 矩阵乘加](../02-compute/mmac.md)

## 实验原理：VALU 向量路径 vs MMAC 矩阵路径

DCU 内部为普通逐元素运算与密集矩阵乘加分别设计了两条算术路径：

- **VALU（向量算术单元）**：单条指令让 Wave64 内的 64 个 lane 各自独立完成一次（或打包两次）标量/向量乘加 `a * b + c`（FMA）。
- **MMAC（矩阵乘加引擎）**：通过海光原生内置函数 **`__builtin_hcu_mmac_f32_16x16x16_f16`**，让整个 Wave64 的 64 个 lane 按固定布局协同提供输入片段，**单条指令完成一个 `16 × 16 × 16` 的半精度矩阵乘加并累加到 FP32 结果中**（总计 $2 \times 16 \times 16 \times 16 = \mathbf{8192\text{ FLOPs}}$）。

本实验在操作数常驻寄存器的条件下，直接调用海光 `hcu builtin` 接口，在 BW100（`gfx936`）上实测：

1. **VALU FP32 的极限指令吞吐**（TFLOPS）；
2. **MMAC `16×16×16` FP16→FP32 的极限指令吞吐**（TFLOPS）；
3. **单条 MMAC 指令依赖链的等效周期延迟**（`clock64()` tick/指令）。

## 导出 `.s` 汇编亲眼看看真实指令

用 `hipcc -O3 --offload-arch=gfx936 -save-temps` 导出汇编后，可以看到编译器生成了两条非常关键的底层指令：

1. **VALU 竟然自动生成了打包指令 `v_pk_fma_f32`：**
   ```asm
   v_pk_fma_f32 v[1:2], v[1:2], v[9:10], v[11:12]
   ```
   BW100（`gfx936`）支持 **Packed FP32 FMA**（一条指令同时算 2 个 FP32 FMA），因此实测 VALU FP32 峰值冲到了 **`20.21 TFLOPS`**！

2. **MMAC 直接映射为原生矩阵指令：**
   ```asm
   v_mmac_f32_16x16x16_f16 v[1:4], v[5:6], v[7:8], v[1:4]
   ```
   - `v[5:6]`（2 个 32-bit VGPR = 4 个 FP16）放 $A$；
   - `v[7:8]`（2 个 32-bit VGPR = 4 个 FP16）放 $B$；
   - `v[1:4]`（4 个 32-bit VGPR = 4 个 FP32）既是输入 $C$ 又是输出 $D$；
   - 依赖链测得约 10 个 `clock64()` tick/指令，计时包含循环和测量边界开销。

::: details 查看源码

<<< ../../experiments/08_mmac_builtin_bench.hip{cpp}

:::

::: details 查看原始终端输出

<<< ../public/data/bw100-20261118/e07.txt{text}

:::

## BW1100 进阶实测 · 写回布局与编译器接口 {#bw1100-mmac}

`hcu-isa-bench` 在 2026-12-07 使用 **BW1100（`gfx938`）、DTK 26.04.1、DCC 25.10.0** 测量了多个 MMAC 指令变体。下表选取同为 `16×16×16`、FP16 输入和 FP32 累加的两个用例。吞吐来自操作数已在 VGPR 中的指令微基准，完整 GEMM 的耗时还包含加载、重排和写回。[hcu-isa-bench 实测工程](https://developer.sourcefind.cn/codes/tsoc/hcu-isa-bench)

| 用例 | Lane 0 在第 0 行写回的列 | 指令吞吐（TFLOPS） |
|---|---|---:|
| 普通 FP16（`new_f32_16x16x16_f16`） | 0、4、8、12 | 301.59 |
| `_lit_lts` FP16（`mod_f16_16x16x16_lit_lts`） | 0、1、2、3 | 301.53 |

两个用例的实测吞吐接近，写回时各 lane 负责的列却不同。用例先探测寄存器分量到矩阵坐标的映射，再用小整数矩阵逐项核对 $D=A\times B+C$。表中的列号和吞吐取自项目提交 `91428ee` 的 `evidence/res/`，对应各用例同名的 JSON 文件。换一条指令时，可以像 1.5 的小程序一样先把结果写回矩阵，再逐项对照 CPU 的计算结果。[回到 1.5 的写回布局](../02-compute/mmac.md)

::: tip FP8 内置函数编译失败时，继续看汇编和正确性

在这套环境中，clang 未识别 `__builtin_hcu_mmac_f32_16x16x32_fp8_fp8`（用例 `new_fp8_fp8`）。同一项目改用 `v_mmac_f32_16x16x32_fp8_fp8` 内联汇编（用例 `asm_fp8_fp8`），成功生成指令，并通过矩阵结果校验。排查时可以依次确认编译器能否识别内置函数、汇编器能否生成目标指令，以及运行结果能否通过参考实现的校验。[hcu-isa-bench 源码与失败记录](https://developer.sourcefind.cn/codes/tsoc/hcu-isa-bench)

:::
