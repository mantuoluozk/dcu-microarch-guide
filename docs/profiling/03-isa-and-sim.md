# 2.3 ISA 反汇编分析与仿真工具（DCUSIM 待补充）

阅读设备端 AMDGCN `.s` 汇编是连接高层 HIP/Triton 代码与硬件执行机制的直接手段，也是 [Agent 自动优化闭环](../05-modeling/auto-analysis.md) 中 **Gate 2（静态 ISA 审查）** 的核心输入。

---

## 1. 如何导出设备端 AMDGCN ISA

### HIP Kernel 导出

```bash
hipcc -O3 -std=c++17 --offload-arch=gfx936 -save-temps my_kernel.hip -o my_kernel
# 在当前目录查找 *-hip-amdgcn-*.s 汇编文件
```

### Triton Kernel 导出

```python
compiled = my_triton_kernel[grid](...)
with open("my_kernel_isa.s", "w") as f:
    f.write(compiled.asm["amdgcn"])
```

---

## 2. `.s` 汇编 6 项静态检查点与一键命令（覆盖静态红线 G1–G7）

导出 `.s` 文件后，先用下面一组命令完成快速静态体检，再决定是否进入耗时测量：

```bash
# 1. 元数据资源核对（检查 VGPR <= 256、vgpr_spill_count == 0、SGPR <= 100、LDS 是否越过 32 KiB 悬崖）
grep -E '\.(vgpr_count|vgpr_spill_count|sgpr_count|sgpr_spill_count|group_segment_fixed_size|private_segment_fixed_size)' my_kernel.s

# 2. 确认是否存在 Scratch 溢出访存指令（正常应无输出）
grep -nE 'scratch_load|scratch_store' my_kernel.s | head -n 20

# 3. 统计核心指令分布（矩阵指令、128-bit 向量加载、LDS 宽加载、同步屏障、跨 Lane 规约）
grep -cE '\bv_mmac_' my_kernel.s
grep -cE 'global_load_dwordx4|buffer_load_dwordx4' my_kernel.s
grep -cE 'ds_read_b128' my_kernel.s
grep -cE '\bs_barrier\b' my_kernel.s
grep -cE 'ds_bpermute|v_perm|_dpp' my_kernel.s
```

逐项判读标准：

1. **资源元数据与零溢出（G1 / G4 / G5）**：
   - `.vgpr_spill_count` 必须为 `0`（BW100 重度溢出可暴跌 `22.9×`）；
   - `.sgpr_count` 逼近或达到 `100` 时警惕向 VGPR 溢出；
   - `.group_segment_fixed_size` 若略超 `32768 B`（例如双缓冲 + Padding），需核对是否触发单 CU `2 → 1 Block` 的 `1.75×` 悬崖。
2. **异步访存与 `s_waitcnt` 重叠**：查看 `global_load_*` 与 `s_waitcnt vmcnt(k)` 之间是否穿插了独立计算指令；双缓冲循环中应能看到 `vmcnt(1)` 或类似非零等待以维持在途预取。
3. **分支形态**：全波一致跳转为 `s_cbranch_scc`，短分支谓词化为 `v_cndmask_b32`，波内发散为 `s_and_saveexec_b64`。
4. **矩阵指令生成（G6）**：Compute-bound GEMM 必须看到 `v_mmac_*`；在 BW100（`gfx936`）上不可出现 `gfx938+` 专属的 `_lit_lts` 或 FP8 指令。
5. **宽访存与 L2 保护**：访存密集型算子应优先生成 `global_load_dwordx4`（128-bit）与 `ds_read_b128`（BW100 实测 `18.39 TB/s`）；流式冷权重非临时加载会带有 `glc slc` 标记。
6. **跨 Lane 规约**：行规约（RMSNorm / Softmax）应看到 `ds_bpermute` / `_dpp` 指令配合极少量 `s_barrier`（如 E08 仅 2 次），而非多轮纯 LDS 树屏障。

### 真实 `.s` 元数据与双缓冲流水片段速读

打开导出的 `.s` 文件末尾的 `amdhsa.kernels` 元数据段与内循环指令，可按如下注释逐行核对：

```asm
; --- 1. 文件末尾的静态资源元数据（判断是否触发 G1 / G4 / G5 悬崖） ---
.vgpr_count:                 128      ; <= 256（BW100 物理堆 192 KiB/SIMD）
.vgpr_spill_count:           0        ; 必须为 0（G1 红线）
.sgpr_count:                 64       ; 硬上限 100，超限会溢出到 VGPR
.group_segment_fixed_size:   32768    ; 恰好卡住 32 KiB（2 blk/CU，未越 G4 悬崖）
.private_segment_fixed_size: 0        ; Scratch 私有内存字节数，正常应为 0

; --- 2. 典型的计算-访存重叠内循环片段 ---
global_load_dwordx4  v[16:19], v[0:1], off     ; 预取下一轮 K 的 128-bit 全局数据
ds_read_b128         v[20:23], v2              ; 从 LDS 宽加载当前轮 A/B 片段
s_waitcnt            lgkmcnt(0)                ; 仅等当前 LDS 读取到达 VGPR
v_mmac_f32_16x16x16_f16 v[32:35], v[20:21], v[22:23], v[32:35] ; 矩阵乘加（此时全局加载仍在途飞行）
s_waitcnt            vmcnt(1)                  ; 允许最新 1 批显存请求继续飞行，实现双缓冲重叠
```

（注：G8“禁止凭单 PMC 判提速”与 G9“`page_size % 64 == 0`”属于动态计时与运行时部署红线，需配合 2.2 的独立计时与 `diagnose_kernel.py` 校验。）

---

## 3. 微架构仿真工具：DCUSIM（待补充）

> 待获取到研发侧提供的 DCUSIM 工具版本后，在此补充：
> - 仿真环境配置与 Trace 输入准备
> - 指令发射流水线、Scoreboard 停顿与资源冲突的微架构级可视化分析方法
> - 实测 `hipprof` PMC 与 DCUSIM 仿真结果的交叉验证案例
