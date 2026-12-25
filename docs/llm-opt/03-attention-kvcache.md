# 4.3 Attention 与 KV Cache 访存优化

在长上下文与高并发大模型推理中，Attention 的瓶颈随阶段剧烈切换：Prefill 阶段需要在高计算密度下消除 $O(S^2)$ 中间注意力矩阵的 HBM 读写；Decode 阶段则需要从离散分页的 KV Cache 中高效率拉取长历史序列，是纯粹的 HBM 带宽与非规则访存挑战。

---

## 1. Prefill：FlashAttention 的片上融合与三项微架构抓手

标准非融合 Attention 需要把 `S × S` 的 `QK^T` 分数矩阵与 Softmax 概率矩阵反复写回 HBM，当上下文长度 `S = 8192` 或 `32768` 时，中间流量与显存占用会直接失控。FlashAttention 将 `Q × K^T → Online Softmax → P × V` 融合成单个分块 Kernel，在 DCU 上直接对应第一部分的全部核心机制：

1. **两次 MMAC 与寄存器布局衔接**：
   - 第一步 `S_tile = Q_tile × K_tile^T` 通过 `v_mmac` 算出的结果保存在各 lane 的 FP32 累加器 VGPR 中；
   - Online Softmax 就地计算行最大值 `m` 与指数和 `l` 后，需要将概率块 `P_tile` 重新转为 FP16 并按第二次 `v_mmac`（`P_tile × V_tile`）的输入 Lane 布局打包。若能通过寄存器级布局对齐减少经由 LDS 中转重排的次数，可显著降低 `SQ_WAIT_INST_LDS`。
2. **Online Softmax 规约：Wave Shuffle + SFU**：
   - 每个 `K/V` 分块迭代都要做一次行级 `max` 与 `sum` 规约，属于典型的高频小行宽规约。结合 [1.3 与 E05](../03-memory/memory-hierarchy.md#区分三种等待)，应优先使用 Wave64 寄存器级 `__shfl_down` / DPP 完成波内规约，避免在热循环内引入多余的 LDS 读写与 `s_barrier`。
   - Softmax 中的 `exp` 走 SFU 特殊函数路径（常用以 2 为底的快速指数 `exp2` 配合缩放因子 `1/sqrt(d) * log2(e)` 减少指令数）。
3. **LDS 32 KiB 台阶与 VGPR 零溢出**：
   - FlashAttention 需要同时维护 `O` 累加器、`m`/`l` 统计量以及 `K/V` 双缓冲 Tile，VGPR 压力极高。必须严格遵守 [Agent 约束卡](../05-modeling/auto-analysis.md) 中的 **G1（`scr == 0`）** 与 **G4（LDS 不盲目越过 32 KiB 悬崖）**，用 XOR Swizzle 替代 Padding 节省 LDS 空间。

---

## 2. Decode：PagedAttention 与 KV Cache 访存优化

Decode 阶段每次查询 `Q` 只有 1 个 token，需要扫描整个历史长度 `S_kv` 的 Key 与 Value 缓存。举例计算数量级：假设 GQA 8 个 KV Head、Head Dim `128`、FP16（每元素 2 B）、单请求上下文 `S_kv = 8192`、并发 `Batch = 16`：
- 仅单层单步解码需要读取的 KV Cache 字节数就高达 `16 × 2 (K+V) × 8 × 128 × 8192 × 2 B = 512 MiB`；
- 按 BW100 实测有效显存带宽 `~1.3 TB/s` 计算，仅单层 KV 读取下限就约 `0.39 ms`，此时算子几乎 100% 为 **HBM 带宽受限（Memory-bound）**。

在 PagedAttention（将 KV Cache 按固定 Block/Page 大小离散分配）中，微架构优化聚焦四个问题：

1. **消除非合并访存（Coalescing）与拉满 128-bit 宽加载**：
   - 如 [E01 实测](../labs/lab01-memory-coalescing.md)所示，跨步访问会让 BW100 带宽从 `1367 GB/s` 暴跌至 `33.6 GB/s`。KV Cache 的内存排布必须让同一 Wave64 内的相邻 lane 沿最内层连续维度（通常是 `head_dim` 切片或打包的 `x` 维）发出对齐的 `128-bit`（`float4` / 8×FP16）连续读取。
2. **解决长上下文单请求并发不足（Split-KV / FlashDecoding）**：
   - 当 `Batch` 很小（如 `Batch = 1 ~ 4`）且 KV Head 数很少（如 GQA `num_kv_heads = 4` 或 `8`）时，若按 `(Batch, num_kv_heads)` 派发 Block，总 Block 数只有 `4 ~ 32` 个，连 BW100 的 **64 个 CU** 都铺不满，导致严重的算力与带宽空置。
   - **解法**：沿序列长度 `S_kv` 维度做 **Split-KV（FlashDecoding）**，把长历史切成多段分给 64 个 CU 并行读取并计算局部注意力，最后用一个轻量规约 Kernel 合并各段的 `(O, m, l)`。
3. **利用 GQA 复用与 L2 缓存局部性**：
   - GQA 中多个 Query Head（如 8 个 Q Head）共享同一份 KV Head。将共享同一 KV Head 的多个 Q Head 安排在**同一个 Block / 同一个 CU** 内联合计算，可直接复用已读入寄存器或 8 MiB L2 的 KV 数据，把 KV 的 HBM 读取量降低数倍（甚至可在大组比 GQA 中把 Decode Attention 转化为小规模 MMAC 计算）。
4. **KV Cache 量化（FP8 / INT8）**：
   - 将 KV Cache 压缩为 8-bit 可直接减半 HBM 读写量；在 BW100（`gfx936`）上使用 INT8/FP8 KV Cache 时，同样要遵循 1.2 的 VALU 串行红线，将反量化缩放与类型转换指令尽量精简并向量化打包。

---

## 3. 后续实机验证清单（待补充 BW100 压测数据）

- [ ] **Prefill FlashAttention**：在 BW100 上对比不同 `head_dim (64/128)` 与长上下文 `S = 4096 / 16384` 的 `lightop` / Triton 实现，导出 `.s` 核对 `v_mmac`、`scr` 与 `s_barrier` 数量。
- [ ] **Decode PagedAttention / FlashDecoding**：测量不同 Page Size、Split-KV 切分数与 GQA 组比下的实际 HBM 有效带宽（对比 BW100 `1.367 TB/s` 基线）。
- [ ] **稀疏注意力（Sparse Attention）**：针对非规则块索引访存，评估波内负载均衡与 L2 命中率。
