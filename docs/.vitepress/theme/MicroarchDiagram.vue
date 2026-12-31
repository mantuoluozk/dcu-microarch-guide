<script setup lang="ts">
defineProps<{
  kind:
    | 'mapping'
    | 'divergence'
    | 'compute'
    | 'memory'
    | 'chip-memory'
    | 'pyramid'
    | 'swizzle'
    | 'pipeline'
    | 'latency'
    | 'mmac'
    | 'funnel'
    | 'stack'
}>()
</script>

<template>
  <figure v-if="kind === 'mapping'" class="microarch-figure">
    <div class="mapping">
      <section class="panel">
        <strong>软件划分任务</strong>
        <p>Grid · 4 个 Block，每个 256 个线程</p>
        <ol class="blocks" aria-label="Grid 的四个 Block">
          <li>Block 0</li><li>Block 1</li><li>Block 2</li><li>Block 3</li>
        </ol>
        <p>以 Block 3 为例，每 64 个线程组成一个 wave</p>
        <ol class="blocks" aria-label="Block 3 中的四个 wave">
          <li>Wave 0</li><li>Wave 1</li><li>Wave 2</li><li>Wave 3</li>
        </ol>
      </section>
      <span class="handoff">按 Block 分发</span>
      <section class="panel hardware">
        <strong>硬件分配资源</strong>
        <p>任务分发逻辑按可用资源将 Block 分配到 CU。</p>
        <p class="boxed"><strong>示例 CU</strong><br>Block 3 的四个 wave 在同一 CU 上执行。</p>
        <p><strong class="residency-emphasis">同一个 CU 可以驻留多个 Block。</strong> 能同时驻留多少，取决于寄存器、LDS 等资源。</p>
      </section>
    </div>
    <figcaption>HIP 编程模型，采用 BW100 的 Wave64 举例。CU 编号和 Block 的实际执行顺序由设备决定。</figcaption>
  </figure>

  <figure v-else-if="kind === 'compute'" class="microarch-figure">
    <div class="panel">
      <strong>CU 内的 wave 调度</strong>
      <p>驻留 wave 提供待执行工作。调度器按依赖和资源选择可发射的指令。</p>
      <ul class="blocks">
        <li><strong>SALU</strong><br>统一数据与标量控制</li>
        <li><strong>VALU</strong><br>按有效 lane 运算</li>
        <li><strong>VMEM</strong><br>发出向量访存</li>
        <li><strong>MMAC 指令路径</strong><br>协作执行矩阵乘加</li>
      </ul>
    </div>
    <figcaption>CU 功能示意。各代设备的执行资源组织与共享方式以对应架构资料为准。</figcaption>
  </figure>

  <figure v-else-if="kind === 'memory'" class="microarch-figure">
    <div class="panel">
      <strong>向量加法 · 逐元素访问</strong>
      <ol class="steps">
        <li>全局内存读取 A、B</li>
        <li>结果回到 VGPR</li>
        <li>VALU 完成加法</li>
        <li>写回全局内存 C</li>
      </ol>
    </div>
    <div class="panel">
      <strong>分块运算 · 同一个 Block 复用数据</strong>
      <ol class="steps">
        <li>从全局内存读入</li>
        <li>线程将数据写入 LDS</li>
        <li>Block 同步后协作读取</li>
        <li>消费数据并计算</li>
      </ol>
    </div>
    <figcaption>功能路径示意。全局访问可能由缓存服务，具体路径取决于指令和访问模式。</figcaption>
  </figure>

  <figure v-else-if="kind === 'divergence'" class="microarch-figure">
    <div class="panel">
      <strong>Wave64 遇到 if / else 分支发散时的串行执行轨迹（示意前 16 个 lane）</strong>
      <div class="div-timeline">
        <div class="div-row">
          <span class="div-label">① 执行 if 路径<br><small>EXEC = 原值 &amp; VCC</small></span>
          <div class="div-cells">
            <span v-for="i in 16" :key="'if'+i" :class="i % 2 === 1 ? 'cell-if' : 'cell-off'">L{{ i - 1 }}</span>
          </div>
          <span class="div-note">偶 lane 干活 · 奇 lane 屏蔽空转</span>
        </div>
        <div class="div-row">
          <span class="div-label">② 执行 else 路径<br><small>EXEC = 原值 &amp; ~VCC</small></span>
          <div class="div-cells">
            <span v-for="i in 16" :key="'el'+i" :class="i % 2 === 0 ? 'cell-else' : 'cell-off'">L{{ i - 1 }}</span>
          </div>
          <span class="div-note">奇 lane 干活 · 偶 lane 屏蔽空转</span>
        </div>
        <div class="div-row">
          <span class="div-label">③ 分支汇合<br><small>恢复原始 EXEC</small></span>
          <div class="div-cells">
            <span v-for="i in 16" :key="'mg'+i" class="cell-if">L{{ i - 1 }}</span>
          </div>
          <span class="div-note">恢复分支前参与的 lane</span>
        </div>
      </div>
    </div>
    <figcaption>Lane-divergent 分支串行化示意（实机如分支体极短，编译器可能用 v_cndmask 谓词化替代跳转）。</figcaption>
  </figure>

  <figure v-else-if="kind === 'chip-memory'" class="microarch-figure">
    <div class="chip-onchip">
      <div class="chip-badge">芯片内部（片上 On-Chip）· BW100（gfx936）</div>
      <div class="chip-cu-row">
        <div class="cu-detail">
          <div class="cu-header"><strong>CU 0</strong><span>展开内部存储布局</span></div>
          <div class="cu-simd-box">
            <strong>4 组 SIMD 执行单元 + 寄存器池</strong>
            <div class="cu-simd-grid">
              <span>SIMD 0<small>192 KiB VGPR</small></span>
              <span>SIMD 1<small>192 KiB VGPR</small></span>
              <span>SIMD 2<small>192 KiB VGPR</small></span>
              <span>SIMD 3<small>192 KiB VGPR</small></span>
            </div>
            <p class="cu-sub">每个 wave 绑定 1 组 SIMD；另有 SGPR（全波共用，≤100/wave）</p>
          </div>
          <div class="cu-mem-split">
            <div class="cu-lds-box">
              <div class="box-title"><strong>LDS · 64 KiB</strong><span class="tag-lds">按 Block 切隔间</span></div>
              <div class="lds-rooms">
                <div class="lds-room">
                  <strong>Block A 隔间</strong>
                  <span>例如 32 KiB · 块内可读可写</span>
                </div>
                <div class="lds-wall" aria-hidden="true">隔离</div>
                <div class="lds-room">
                  <strong>Block B 隔间</strong>
                  <span>例如 32 KiB · 彼此不可见</span>
                </div>
              </div>
              <p class="cu-sub">同 CU 驻留的所有 Block 申请总和 ≤ 64 KiB</p>
            </div>
            <div class="cu-l1-box">
              <div class="box-title"><strong>L1 缓存</strong><span class="tag-l1">全 CU 共用池</span></div>
              <ul class="l1-list">
                <li><strong>向量 L1 数据 · 32 KiB</strong><span>服务 global_load</span></li>
                <li><strong>标量 L1 数据 · 16 KiB</strong><span>服务 s_load</span></li>
                <li><strong>L1 指令缓存 · 32 KiB</strong><span>存放机器指令</span></li>
              </ul>
              <p class="cu-sub">同 CU 内 Block A / B 共用，无隔间（硬件自动管理）</p>
            </div>
          </div>
        </div>
        <div class="cu-siblings">
          <strong>CU 1 ~ CU 63</strong>
          <p>其余 63 个 CU 结构相同</p>
          <p class="cu-sub">每个 CU 各自独享一套 64 KiB LDS 与 L1 缓存（因此驱动共报 64 条 L1）</p>
        </div>
      </div>
      <div class="chip-bus">▼ 片上互连网络（Crossbar · 64 个 CU 统一汇聚） ▼</div>
      <div class="chip-l2">
        <strong>L2 共享缓存 · 8 MiB（全卡仅 1 块）</strong>
        <span>64 个 CU 共同读写；L1 未命中或不同 CU 间交换数据均经此中转</span>
      </div>
    </div>
    <div class="chip-bus">▼ 显存控制器（离开芯片核心） ▼</div>
    <div class="chip-hbm">
      <strong>HBM 高带宽显存 · 64 GiB（片外 Off-Chip）</strong>
      <span>存放全部模型权重、激活与全局数组；距离最远、容量最大</span>
    </div>
    <figcaption>BW100（gfx936）片上与片外存储物理位置示意：LDS 与 L1 位于每个 CU 内部，L2 位于所有 CU 外侧共享，HBM 位于芯片外围。</figcaption>
  </figure>

  <figure v-else-if="kind === 'pyramid'" class="microarch-figure">
    <div class="panel">
      <strong>BW100（gfx936）· 从指令操作数到显存</strong>
      <div class="pyramid">
        <div class="pyr-tier t1">
          <strong>寄存器（VGPR / SGPR）</strong>
          <span>VGPR 按 lane 保存操作数，SGPR 保存 wave 共用的值</span>
        </div>
        <div class="pyr-tier t2">
          <strong>L1 数据缓存 · 每条记录 16 或 32 KiB</strong>
          <span>同在片上的 LDS 供 Block 共享，单 Block 最多申请 64 KiB</span>
        </div>
        <div class="pyr-tier t3">
          <strong>共享缓存 L2 · 8 MiB</strong>
          <span>全局加载可能在缓存中命中</span>
        </div>
        <div class="pyr-tier t4">
          <strong>显存 HBM · 64 GiB</strong>
          <span>本例设备端 A、B、C 数组的存储空间</span>
        </div>
      </div>
    </div>
    <figcaption>图中列出设备和驱动报告的容量。一次加载可以跳过某些层级，使用 LDS 需要程序显式安排。</figcaption>
  </figure>

  <figure v-else-if="kind === 'swizzle'" class="microarch-figure">
    <div class="swizzle-wrap">
      <section class="panel">
        <strong>普通布局：按列读 <code>tile[r][0]</code>（4 路冲突）</strong>
        <p>4×4 简化模型（4 个 Bank），列 0 全部落在 <strong>Bank 0</strong>。</p>
        <div class="bank-grid">
          <div v-for="r in 4" :key="'n'+r" class="bank-row">
            <span v-for="c in 4" :key="'nc'+c" :class="['bcell', 'g' + ((c - 1) % 4), { hit: c === 1 }]">
              <small>[{{ r - 1 }},{{ c - 1 }}]</small><b>B{{ (c - 1) % 4 }}</b>
            </span>
          </div>
        </div>
        <p class="sw-note bad">红框中的 4 个地址争用 Bank 0</p>
      </section>
      <section class="panel">
        <strong>XOR Swizzle：按 <code>tile[r][c ^ r]</code> 存入（0 冲突）</strong>
        <p>原逻辑第 0 列存入物理位置 <code>[r][0 ^ r]</code>，分散到 4 个 Bank。</p>
        <div class="bank-grid">
          <div v-for="r in 4" :key="'s'+r" class="bank-row">
            <span v-for="c in 4" :key="'sc'+c" :class="['bcell', 'g' + ((c - 1) % 4), { ok: (c - 1) === (r - 1) }]">
              <small>[{{ r - 1 }},{{ (c - 1) ^ (r - 1) }}]</small><b>B{{ (c - 1) % 4 }}</b>
            </span>
          </div>
        </div>
        <p class="sw-note good">绿框中的 4 个地址分属 4 个 Bank，无需额外空间</p>
      </section>
    </div>
    <figcaption>以 4 个 Bank 演示原理。E02 按 32 个 Bank 建模，同理用 <code>col ^ row</code> 打散 32 路列冲突。</figcaption>
  </figure>

  <figure v-else-if="kind === 'pipeline'" class="microarch-figure">
    <div class="panel">
      <strong>两块数据，怎样少等一段时间？</strong>
      <div v-for="overlap in [false, true]" :key="String(overlap)" class="pipe-section">
        <div class="pipe-heading">{{ overlap ? '双缓冲 · 算第一块时预取第二块' : '串行 · 算完第一块再加载第二块' }}</div>
        <div class="pipe-track">
          <span class="p-lane">加载</span>
          <div class="p-bar">
            <span class="pb load" style="grid-column: 1 / 4">取 1</span>
            <span class="pb load" :style="{ gridColumn: overlap ? '4 / 7' : '6 / 9' }">取 2</span>
          </div>
        </div>
        <div class="pipe-track">
          <span class="p-lane">计算</span>
          <div class="p-bar">
            <span class="pb wait" style="grid-column: 1 / 4">等待</span>
            <span class="pb calc" style="grid-column: 4 / 6">算 1</span>
            <span class="pb wait" :style="{ gridColumn: overlap ? '6 / 7' : '6 / 9' }">等</span>
            <span class="pb calc" :style="{ gridColumn: overlap ? '7 / 9' : '9 / 11' }">算 2</span>
          </div>
        </div>
      </div>
    </div>
    <figcaption>假设加载用 3 格，计算用 2 格。双缓冲把总时间从 10 格缩到 8 格，仍要等 1 格才能算第二块。真实耗时与额外暂存空间都要实测。</figcaption>
  </figure>

  <figure v-else-if="kind === 'mmac'" class="microarch-figure">
    <div class="panel">
      <strong>v_mmac_f32_16x16x16_f16：64 个 Lane 如何切分 16×16 矩阵（以第 2 行 axis=2 为例）</strong>
      <p>把 64 个 lane 拆成 <strong>4 组 × 16 lane</strong>：<code>axis = lane % 16</code> 选行/列，<code>group = lane / 16</code>（0..3）决定分担哪 4 个元素。</p>
      <div class="mmac-grid-wrap">
        <div class="mmac-block">
          <div class="mmac-title">输入 A[2, 0..15]：每组连续拿 4 个 K 元素</div>
          <div class="mmac-row">
            <span v-for="k in 16" :key="'a'+k" :class="'g' + Math.floor((k - 1) / 4)">
              <small>k={{ k - 1 }}</small><b>L{{ 2 + 16 * Math.floor((k - 1) / 4) }}</b>
            </span>
          </div>
        </div>
        <div class="mmac-block">
          <div class="mmac-title">输出 D[2, 0..15]：4 组按步长 4 交错写回（col = group + 4·j）</div>
          <div class="mmac-row">
            <span v-for="c in 16" :key="'d'+c" :class="'g' + ((c - 1) % 4)">
              <small>c={{ c - 1 }}</small><b>L{{ 2 + 16 * ((c - 1) % 4) }}</b>
            </span>
          </div>
        </div>
      </div>
      <p class="mmac-legend">
        <span class="leg g0">组 0 (L2)</span>
        <span class="leg g1">组 1 (L18)</span>
        <span class="leg g2">组 2 (L34)</span>
        <span class="leg g3">组 3 (L50)</span>
        其余 15 行（axis = 0, 1, 3..15）按完全相同的规律映射到其余 60 个 lane。
      </p>
    </div>
    <figcaption>对应 experiments/tutorial_mmac_tile.hip 在 BW100 上逐项通过 256 元素校验的精确映射。</figcaption>
  </figure>

  <figure v-else-if="kind === 'funnel'" class="microarch-figure">
    <div class="funnel-wrap" role="list" aria-label="L0 至 L3 四层流水线气泡消除漏斗">
      <div class="funnel-tier f0" role="listitem">
        <div class="funnel-head">
          <span class="funnel-badge b0">L0 · 服务调度层</span>
          <span class="funnel-scale">ms ~ s 级时间片</span>
        </div>
        <p class="funnel-desc">排队延迟 / Prefill 阻塞 Decode / Prefix Cache 未命中</p>
      </div>
      <div class="funnel-gate">↓ 确认服务层无严重排队与长尾阻塞后</div>

      <div class="funnel-tier f1" role="listitem">
        <div class="funnel-head">
          <span class="funnel-badge b1">L1 · 系统派发层</span>
          <span class="funnel-scale">10 ~ 100 µs 级</span>
        </div>
        <p class="funnel-desc">Host 派发气泡（GPU Busy &lt; 80%）/ 碎 Kernel 启动 / 多卡通信气泡</p>
      </div>
      <div class="funnel-gate">↓ 确认 GPU 忙碌率拉满（开启 HIP Graph、算子融合与通信重叠）后</div>

      <div class="funnel-tier f2" role="listitem">
        <div class="funnel-head">
          <span class="funnel-badge b2">L2 · 算子数据层</span>
          <span class="funnel-scale">数百 cycle 级</span>
        </div>
        <p class="funnel-desc">Roofline 判左右 → 左侧降搬运量与补并行度，右侧做 LDS 复用与双缓冲</p>
      </div>
      <div class="funnel-gate">↓ 确认数据供给路径合理后</div>

      <div class="funnel-tier f3" role="listitem">
        <div class="funnel-head">
          <span class="funnel-badge b3">L3 · 微架构指令层</span>
          <span class="funnel-scale">单 cycle 级</span>
        </div>
        <p class="funnel-desc">守住 scr=0 / 32 KiB 悬崖 / 64 CU 波量化 / 平衡 TLP 与 ILP / 核对 v_mmac</p>
      </div>
    </div>
    <figcaption>四层流水线气泡消除漏斗（L0 → L3）：按时间尺度从宏观到微观逐层下钻，严禁跳过上层大气泡直奔底层调汇编。</figcaption>
  </figure>

  <figure v-else-if="kind === 'stack'" class="microarch-figure">
    <div class="stack-flow" role="list" aria-label="从模型代码到 DCU 硬件的执行链路">
      <div class="stack-layer s-app" role="listitem">
        <div class="stack-tag">软件框架层</div>
        <div class="stack-body">
          <strong>PyTorch / vLLM / SGLang</strong>
          <span>模型前向调用：<code>out = x + y</code>、<code>RMSNorm</code>、<code>torch.matmul</code></span>
        </div>
      </div>
      <div class="stack-arrow">↓ 分派至算子库（rocBLAS / lightop）或编译器（Triton：TTIR → TTGIR → LLVM IR）</div>

      <div class="stack-layer s-isa" role="listitem">
        <div class="stack-tag">设备端指令</div>
        <div class="stack-body">
          <strong>AMDGCN ISA 机器指令</strong>
          <span>可通过 <code>hipcc -save-temps</code> 或 Triton <code>compiled.asm</code> 导出可读 <code>.s</code> 汇编</span>
        </div>
      </div>
      <div class="stack-arrow">↓ HIP / DTK / HSA 运行时打包启动参数为 AQL 包，写入硬件队列并触发 Doorbell</div>

      <div class="stack-layer s-cp" role="listitem">
        <div class="stack-tag">硬件派发层</div>
        <div class="stack-body">
          <strong>命令处理器（Command Processor, CP）与派发器</strong>
          <span>解析 AQL 启动包，将 Grid 切分为 Block 分派至各计算单元</span>
        </div>
      </div>
      <div class="stack-arrow">↓ 片上执行与分级存储协同</div>

      <div class="stack-hw-grid" role="listitem">
        <div class="stack-hw-card hw-cu">
          <strong>64 个 CU 计算单元</strong>
          <p>Wave64 调度 · SALU / VALU / SFU / MMAC · SGPR / VGPR · 64 KiB LDS · L1 缓存</p>
        </div>
        <div class="stack-hw-card hw-l2">
          <strong>片上互联与共享 L2</strong>
          <p>全卡 64 CU 共享 <code>8 MiB</code> 二级缓存，衔接各 CU 与片外显存</p>
        </div>
        <div class="stack-hw-card hw-hbm">
          <strong>显存控制器与 HBM</strong>
          <p>片外高带宽显存（BW100 <code>64 GiB</code> / BW1101 <code>96 GiB</code>）</p>
        </div>
      </div>
    </div>
    <figcaption>一行高层模型代码穿过软件栈、运行时队列与片上硬件执行单元的完整链路。</figcaption>
  </figure>

  <figure v-else class="microarch-figure">
    <div class="panel">
      <strong>TLP · 调度其他就绪 wave</strong>
      <ol class="steps">
        <li>Wave A 发出加载</li>
        <li>Wave A 等待，Wave B 发射指令</li>
        <li>数据就绪，Wave A 可继续</li>
      </ol>
    </div>
    <div class="panel">
      <strong>ILP · 同一 wave 有独立工作</strong>
      <ol class="steps">
        <li>Wave A 发出加载</li>
        <li>Wave A 发射不依赖结果的指令</li>
        <li>确认依赖满足后使用加载结果</li>
      </ol>
    </div>
    <figcaption>发射顺序示意，不使用硬件时钟刻度。是否能继续发射还取决于资源和指令依赖。</figcaption>
  </figure>
</template>

<style scoped>
.microarch-figure {
  grid-template-columns: minmax(0, 1fr);
  overflow-wrap: anywhere;
  margin: 1.25rem 0;
  display: grid;
  gap: .55rem;
}

.mapping {
  display: grid;
  grid-template-columns: minmax(0, 1.3fr) auto minmax(0, 1fr);
  align-items: stretch;
  gap: .5rem;
}

.panel {
  padding: .8rem;
  border: 1px solid var(--vp-c-divider);
  border-radius: .7rem;
  background: var(--vp-c-bg-soft);
  font-size: .875rem;
  line-height: 1.55;
}

.panel p {
  margin: .45rem 0;
}

.panel strong, .handoff {
  color: var(--vp-c-brand-1);
}

.panel .residency-emphasis {
  color: var(--vp-c-danger-1);
}

.handoff {
  align-self: center;
  text-align: center;
  font-size: .78rem;
}

.blocks, .steps {
  display: grid;
  gap: .35rem;
  padding: 0;
  margin: .45rem 0 0;
  list-style: none;
}

.blocks {
  grid-template-columns: repeat(2, minmax(0, 1fr));
}

.blocks li, .steps li, .boxed {
  margin: 0;
  padding: .45rem .55rem;
  border: 1px solid var(--vp-c-divider);
  border-radius: .4rem;
  background: var(--vp-c-bg);
}

.steps {
  grid-auto-flow: column;
  grid-auto-columns: minmax(0, 1fr);
  counter-reset: phase;
}

.steps li::before {
  counter-increment: phase;
  content: counter(phase) ". ";
  color: var(--vp-c-brand-1);
  font-weight: 700;
}

figcaption {
  font-size: .8rem;
  color: var(--vp-c-text-2);
}

/* Divergence timeline */
.div-timeline {
  display: grid;
  gap: .5rem;
  margin-top: .55rem;
}
.div-row {
  display: grid;
  grid-template-columns: minmax(0, 1fr);
  align-items: center;
  gap: .55rem;
}
.div-label {
  font-size: .78rem;
  font-weight: 600;
  line-height: 1.3;
}
.div-label small {
  font-weight: 400;
  color: var(--vp-c-text-2);
}
.div-cells {
  display: grid;
  grid-template-columns: repeat(16, minmax(0, 1fr));
  gap: 2px;
}
.div-cells span {
  font-size: .68rem;
  text-align: center;
  padding: .2rem 0;
  border-radius: 3px;
  font-variant-numeric: tabular-nums;
}
.cell-if {
  background: var(--vp-c-brand-soft);
  border: 1px solid var(--vp-c-brand-1);
  color: var(--vp-c-brand-1);
  font-weight: 600;
}
.cell-else {
  background: rgba(15, 118, 110, 0.14);
  border: 1px solid #0f766e;
  color: #0f766e;
  font-weight: 600;
}
.cell-off {
  background: var(--vp-c-bg);
  border: 1px dashed var(--vp-c-divider);
  color: var(--vp-c-text-3);
  opacity: .55;
}
.div-note {
  font-size: .75rem;
  color: var(--vp-c-text-2);
}

/* Memory pyramid */
.pyramid {
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: .4rem;
  margin-top: .6rem;
}
.pyr-tier {
  display: flex;
  flex-direction: column;
  align-items: center;
  text-align: center;
  padding: .48rem .75rem;
  border-radius: .45rem;
  border: 1px solid var(--vp-c-divider);
  background: var(--vp-c-bg);
  font-size: .8rem;
}
.pyr-tier span {
  font-size: .75rem;
  color: var(--vp-c-text-2);
}
.pyr-tier.t1 { width: 52%; border-color: var(--vp-c-brand-1); background: var(--vp-c-brand-soft); }
.pyr-tier.t2 { width: 70%; border-color: #0f766e; }
.pyr-tier.t3 { width: 85%; border-color: #d97706; }
.pyr-tier.t4 { width: 100%; border-color: var(--vp-c-divider); }

/* MMAC 64-lane layout */
.mmac-grid-wrap {
  display: grid;
  gap: .65rem;
  margin: .6rem 0;
}
.mmac-title {
  font-size: .78rem;
  font-weight: 600;
  margin-bottom: .3rem;
}
.mmac-row {
  display: grid;
  grid-template-columns: repeat(16, minmax(0, 1fr));
  gap: 3px;
}
.mmac-row span {
  display: flex;
  flex-direction: column;
  align-items: center;
  padding: .22rem .1rem;
  border-radius: 4px;
  font-size: .68rem;
  line-height: 1.2;
  border: 1px solid transparent;
}
.mmac-row small {
  font-size: .6rem;
  opacity: .8;
}
.g0 { background: rgba(37, 99, 235, 0.13); border-color: #2563eb !important; color: #1d4ed8; }
.g1 { background: rgba(15, 118, 110, 0.13); border-color: #0f766e !important; color: #0f766e; }
.g2 { background: rgba(217, 119, 6, 0.14); border-color: #d97706 !important; color: #b45309; }
.g3 { background: rgba(147, 51, 234, 0.13); border-color: #9333ea !important; color: #7e22ce; }

/* Dark mode high-contrast adaptation */
.dark .cell-else { background: rgba(20, 184, 166, 0.18); border-color: #2dd4bf; color: #5eead4; }
.dark .g0 { background: rgba(59, 130, 246, 0.22); border-color: #60a5fa !important; color: #93c5fd; }
.dark .g1 { background: rgba(20, 184, 166, 0.2); border-color: #2dd4bf !important; color: #5eead4; }
.dark .g2 { background: rgba(245, 158, 11, 0.22); border-color: #fbbf24 !important; color: #fcd34d; }
.dark .g3 { background: rgba(168, 85, 247, 0.22); border-color: #c084fc !important; color: #d8b4fe; }

/* Swizzle 4x4 bank grid */
.swizzle-wrap {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: .6rem;
}
.bank-grid {
  display: grid;
  gap: 4px;
  margin: .5rem 0;
}
.bank-row {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 4px;
}
.bcell {
  display: flex;
  flex-direction: column;
  align-items: center;
  padding: .25rem .15rem;
  border-radius: 5px;
  border: 1px solid transparent;
  font-size: .72rem;
  line-height: 1.25;
}
.bcell small { font-size: .62rem; opacity: .82; }
.bcell.hit { box-shadow: 0 0 0 2px #ef4444 inset; }
.bcell.ok { box-shadow: 0 0 0 2px #10b981 inset; }
.sw-note { font-size: .78rem; font-weight: 600; margin: .35rem 0 0 !important; }
.sw-note.bad { color: #dc2626; }
.sw-note.good { color: #059669; }
.dark .sw-note.bad { color: #f87171; }
.dark .sw-note.good { color: #34d399; }

/* Software pipelining swimlanes */
.pipe-section { margin-top: .65rem; }
.pipe-heading { font-size: .78rem; font-weight: 600; margin-bottom: .35rem; color: var(--vp-c-text-1); }
.pipe-track {
  display: grid;
  grid-template-columns: 3rem minmax(0, 1fr);
  align-items: center;
  gap: .45rem;
  margin-bottom: 4px;
}
.p-lane { font-size: .74rem; color: var(--vp-c-text-2); font-weight: 600; }
.p-bar {
  display: grid;
  grid-template-columns: repeat(10, minmax(0, 1fr));
  gap: 3px;
}
.pb {
  font-size: .7rem;
  text-align: center;
  padding: .28rem .2rem;
  border-radius: 4px;
  font-weight: 600;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}
.pb.load { background: rgba(37, 99, 235, 0.16); border: 1px solid #3b82f6; color: #1d4ed8; }
.pb.calc { background: rgba(15, 118, 110, 0.18); border: 1px solid #0f766e; color: #0f766e; }
.pb.wait { background: rgba(245, 158, 11, 0.16); border: 1px dashed #d97706; color: #b45309; }

.dark .pb.load { background: rgba(59, 130, 246, 0.24); color: #93c5fd; }
.dark .pb.calc { background: rgba(20, 184, 166, 0.24); border-color: #2dd4bf; color: #5eead4; }
.dark .pb.wait { background: rgba(245, 158, 11, 0.22); border-color: #fbbf24; color: #fcd34d; }

.mmac-legend {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: .4rem;
  font-size: .76rem;
  color: var(--vp-c-text-2);
}
.leg {
  padding: .1rem .4rem;
  border-radius: 4px;
  border: 1px solid transparent;
  font-weight: 600;
}

/* Detailed chip memory floorplan */
.chip-onchip {
  padding: .85rem;
  border: 1.5px solid var(--vp-c-brand-1);
  border-radius: .65rem;
  background: var(--vp-c-bg-soft);
  display: grid;
  gap: .6rem;
}
.chip-badge {
  font-size: .78rem;
  font-weight: 700;
  color: var(--vp-c-brand-1);
  letter-spacing: .02em;
}
.chip-cu-row {
  display: grid;
  grid-template-columns: minmax(0, 3.2fr) minmax(0, 1fr);
  gap: .6rem;
  align-items: stretch;
}
.cu-detail {
  padding: .7rem;
  border: 1px solid var(--vp-c-divider);
  border-radius: .5rem;
  background: var(--vp-c-bg);
  display: grid;
  gap: .55rem;
}
.cu-header {
  display: flex;
  align-items: baseline;
  gap: .5rem;
  font-size: .85rem;
}
.cu-header span {
  font-size: .74rem;
  color: var(--vp-c-text-2);
}
.cu-simd-box {
  padding: .5rem .6rem;
  border: 1px solid var(--vp-c-divider);
  border-radius: .45rem;
  background: var(--vp-c-bg-soft);
  font-size: .78rem;
}
.cu-simd-grid {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: .35rem;
  margin: .35rem 0 .25rem;
}
.cu-simd-grid span {
  display: flex;
  flex-direction: column;
  align-items: center;
  padding: .3rem .25rem;
  border-radius: .35rem;
  background: var(--vp-c-brand-soft);
  border: 1px solid var(--vp-c-brand-1);
  color: var(--vp-c-brand-1);
  font-weight: 600;
  font-size: .73rem;
}
.cu-simd-grid small {
  font-weight: 400;
  font-size: .66rem;
  opacity: .9;
}
.cu-mem-split {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: .5rem;
}
.cu-lds-box, .cu-l1-box {
  padding: .55rem .6rem;
  border-radius: .45rem;
  background: var(--vp-c-bg-soft);
  display: grid;
  gap: .35rem;
  align-content: start;
}
.cu-lds-box { border: 1.5px solid #0f766e; }
.cu-l1-box { border: 1.5px solid #2563eb; }
.box-title {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: .35rem;
  flex-wrap: wrap;
  font-size: .8rem;
}
.tag-lds, .tag-l1 {
  font-size: .68rem;
  font-weight: 600;
  padding: .08rem .4rem;
  border-radius: 999px;
}
.tag-lds { background: rgba(15, 118, 110, 0.14); color: #0f766e; }
.tag-l1 { background: rgba(37, 99, 235, 0.14); color: #1d4ed8; }
.lds-rooms {
  display: grid;
  grid-template-columns: minmax(0, 1fr) auto minmax(0, 1fr);
  gap: .3rem;
  align-items: stretch;
}
.lds-room {
  padding: .38rem .4rem;
  border-radius: .35rem;
  background: var(--vp-c-bg);
  border: 1px solid rgba(15, 118, 110, 0.45);
  display: flex;
  flex-direction: column;
  gap: .1rem;
  font-size: .73rem;
}
.lds-room span {
  font-size: .68rem;
  color: var(--vp-c-text-2);
}
.lds-wall {
  display: flex;
  align-items: center;
  justify-content: center;
  padding: 0 .2rem;
  font-size: .66rem;
  font-weight: 600;
  color: #b45309;
  border-left: 1.5px dashed #d97706;
  border-right: 1.5px dashed #d97706;
}
.l1-list {
  list-style: none;
  margin: 0;
  padding: 0;
  display: grid;
  gap: .28rem;
}
.l1-list li {
  display: flex;
  justify-content: space-between;
  align-items: baseline;
  gap: .4rem;
  padding: .28rem .45rem;
  border-radius: .35rem;
  background: var(--vp-c-bg);
  border: 1px solid var(--vp-c-divider);
  font-size: .73rem;
}
.l1-list li span {
  font-size: .68rem;
  color: var(--vp-c-text-2);
}
.cu-siblings {
  padding: .7rem .65rem;
  border: 1.5px dashed var(--vp-c-divider);
  border-radius: .5rem;
  background: var(--vp-c-bg);
  display: flex;
  flex-direction: column;
  justify-content: center;
  text-align: center;
  gap: .35rem;
  font-size: .82rem;
}
.cu-siblings p { margin: 0; }
.cu-sub {
  margin: 0;
  font-size: .71rem;
  color: var(--vp-c-text-2);
  line-height: 1.45;
}
.chip-bus {
  text-align: center;
  font-size: .74rem;
  font-weight: 600;
  color: var(--vp-c-text-2);
}
.chip-l2, .chip-hbm {
  display: flex;
  flex-direction: column;
  align-items: center;
  text-align: center;
  gap: .15rem;
  padding: .6rem .8rem;
  border-radius: .5rem;
  font-size: .82rem;
}
.chip-l2 {
  background: rgba(245, 158, 11, 0.12);
  border: 1.5px solid #d97706;
}
.chip-hbm {
  background: var(--vp-c-bg-soft);
  border: 1.5px solid var(--vp-c-divider);
}
.chip-l2 span, .chip-hbm span {
  font-size: .74rem;
  color: var(--vp-c-text-2);
}

:global(.dark) .cu-lds-box { border-color: #2dd4bf; }
:global(.dark) .cu-l1-box { border-color: #60a5fa; }
:global(.dark) .tag-lds { background: rgba(20, 184, 166, 0.22); color: #5eead4; }
:global(.dark) .tag-l1 { background: rgba(59, 130, 246, 0.22); color: #93c5fd; }
:global(.dark) .lds-wall { color: #fcd34d; border-color: #fbbf24; }
:global(.dark) .chip-l2 { background: rgba(245, 158, 11, 0.16); border-color: #fbbf24; }

/* L0 -> L3 Optimization Funnel */
.funnel-wrap {
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: .32rem;
  padding: .85rem .75rem;
  border: 1px solid var(--vp-c-divider);
  border-radius: .75rem;
  background: var(--vp-c-bg-soft);
}
.funnel-tier {
  box-sizing: border-box;
  padding: .62rem .88rem;
  border-radius: .55rem;
  border: 1px solid var(--vp-c-divider);
  border-left-width: 4px;
  background: var(--vp-c-bg);
  transition: transform .15s ease;
}
.funnel-tier.f0 { width: 100%; border-left-color: #6366f1; }
.funnel-tier.f1 { width: 93%;  border-left-color: #0ea5e9; }
.funnel-tier.f2 { width: 86%;  border-left-color: #f59e0b; }
.funnel-tier.f3 { width: 79%;  border-left-color: #10b981; }
.funnel-head {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: .4rem;
  margin-bottom: .28rem;
}
.funnel-badge {
  font-size: .86rem;
  font-weight: 700;
}
.funnel-badge.b0 { color: #4f46e5; }
.funnel-badge.b1 { color: #0284c7; }
.funnel-badge.b2 { color: #d97706; }
.funnel-badge.b3 { color: #059669; }
:global(.dark) .funnel-badge.b0 { color: #a5b4fc; }
:global(.dark) .funnel-badge.b1 { color: #7dd3fc; }
:global(.dark) .funnel-badge.b2 { color: #fcd34d; }
:global(.dark) .funnel-badge.b3 { color: #6ee7b7; }
.funnel-scale {
  font-size: .74rem;
  font-weight: 600;
  padding: .12rem .5rem;
  border-radius: 999px;
  background: var(--vp-c-default-soft);
  color: var(--vp-c-text-2);
}
.funnel-desc {
  margin: 0;
  font-size: .82rem;
  line-height: 1.5;
  color: var(--vp-c-text-1);
}
.funnel-gate {
  font-size: .76rem;
  font-weight: 600;
  color: var(--vp-c-text-2);
  text-align: center;
  padding: .08rem .5rem;
}

/* Software-to-Hardware Stack Flow (1.1) */
.stack-flow {
  display: flex;
  flex-direction: column;
  gap: .32rem;
  padding: .9rem .85rem;
  border: 1px solid var(--vp-c-divider);
  border-radius: .75rem;
  background: var(--vp-c-bg-soft);
}
.stack-layer {
  display: grid;
  grid-template-columns: 96px minmax(0, 1fr);
  align-items: center;
  gap: .75rem;
  padding: .62rem .85rem;
  border-radius: .55rem;
  border: 1px solid var(--vp-c-divider);
  border-left-width: 4px;
  background: var(--vp-c-bg);
}
.stack-layer.s-app { border-left-color: #6366f1; }
.stack-layer.s-isa { border-left-color: #0ea5e9; }
.stack-layer.s-cp  { border-left-color: #0d9488; }
.stack-tag {
  font-size: .73rem;
  font-weight: 700;
  text-align: center;
  padding: .22rem .45rem;
  border-radius: 6px;
  background: var(--vp-c-default-soft);
  color: var(--vp-c-text-2);
}
.s-app .stack-tag { background: rgba(99, 102, 241, 0.12); color: #4f46e5; }
.s-isa .stack-tag { background: rgba(14, 165, 233, 0.12); color: #0284c7; }
.s-cp  .stack-tag { background: rgba(13, 148, 136, 0.12); color: #0f766e; }
:global(.dark) .s-app .stack-tag { color: #a5b4fc; }
:global(.dark) .s-isa .stack-tag { color: #7dd3fc; }
:global(.dark) .s-cp  .stack-tag { color: #5eead4; }
.stack-body {
  display: flex;
  flex-direction: column;
  gap: .18rem;
  font-size: .82rem;
  line-height: 1.45;
}
.stack-body strong {
  font-size: .88rem;
  color: var(--vp-c-text-1);
}
.stack-body span {
  color: var(--vp-c-text-2);
}
.stack-arrow {
  font-size: .75rem;
  font-weight: 600;
  color: var(--vp-c-text-2);
  text-align: center;
  padding: .1rem .4rem;
}
.stack-hw-grid {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: .55rem;
}
.stack-hw-card {
  padding: .62rem .75rem;
  border-radius: .55rem;
  border: 1px solid var(--vp-c-divider);
  border-top-width: 3px;
  background: var(--vp-c-bg);
  font-size: .78rem;
  line-height: 1.48;
}
.stack-hw-card strong {
  display: block;
  font-size: .84rem;
  margin-bottom: .25rem;
  color: var(--vp-c-text-1);
}
.stack-hw-card p {
  margin: 0;
  color: var(--vp-c-text-2);
}
.stack-hw-card.hw-cu  { border-top-color: #2563eb; }
.stack-hw-card.hw-l2  { border-top-color: #d97706; }
.stack-hw-card.hw-hbm { border-top-color: #0d9488; }

@media (max-width: 767px) {
  .chip-cu-row, .cu-mem-split, .stack-hw-grid, .stack-layer {
    grid-template-columns: minmax(0, 1fr);
  }
  .cu-simd-grid {
    grid-template-columns: repeat(2, minmax(0, 1fr));
  }
}

@media (max-width: 639px) {
  .mapping, .div-row, .swizzle-wrap, .pipe-track {
    grid-template-columns: minmax(0, 1fr);
  }
  .pyr-tier.t1, .pyr-tier.t2, .pyr-tier.t3, .pyr-tier.t4,
  .funnel-tier.f0, .funnel-tier.f1, .funnel-tier.f2, .funnel-tier.f3 {
    width: 100%;
  }
  .mmac-row {
    grid-template-columns: repeat(8, minmax(0, 1fr));
  }
  .div-cells {
    grid-template-columns: repeat(8, minmax(0, 1fr));
  }
  .steps {
    grid-auto-flow: row;
  }
}
</style>
