<script setup lang="ts">
defineProps<{
  kind:
    | 'mapping'
    | 'lanes'
    | 'divergence'
    | 'compute'
    | 'memory'
    | 'pyramid'
    | 'swizzle'
    | 'pipeline'
    | 'latency'
    | 'mmac'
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

  <figure v-else-if="kind === 'lanes'" class="microarch-figure">
    <div class="panel">
      <strong>Block 3 · Wave 3</strong>
      <p>全局索引 960–1023，合法索引截至 999。</p>
      <div class="lanes" aria-hidden="true">
        <span v-for="lane in 64" :key="lane" :class="{ active: lane <= 40 }">{{ lane - 1 }}</span>
      </div>
      <p><strong>Lane 0–39</strong> 处理有效元素 · <strong>Lane 40–63</strong> 不读写数组</p>
    </div>
    <figcaption>边界检查示意。只描述哪些 lane 有有效工作，实际掩码指令以编译输出为准。</figcaption>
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
          <span class="div-note">总耗时 ≈ if 路径 + else 路径</span>
        </div>
      </div>
    </div>
    <figcaption>Lane-divergent 分支串行化示意（实机如分支体极短，编译器可能用 v_cndmask 谓词化替代跳转）。</figcaption>
  </figure>

  <figure v-else-if="kind === 'pyramid'" class="microarch-figure">
    <div class="panel">
      <strong>BW100（gfx936）存储层级金字塔：越往上越快、容量越小</strong>
      <div class="pyramid">
        <div class="pyr-tier t1">
          <strong>寄存器（VGPR / SGPR）</strong>
          <span>每线程 / 每 wave 私有 · 单周期级访问</span>
        </div>
        <div class="pyr-tier t2">
          <strong>片上近端：标量 L1 (16 KiB) · 向量 L1 (32 KiB) · LDS (64 KiB/Block)</strong>
          <span>实测依赖延迟：标量 L1 ~58 tick · LDS ~64 tick · 向量 L1 ~153 tick</span>
        </div>
        <div class="pyr-tier t3">
          <strong>共享二级缓存：L2 Cache（8 MiB，全卡 64 CU 共享）</strong>
          <span>实测依赖延迟：~212–285 tick · 跨 Block 通信与原子操作汇聚点</span>
        </div>
        <div class="pyr-tier t4">
          <strong>全局显存：HBM（64 GiB，4096-bit）</strong>
          <span>实测依赖延迟：~411–484 tick · 实测 float4 逻辑拷贝带宽 1367 GB/s</span>
        </div>
      </div>
    </div>
    <figcaption>数据来自 BW100（gfx936）KFD 拓扑与 E01 / E06 实测基线，tick 含依赖链循环开销。</figcaption>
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
        <p class="sw-note bad">红框 4 个线程全撞 Bank 0 → 串行 4 拍</p>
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
        <p class="sw-note good">绿框 4 个线程分落 B0/B1/B2/B3 → 1 拍并行，0 额外空间</p>
      </section>
    </div>
    <figcaption>以 4 Bank 演示原理；BW100 实际为 32 个 4 字节 Bank，同理用 <code>col ^ row</code> 打散 32 路列冲突。</figcaption>
  </figure>

  <figure v-else-if="kind === 'pipeline'" class="microarch-figure">
    <div class="panel">
      <strong>单缓冲串行 vs 双缓冲软件流水线（推迟 <code>s_waitcnt</code> 隐藏访存延迟）</strong>
      <div class="pipe-section">
        <div class="pipe-heading">无流水（单缓冲）：每次必须 <code>vmcnt(0)</code> 等数据回来才能算</div>
        <div class="pipe-track">
          <span class="p-lane">VMEM 通道</span>
          <div class="p-bar">
            <span class="pb load" style="grid-column: 1 / 4">Load T0</span>
            <span class="pb idle" style="grid-column: 4 / 6">空闲</span>
            <span class="pb load" style="grid-column: 6 / 9">Load T1</span>
            <span class="pb idle" style="grid-column: 9 / 11">空闲</span>
          </div>
        </div>
        <div class="pipe-track">
          <span class="p-lane">MMAC 通道</span>
          <div class="p-bar">
            <span class="pb wait" style="grid-column: 1 / 4">wait vmcnt(0)</span>
            <span class="pb calc" style="grid-column: 4 / 6">算 T0</span>
            <span class="pb wait" style="grid-column: 6 / 9">wait vmcnt(0)</span>
            <span class="pb calc" style="grid-column: 9 / 11">算 T1</span>
          </div>
        </div>
      </div>
      <div class="pipe-section">
        <div class="pipe-heading">双缓冲流水：算 T0 时提前预取 T1，用 <code>vmcnt(1)</code> 允许 1 笔访存在途飞行</div>
        <div class="pipe-track">
          <span class="p-lane">VMEM 通道</span>
          <div class="p-bar">
            <span class="pb load" style="grid-column: 1 / 4">预取 T0</span>
            <span class="pb load" style="grid-column: 4 / 7">预取 T1</span>
            <span class="pb load" style="grid-column: 7 / 10">预取 T2</span>
          </div>
        </div>
        <div class="pipe-track">
          <span class="p-lane">MMAC 通道</span>
          <div class="p-bar">
            <span class="pb wait" style="grid-column: 1 / 4">首次等待</span>
            <span class="pb calc" style="grid-column: 4 / 7">算 T0（与 T1 重叠）</span>
            <span class="pb calc" style="grid-column: 7 / 10">算 T1（与 T2 重叠）</span>
            <span class="pb calc" style="grid-column: 10 / 12">算 T2</span>
          </div>
        </div>
      </div>
    </div>
    <figcaption>软件流水线示意（不代表真实周期比例）。代价是双缓冲占用约 2 倍暂存寄存器或 LDS，需与 Occupancy 权衡。</figcaption>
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

.lanes {
  display: grid;
  grid-template-columns: repeat(8, minmax(0, 1fr));
  gap: .25rem;
  max-width: 28rem;
  margin: .6rem 0;
}

.lanes span {
  padding: .13rem;
  text-align: center;
  border: 1px dashed var(--vp-c-divider);
  border-radius: .3rem;
  font-variant-numeric: tabular-nums;
}

.lanes span.active {
  border-style: solid;
  border-color: var(--vp-c-brand-1);
  background: var(--vp-c-brand-soft);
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
  grid-template-columns: 8.8rem 1fr auto;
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
  white-space: nowrap;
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
:global(.dark) .cell-else { background: rgba(20, 184, 166, 0.18); border-color: #2dd4bf; color: #5eead4; }
:global(.dark) .g0 { background: rgba(59, 130, 246, 0.22); border-color: #60a5fa !important; color: #93c5fd; }
:global(.dark) .g1 { background: rgba(20, 184, 166, 0.2); border-color: #2dd4bf !important; color: #5eead4; }
:global(.dark) .g2 { background: rgba(245, 158, 11, 0.22); border-color: #fbbf24 !important; color: #fcd34d; }
:global(.dark) .g3 { background: rgba(168, 85, 247, 0.22); border-color: #c084fc !important; color: #d8b4fe; }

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
:global(.dark) .sw-note.bad { color: #f87171; }
:global(.dark) .sw-note.good { color: #34d399; }

/* Software pipelining swimlanes */
.pipe-section { margin-top: .65rem; }
.pipe-heading { font-size: .78rem; font-weight: 600; margin-bottom: .35rem; color: var(--vp-c-text-1); }
.pipe-track {
  display: grid;
  grid-template-columns: 5.4rem 1fr;
  align-items: center;
  gap: .45rem;
  margin-bottom: 4px;
}
.p-lane { font-size: .74rem; color: var(--vp-c-text-2); font-weight: 600; }
.p-bar {
  display: grid;
  grid-template-columns: repeat(11, minmax(0, 1fr));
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
.pb.idle { background: var(--vp-c-bg); border: 1px dashed var(--vp-c-divider); color: var(--vp-c-text-3); font-weight: 400; }
:global(.dark) .pb.load { background: rgba(59, 130, 246, 0.24); color: #93c5fd; }
:global(.dark) .pb.calc { background: rgba(20, 184, 166, 0.24); border-color: #2dd4bf; color: #5eead4; }
:global(.dark) .pb.wait { background: rgba(245, 158, 11, 0.22); border-color: #fbbf24; color: #fcd34d; }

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

@media (max-width: 639px) {
  .mapping, .div-row, .swizzle-wrap, .pipe-track {
    grid-template-columns: minmax(0, 1fr);
  }
  .pyr-tier.t1, .pyr-tier.t2, .pyr-tier.t3, .pyr-tier.t4 {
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
