<script setup lang="ts">
import { computed, ref } from 'vue'

defineProps<{ experiment: 'E01' | 'E04' }>()
// E01, E04: medians from the corresponding BW100 lab tables.
const strides = [1, 2, 4, 8, 16, 32]
const bandwidth = [530.35, 407.37, 211.12, 103.05, 52.00, 33.62]
const selected = ref(0)
const stride = computed(() => strides[selected.value])
const chains = [1, 2, 4, 8]
const data = [
  { lds: 0, waves: 32, ms: [0.0693, 0.0569, 0.0582, 0.0806] },
  { lds: 16, waves: 16, ms: [0.1210, 0.0868, 0.0820, 0.0904] },
  { lds: 32, waves: 8, ms: [0.2291, 0.1578, 0.1480, 0.1559] },
  { lds: 48, waves: 4, ms: [0.4560, 0.3170, 0.2446, 0.2278] }
]
const rowIndex = ref(3)
const row = computed(() => data[rowIndex.value])
const fastest = computed(() => row.value.ms.indexOf(Math.min(...row.value.ms)))
</script>

<template>
  <section v-if="experiment === 'E01'" class="practice" aria-label="E01 步长对照">
    <strong>BW100 · E01 实测</strong>
    <p>每个 lane 读一个 4 B 的 float。选择步长，观察第一个 wave 的前 8 个 lane。</p>
    <div class="choices">
      <button v-for="(s, i) in strides" :key="s" type="button" :aria-pressed="i === selected" @click="selected = i">步长 {{ s }}</button>
    </div>
    <div class="offsets">
      <span v-for="n in 8" :key="n">Lane {{ n - 1 }}<br /><b>A[{{ (n - 1) * stride }}]</b></span>
    </div>
    <div aria-live="polite">
      <p>相邻起始地址相隔 <b>{{ stride * 4 }} B</b>。这 8 个 lane 合计只取 32 B，首尾覆盖 {{ (7 * stride + 1) * 4 }} B。</p>
      <div class="bar-row"><span>步长 1</span><span class="track"><i style="width:100%" /></span><b>530.35 GB/s</b></div>
      <div class="bar-row"><span>当前</span><span class="track"><i :style="{width: bandwidth[selected] / bandwidth[0] * 100 + '%'}" /></span><b>{{ bandwidth[selected].toFixed(2) }} GB/s</b></div>
    </div>
    <small>带宽按整个拷贝的有效读写量计算。上方的地址跨度不能直接换算成显存流量。</small>
  </section>
  <section v-else class="practice" aria-label="E04 独立加载链对照">
    <strong>BW100 · E04 实测</strong>
    <p>每个线程共读 64 个节点。先选每 Block 预留的 LDS，再看拆成几条独立链最快。</p>
    <div class="choices">
      <button v-for="(item, i) in data" :key="item.lds" type="button" :aria-pressed="rowIndex === i" @click="rowIndex = i">{{ item.lds }} KiB</button>
    </div>
    <div aria-live="polite">
      <p>HIP 报告每 CU 最多驻留 <b>{{ row.waves / 4 }} 个 Block × 4 = {{ row.waves }} 个 wave</b>。</p>
      <div v-for="(ms, i) in row.ms" :key="i" class="bar-row">
        <span>{{ chains[i] }} 条链</span>
        <span class="track"><i :class="{ fastest: i === fastest }" :style="{ width: ms / 0.46 * 100 + '%' }" /></span>
        <b>{{ ms.toFixed(4) }} ms</b>
      </div>
      <p class="feedback">本组最快的是 <b>{{ chains[fastest] }} 条链</b>，每条链读 {{ 64 / chains[fastest] }} 个节点。</p>
    </div>
    <small>条形越短，耗时越少。各档共用 0–0.46 ms 刻度，显示五轮中位数。</small>
  </section>
</template>
<style scoped src="./practice.css"></style>
<style scoped>
.offsets { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 5px; }
.offsets span { border-radius: 6px; background: var(--vp-c-bg); text-align: center; font-size: 12px; padding-block: 4px; }
.offsets b { color: var(--vp-c-brand-1); }
.track .fastest { background: var(--vp-c-green-1); }
@media (min-width: 640px) { .offsets { grid-template-columns: repeat(8, minmax(0,1fr)); } }
</style>
