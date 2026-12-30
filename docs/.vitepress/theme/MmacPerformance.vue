<script setup lang="ts">
import { computed, ref } from 'vue'

defineProps<{ kind: 'chart' | 'calculator' }>()

// BW1100 / gfx938 / DTK 26.04.1, 2026-12-07. Workbook sheet 对比表3-按dtype分档.
// The throughput and rate columns are the maxima reported for each group.
const rows = [
  { type: 'INT4', k: 64, count: 3, max: 651.79, min: 651.23, rate: 0.230, unit: 'TOPS' },
  { type: 'UINT4', k: 64, count: 3, max: 651.23, min: 649.59, rate: 0.230, unit: 'TOPS' },
  { type: 'INT8', k: 32, count: 4, max: 604.15, min: 587.44, rate: 0.427, unit: 'TOPS' },
  { type: 'UINT8', k: 32, count: 4, max: 603.06, min: 587.64, rate: 0.426, unit: 'TOPS' },
  { type: 'BF8', k: 32, count: 2, max: 602.84, min: 595.14, rate: 0.426, unit: 'TFLOPS' },
  { type: 'FP8', k: 32, count: 2, max: 600.15, min: 587.43, rate: 0.424, unit: 'TFLOPS' },
  { type: 'FP16', k: 16, count: 3, max: 301.59, min: 295.63, rate: 0.426, unit: 'TFLOPS' },
  { type: 'BF16', k: 16, count: 3, max: 301.59, min: 301.53, rate: 0.426, unit: 'TFLOPS' },
  { type: 'TF32', k: 8, count: 3, max: 150.79, min: 150.76, rate: 0.426, unit: 'TFLOPS' },
  { type: 'FP32', k: 8, count: 3, max: 42.40, min: 42.40, rate: 0.120, unit: 'TFLOPS' },
  { type: 'FP64', k: 4, count: 3, max: 21.65, min: 21.64, rate: 0.122, unit: 'TFLOPS' },
  { type: 'FP32', k: 4, count: 5, max: 21.01, min: 20.98, rate: 0.119, unit: 'TFLOPS' }
]

const metric = ref<'performance' | 'rate'>('performance')
const ceiling = computed(() => metric.value === 'rate' ? 0.5 : 700)
const groups = [
  { label: '浮点指令', rows: rows.filter(row => row.unit === 'TFLOPS') },
  { label: '整数指令', rows: rows.filter(row => row.unit === 'TOPS') }
]

const selected = ref(6)
const selection = computed(() => rows[selected.value])
const preset = ref<'bw100' | 'bw1100'>('bw100')
const cu = ref<number | string>(64)
const frequency = ref<number | string>(1.3)
const rate = ref<number | string>(0.489)
function applyPreset(target: 'bw100' | 'bw1100') {
  preset.value = target
  if (target === 'bw100') {
    cu.value = 64
    frequency.value = 1.3
    if (selection.value.type === 'FP16' && selection.value.k === 16) rate.value = 0.489
  } else {
    cu.value = 72
    frequency.value = 1.2
    rate.value = selection.value.rate
  }
}
const operationCount = computed(() => 2 * 16 * 16 * selection.value.k)
const projected = computed(() => {
  const values = [cu.value, frequency.value, rate.value]
  if (values.some(value => typeof value !== 'number' || !Number.isFinite(value)) ||
    !Number.isInteger(cu.value) || Number(cu.value) < 1 || Number(frequency.value) <= 0 || Number(rate.value) < 0) return null
  const result = operationCount.value * Number(cu.value) * Number(frequency.value) * Number(rate.value) / 1000
  return Number.isFinite(result) ? result : null
})
</script>

<template>
  <div v-if="kind === 'chart'" class="mmac-demo">
    <div class="controls">
      <label>图表指标
        <select v-model="metric">
          <option value="performance">最高实测算力</option>
          <option value="rate">MMAC / CU / cycle</option>
        </select>
      </label>
    </div>
    <div class="chart-groups" aria-live="polite">
      <div v-for="group in groups" :key="group.label" class="chart-group">
        <strong>{{ group.label }}</strong>
        <small>{{ metric === 'rate' ? 'MMAC / CU / cycle' : group.rows[0].unit }}</small>
        <div v-for="item in group.rows" :key="item.type + item.k" class="bar-row">
          <span>{{ item.type }} <small>K{{ item.k }}</small></span>
          <div class="bar-track" aria-hidden="true"><span :class="item.unit === 'TOPS' ? 'b' : 'a'"
            :style="{ width: (metric === 'rate' ? item.rate : item.max) / ceiling * 100 + '%' }" /></div>
          <strong>{{ metric === 'rate' ? item.rate.toFixed(3) : item.max.toFixed(2) }}</strong>
        </div>
      </div>
    </div>
    <details class="source-table">
      <summary>查看各组数据</summary>
      <div class="table-scroll" tabindex="0" aria-label="BW1100 吞吐明细">
        <table><thead><tr><th>形状与类型</th><th>用例数</th><th>实测范围</th><th>最高 MMAC / CU / cycle</th></tr></thead>
          <tbody><tr v-for="item in rows" :key="item.type + item.k">
            <td>{{ item.type }} · 16×16×{{ item.k }}</td><td>{{ item.count }}</td>
            <td>{{ item.min.toFixed(2) }}–{{ item.max.toFixed(2) }} {{ item.unit }}</td><td>{{ item.rate.toFixed(3) }}</td>
          </tr></tbody>
        </table>
      </div>
    </details>
  </div>

  <div v-else class="mmac-demo">
    <div class="controls" style="margin-bottom: 0.5rem;">
      <button type="button" :aria-pressed="preset === 'bw100'" @click="applyPreset('bw100')">BW100 (gfx936 · 64 CU / 1.3 GHz)</button>
      <button type="button" :aria-pressed="preset === 'bw1100'" @click="applyPreset('bw1100')">BW1100 (gfx938 · 72 CU / 1.2 GHz)</button>
    </div>
    <div class="controls calculator">
      <label>指令类型
        <select v-model.number="selected" @change="rate = selection.rate">
          <option v-for="(item, index) in rows" :key="item.type + item.k" :value="index">{{ item.type }} · 16×16×{{ item.k }}</option>
        </select>
      </label>
      <label>计算单元（CU）<input v-model.number="cu" type="number" min="1" step="1" /></label>
      <label>频率（GHz）<input v-model.number="frequency" type="number" min="0.01" step="0.01" /></label>
      <label>R（MMAC / CU / cycle）<input v-model.number="rate" type="number" min="0" step="0.001" /></label>
    </div>
    <div class="readout" aria-live="polite">
      <p v-if="projected === null">请输入正整数 CU、正频率和非负的 R。</p>
      <template v-else>
        <p>模型估算 <output>{{ projected.toFixed(2) }} {{ selection.unit }}</output></p>
        <p><code>{{ operationCount.toLocaleString('en-US') }} × {{ rate }} × {{ cu }} × {{ frequency }} / 1000</code></p>
      </template>
    </div>
  </div>
</template>

<style scoped src="./mmac-demo.css"></style>
