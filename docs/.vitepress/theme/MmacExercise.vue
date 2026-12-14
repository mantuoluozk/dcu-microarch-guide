<script setup lang="ts">
import { computed, ref } from 'vue'

defineProps<{ kind: 'matrix' | 'lane' | 'pack' | 'accumulate' | 'pipeline' | 'utilization' }>()

const a = [[1, 2], [3, 4]]
const b = [[5, 6], [7, 8]]
const row = ref(0)
const col = ref(0)
const factors = computed(() => a[row.value].map((value, k) => [value, b[k][col.value]]))
const result = computed(() => factors.value.reduce((sum, [left, right]) => sum + left * right, 0))
const matrices = [
  { name: 'A', values: a, tone: 'a' },
  { name: 'B', values: b, tone: 'b' },
  { name: 'D', values: a.map(values => b[0].map((_, c) => values.reduce((sum, value, k) => sum + value * b[k][c], 0))), tone: 'd' }
]

const lane = ref(2)
const layout = ref('plain')
const axis = computed(() => lane.value % 16)
const group = computed(() => Math.floor(lane.value / 16))
const kStart = computed(() => 4 * group.value)
const outputColumns = computed(() => Array.from({ length: 4 }, (_, j) =>
  layout.value === 'lit' ? 4 * group.value + j : group.value + 4 * j
))
const mapNames = computed(() => layout.value === 'lit' ? ['D'] as const : ['A', 'B', 'D'] as const)
const outputComponent = ref(0)
const dependencyCol = computed(() => outputColumns.value[outputComponent.value])
const laneGroups = [0, 16, 32, 48]

function activeCell(name: 'A' | 'B' | 'D', r: number, c: number) {
  if (name === 'A') return r === axis.value && Math.floor(c / 4) === group.value
  if (name === 'B') return c === axis.value && Math.floor(r / 4) === group.value
  return r === axis.value && outputColumns.value.includes(c)
}

const formats = { FP32: 32, FP16: 16, BF16: 16, FP8: 8, INT4: 4 }
const dtype = ref<keyof typeof formats>('FP16')
const bits = computed(() => formats[dtype.value])
const valuesPerRegister = computed(() => 32 / bits.value)

const step = ref(0)
const products = [16, 32, 48, 64]
const partial = computed(() => products.slice(0, step.value).reduce((sum, value) => sum + value, 0))
const schedule = ref<'independent' | 'dependent'>('independent')
const latency = 8
const starts = computed(() => schedule.value === 'independent' ? [0, 2, 4] : [0, 8, 16])
const finish = computed(() => starts.value[2] + latency)
const timelineLength = 24
const marks = [0, 4, 8, 12, 16, 20, timelineLength]
const usefulRows = ref(4)
</script>

<template>
  <div v-if="kind === 'matrix'" class="mmac-demo">
    <p class="hint">点击 D 的一个元素，查看参与计算的 A 行与 B 列。这里取 C = 0。</p>
    <div class="math-panels">
      <div v-for="matrix in matrices" :key="matrix.name" class="matrix-panel">
        <strong>{{ matrix.name }} <small>2 × 2</small></strong>
        <div class="small-matrix" :aria-label="matrix.name + ' 矩阵'">
          <template v-for="(values, r) in matrix.values" :key="r">
            <template v-for="(value, c) in values" :key="c">
              <button v-if="matrix.name === 'D'" type="button" class="cell" :class="{ d: r === row && c === col }"
                :aria-pressed="r === row && c === col" :aria-label="`D[${r},${c}] = ${value}`"
                @click="row = r; col = c">{{ value }}</button>
              <span v-else class="cell" :class="(matrix.name === 'A' ? row === r : col === c) ? matrix.tone : ''">{{ value }}</span>
            </template>
          </template>
        </div>
      </div>
    </div>
    <p class="readout" aria-live="polite"><code>D[{{ row }},{{ col }}] = {{ factors.map(pair => pair.join(' × ')).join(' + ') }} = {{ result }}</code></p>
  </div>

  <div v-else-if="kind === 'lane'" class="mmac-demo">
    <div class="controls">
      <label><span>Lane <strong>{{ lane }}</strong></span>
        <input v-model.number="lane" type="range" min="0" max="63" aria-label="Lane 编号" />
      </label>
      <label>输出布局
        <select v-model="layout">
          <option value="plain">普通 FP16</option>
          <option value="lit">BW1100 _lit_lts</option>
        </select>
      </label>
    </div>
    <div class="presets" aria-label="常用 Lane">
      <button v-for="preset in [0, 2, 16, 18, 50, 63]" :key="preset" type="button" :aria-pressed="lane === preset" @click="lane = preset">Lane {{ preset }}</button>
    </div>
    <div class="maps">
      <div v-for="name in mapNames" :key="name" class="matrix-panel">
        <strong>{{ name }} <small>{{ name === 'D' ? '输出' : '输入' }} · 16 × 16</small></strong>
        <div class="map-grid" aria-hidden="true">
          <span v-for="index in 256" :key="index" :class="activeCell(name, Math.floor((index - 1) / 16), (index - 1) % 16) ? name.toLowerCase() : ''" />
        </div>
      </div>
    </div>
    <div class="readout" aria-live="polite">
      <p>第 {{ axis }} 行，组号 {{ group }}。D 写回列 <strong>{{ outputColumns.join('、') }}</strong>。</p>
      <p v-if="layout === 'plain'"><code>A[{{ axis }}, {{ kStart }}..{{ kStart + 3 }}]</code> · <code>B[{{ kStart }}..{{ kStart + 3 }}, {{ axis }}]</code></p>
      <p v-else>本图仅展示 BW1100 上探针确认的 LIT 输出位置。</p>
    </div>
    <div v-if="layout === 'plain'" class="trace">
      <label>追踪一个输出
        <select v-model.number="outputComponent">
          <option v-for="(column, j) in outputColumns" :key="j" :value="j">D[{{ axis }},{{ column }}]</option>
        </select>
      </label>
      <p>A 第 {{ axis }} 行由 Lane <strong>{{ laneGroups.map(offset => axis + offset).join('、') }}</strong> 提供。B 第 {{ dependencyCol }} 列由 Lane <strong>{{ laneGroups.map(offset => dependencyCol + offset).join('、') }}</strong> 提供。</p>
    </div>
  </div>

  <div v-else-if="kind === 'pack'" class="mmac-demo">
    <div class="controls">
      <label>单侧输入精度
        <select v-model="dtype">
          <option v-for="(_, format) in formats" :key="format" :value="format">{{ format }}</option>
        </select>
      </label>
    </div>
    <div v-for="register in 2" :key="register" class="register">
      <strong>v{{ register + 4 }} <small>32 bit</small></strong>
      <div class="register-values" :style="{ gridTemplateColumns: `repeat(${valuesPerRegister}, minmax(0, 1fr))` }">
        <span v-for="field in valuesPerRegister" :key="field" class="a">a{{ (register - 1) * valuesPerRegister + field - 1 }}</span>
      </div>
    </div>
    <p class="readout" aria-live="polite">每个元素 {{ bits }} bit。每 Lane 单侧装 <strong>{{ 2 * valuesPerRegister }} 个元素</strong>。按 64 个 Lane 分担 A 的 16 行，每行由 4 个 Lane 提供，本例得到 K = {{ 8 * valuesPerRegister }}。</p>
  </div>

  <div v-else-if="kind === 'accumulate'" class="mmac-demo">
    <div class="tile-steps" aria-label="选择累计段数">
      <button v-for="segment in 4" :key="segment" type="button" :class="{ a: segment <= step }" :aria-pressed="step === segment"
        @click="step = segment"><strong>第 {{ segment }} 段</strong><small>K {{ (segment - 1) * 16 }}–{{ segment * 16 - 1 }}</small></button>
    </div>
    <div class="readout" aria-live="polite">
      <p><strong>已累加 {{ step }} / 4 段</strong></p>
      <p><code>D[0,0] 的部分和 = {{ step ? products.slice(0, step).join(' + ') + ' = ' + partial : 0 }}</code></p>
      <p>{{ step === 4 ? '四段都已完成，写回整个输出块。' : '部分和保存在寄存器，下一段继续累加。' }}</p>
    </div>
    <div class="presets">
      <button type="button" :disabled="step === 0" @click="step--">上一步</button>
      <button type="button" @click="step = step === 4 ? 0 : step + 1">{{ step === 4 ? '重新演示' : '下一步' }}</button>
    </div>
  </div>

  <div v-else-if="kind === 'pipeline'" class="mmac-demo">
    <div class="controls">
      <label>累加方式
        <select v-model="schedule">
          <option value="independent">独立累加器</option>
          <option value="dependent">同一个累加器</option>
        </select>
      </label>
    </div>
    <div class="timeline" aria-hidden="true">
      <div class="timeline-row"><small>周期</small><div class="axis">
        <span v-for="mark in marks" :key="mark" :style="{ left: mark / timelineLength * 100 + '%' }">{{ mark }}</span>
      </div></div>
      <div v-for="(start, index) in starts" :key="index" class="timeline-row">
        <small>指令 {{ index + 1 }}</small>
        <div class="track"><span class="d" :style="{ left: start / timelineLength * 100 + '%', width: latency / timelineLength * 100 + '%' }">{{ start }}–{{ start + latency }}</span></div>
      </div>
    </div>
    <p class="readout" aria-live="polite">三次发射在第 {{ starts.join('、') }} 周期，最后一次在第 <strong>{{ finish }}</strong> 周期完成。</p>
  </div>

  <div v-else class="mmac-demo">
    <div class="controls">
      <label>实际 M <strong>{{ usefulRows }}</strong>
        <input v-model.number="usefulRows" type="range" min="1" max="16" aria-label="实际 M" />
      </label>
    </div>
    <div class="map-grid utilization" aria-hidden="true">
      <span v-for="index in 256" :key="index" :class="{ d: index <= usefulRows * 16 }" />
    </div>
    <p class="readout" aria-live="polite">有效输出元素 <strong>{{ usefulRows * 16 }} / 256 = {{ (usefulRows / 16 * 100).toFixed(1) }}%</strong></p>
  </div>
</template>

<style scoped src="./mmac-demo.css"></style>
