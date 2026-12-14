<script setup lang="ts">
import { computed, ref } from 'vue'

const props = defineProps<{ mode: 'launch' | 'mask' }>()
const count = ref(1000)
const threads = ref(256)
const blocks = computed(() => Math.ceil(count.value / threads.value))
const cuLimit = computed(() => Math.min(64, blocks.value))
const waves = computed(() => threads.value / 64)
const start = computed(() => (blocks.value - 1) * threads.value)
const active = (wave: number) => Math.min(64, Math.max(0, count.value - start.value - 64 * wave))
const mode = ref('valid')
const lane = ref(39)
const participates = (n: number) =>
  mode.value === 'before' || (n < 40 && (mode.value === 'valid' || n % 2 === (mode.value === 'even' ? 0 : 1)))
const stages = [
  ['before', '检查前'], ['valid', 'i < 1000'], ['even', '有效且为偶数'], ['odd', '有效且为奇数']
]
const enabled = computed(() => Array.from({ length: 64 }, (_, i) => i).filter(participates))
</script>

<template>
  <section v-if="props.mode === 'launch'" class="practice" aria-label="Wave64 启动参数练习">
    <strong>同一批工作能分给多少个 CU？</strong>
    <div class="choices">
      <label>元素数 {{ count }}
        <input type="range" v-model.number="count" min="1" max="4096" aria-label="元素数" />
      </label>
      <label>每 Block 线程数
        <select v-model.number="threads"><option v-for="n in [64,128,256,512]" :key="n">{{ n }}</option></select>
      </label>
    </div>
    <div class="choices presets">
      <button v-for="[n, t] in [[4096,256],[4096,64],[1000,256],[1024,128],[1025,128]]" :key="n" type="button"
        :aria-pressed="count === n && threads === t" @click="count = n; threads = t">{{ n }} 个 / {{ t }} 线程</button>
    </div>
    <div aria-live="polite">
      <p>共 <b>{{ blocks }} 个 Block</b>，启动 {{ blocks }} × {{ threads }} = {{ blocks * threads }} 个线程。边界检查挡住 {{ blocks * threads - count }} 个。</p>
      <div class="cu-grid" aria-hidden="true">
        <span v-for="unit in 64" :key="unit" :class="{ eligible: unit <= cuLimit }"></span>
      </div>
      <p>最多 <b>{{ cuLimit }} / 64 个 CU</b> 能同时分到工作。整个 Grid 共 <b>{{ blocks * waves }} 个 wave</b>，每个 Block 有 {{ waves }} 个。</p>
      <small>每格代表一个 CU。着色数量按 Block 数和 CU 数中较小的一个计算，实际分派由设备决定。</small>
      <p>Block {{ blocks - 1 }} 从 i = {{ start }} 开始。每条色带表示一个 wave 中通过检查的比例。</p>
      <div v-for="w in waves" :key="w" class="bar-row">
        <span>Wave {{ w - 1 }}</span>
        <span class="track"><i :style="{width: active(w - 1) / 64 * 100 + '%'}" /></span>
        <b>{{ active(w - 1) }} / 64</b>
      </div>
    </div>
  </section>
  <section v-else class="practice" aria-label="执行掩码练习">
    <strong>Block 3 · Wave 3 · 全局索引 960–1023</strong>
    <div class="choices stages">
      <button v-for="[id, label] in stages" :key="id" type="button" :aria-pressed="mode === id" @click="mode = id">{{ label }}</button>
    </div>
    <div class="lane-grid" aria-hidden="true">
      <span v-for="n in 64" :key="n" :class="{ on: participates(n - 1), picked: lane === n - 1 }">{{ n - 1 }}</span>
    </div>
    <div class="choices pick-lane">
      <label>查看 Lane {{ lane }}<input type="range" v-model.number="lane" min="0" max="63" aria-label="查看 Lane" /></label>
      <button v-for="n in [39,40]" :key="n" type="button" :aria-pressed="lane === n" @click="lane = n">Lane {{ n }}</button>
    </div>
    <div class="feedback" aria-live="polite">
      <b>{{ enabled.length }} / 64 个 lane 参与</b> · 实框参与，虚框屏蔽
      <p>Lane {{ lane }} 对应 i = 960 + {{ lane }} = {{ 960 + lane }}。<template v-if="mode === 'before'">当前还没判断边界，所有 lane 都要比较。</template><template v-else-if="lane >= 40">索引越界，跳过数组读写。</template><template v-else-if="participates(lane)">满足当前条件，可以读写数组。</template><template v-else>索引有效，当前分支跳过它。</template></p>
    </div>
    <small>奇偶分支是额外练习。原程序只检查 i &lt; 1000。</small>
  </section>
</template>

<style scoped src="./practice.css"></style>
<style scoped>
@media (max-width: 540px) {
  .stages, .pick-lane { display: grid; grid-template-columns: repeat(2, minmax(0,1fr)); }
  .pick-lane label { grid-column: 1 / -1; }
  .pick-lane input { width: 100%; }
  .presets { display: grid; grid-template-columns: repeat(auto-fit, minmax(137px, 1fr)); }
}
.cu-grid { display: grid; grid-template-columns: repeat(16, 1fr); gap: 4px; margin: 16px 0 10px; }
.cu-grid span { background: var(--vp-c-default-soft); border-radius: 3px; height: 14px; border: 1px solid var(--vp-c-divider); }
.cu-grid .eligible { background: var(--vp-c-brand-1); border-color: var(--vp-c-brand-1); }
.lane-grid { display: grid; grid-template-columns: repeat(8, minmax(0, 1fr)); gap: 5px; max-width: 28rem; }
.lane-grid span { text-align: center; border: 1px dashed var(--vp-c-text-3); border-radius: 5px; color: var(--vp-c-text-2); font-size: 13px; }
.lane-grid .on { background: var(--vp-c-brand-soft); border: 1px solid var(--vp-c-brand-1); color: var(--vp-c-brand-1); }
.lane-grid .picked { outline: 2px solid var(--vp-c-text-1); outline-offset: 1px; }
</style>
