<script setup lang="ts">
import { computed, ref } from 'vue'
import { withBase } from 'vitepress'

const questions = [
  {
    chapter: '1.1', path: '/01-overview/software-stack.html#_2-启动参数与向量加法',
    prompt: '1000 个元素，每个 Block 128 个线程，每线程算一个元素。最少启动几个 Block？',
    options: ['7 个', '8 个', '16 个'], answer: 1,
    why: '7 × 128 = 896，还剩 104 个元素，向上取整需启动 8 个 Block。16 是这 8 个 Block 在 Wave64 下的 wave 总数。'
  },
  {
    chapter: '1.2', path: '/02-compute/cu-and-simt.html#一个-wave-怎么执行',
    prompt: '最后一个 wave 从全局索引 960 开始。执行 v_cmp_gt_i32 判断 i < 1000 并更新 EXEC 后，最后一个有效 lane 是谁？',
    options: ['Lane 39', 'Lane 40', 'Lane 63'], answer: 0,
    why: '最后一个合法下标是 999。999 − 960 = 39，因此 Lane 0 到 Lane 39 共 40 个通道的 EXEC 为 1，Lane 40..63 被屏蔽。'
  },
  {
    chapter: '1.3', path: '/03-memory/memory-hierarchy.html#_4-1-lds-bank-conflict-与-padding-xor-swizzle',
    prompt: '在 Tiled GEMM 双缓冲中，单 Block LDS 原本为 32 KiB，为消除 32-bank 冲突应该优先选哪种方案？',
    options: ['行尾加 Padding（总 LDS 增至 33 KiB）', '使用零额外空间的 XOR Swizzle', '只在写完后让 Wave A 等 lgkmcnt(0)'], answer: 1,
    why: 'BW100 单 CU 共 64 KiB LDS，一旦超过 32 KiB 会触发 2→1 Block/CU 的 1.75× 悬崖；XOR Swizzle 可在零额外 LDS 下把冲突清零。'
  },
  {
    chapter: '1.4', path: '/04-scheduling/occupancy-and-roofline.html#_1-一个-cu-最多能驻留多少-block-四项资源联合封顶',
    prompt: 'BW100 上某 GEMM 自然占用 105 VGPR 且 scr=0。为提高 Occupancy 强加 __launch_bounds__ 压低寄存器，最可能发生什么？',
    options: ['必然提速，因为驻留 wave 增多', '可能触发 VGPR 溢出到 Scratch（scr > 0），性能暴跌十几倍', '完全没有副作用，只会减少指令数'], answer: 1,
    why: 'BW100 实测强压寄存器诱发溢出后性能反跌 18×~36×。在保证 scr=0 前提下，GEMM 往往更依赖波内 ILP 与数据复用。'
  },
  {
    chapter: '1.5', path: '/02-compute/mmac.html#mmac-in-llm',
    prompt: '在 BW100（MMAC 拐点约 244 FLOPs/B）上，同一个 FP16 线性层（4096×4096）在 Decode batch=16（计算强度约 16 FLOPs/B）时属于哪类瓶颈？',
    options: ['Compute-bound，主要查 MMAC 峰值', 'Memory-bound，退化为受限于权重 HBM 带宽与波量化', '只受限于 SFU 特殊函数吞吐'], answer: 1,
    why: 'Decode 小 M 导致权重复用骤降，计算强度跌至 ~16 FLOPs/B（远在 244 左侧），优化应转向权重带宽、Split-K 防 64 CU 波量化或低比特量化。'
  }
]
const index = ref(0)
const current = computed(() => questions[index.value])
const choices = ref<number[]>([])
const selected = computed(() => choices.value[index.value])
const score = computed(() => questions.filter((q, i) => choices.value[i] === q.answer).length)
function restart() { choices.value = []; index.value = 0 }
</script>

<template>
  <section class="practice" aria-label="第一部分自测">
    <div class="choices">
      <button v-for="(q, i) in questions" :key="q.chapter" type="button"
        :aria-pressed="index === i" @click="index = i">{{ q.chapter }}{{ choices[i] === undefined ? '' : choices[i] === q.answer ? ' ✓' : ' ×' }}</button>
    </div>
    <div aria-live="polite"><strong>{{ current.prompt }}</strong></div>
    <div class="choices answers">
      <button v-for="(option, i) in current.options" :key="i" type="button"
        :aria-pressed="selected === i" @click="choices[index] = i">{{ option }}</button>
    </div>
    <div aria-live="polite">
      <div v-if="selected !== undefined" class="feedback">
        <b>{{ selected === current.answer ? '答对了。' : '再想一想。' }}</b>{{ current.why }}
        <a :href="withBase(current.path)">回看 {{ current.chapter }}</a>
      </div>
      <p>已答 {{ choices.filter(n => n !== undefined).length }} / 5 题，当前答对 {{ score }} 题。</p>
    </div>
    <div class="choices">
      <button v-if="index < questions.length - 1" type="button" @click="index++">下一题</button>
      <button type="button" @click="restart">重新练习</button>
    </div>
  </section>
</template>
<style scoped src="./practice.css"></style>
<style scoped>
.answers { display: grid; align-items: stretch; }
.answers button { text-align: left; }
.choices:first-child { margin-top: 0; }
.choices:last-child { margin-bottom: 0; }
</style>
