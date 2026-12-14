<script setup lang="ts">
import { computed, ref } from 'vue'
import { withBase } from 'vitepress'

const questions = [
  {
    chapter: '1.1', path: '/01-overview/software-stack.html#_2-启动参数与向量加法',
    prompt: '1000 个元素，每个 Block 128 个线程，每线程算一个元素。最少启动几个 Block？',
    options: ['7 个', '8 个', '16 个'], answer: 1,
    why: '7 × 128 = 896，还剩 104 个元素。再启动 1 个 Block 就够了。16 是这 8 个 Block 在 Wave64 下的 wave 总数。'
  },
  {
    chapter: '1.2', path: '/02-compute/cu-and-simt.html#一个-wave-怎么执行',
    prompt: '最后一个 wave 从全局索引 960 开始。判断 i < 1000 后，最后一个能写结果的 lane 是谁？',
    options: ['Lane 39', 'Lane 40', 'Lane 63'], answer: 0,
    why: '最后一个合法下标是 999。999 − 960 = 39，Lane 0 到 Lane 39 合计 40 个。'
  },
  {
    chapter: '1.3', path: '/03-memory/memory-hierarchy.html#区分三种等待',
    prompt: '同一 Block 的 Wave A 写 LDS，Wave B 要读这批数据。怎样协调两边？',
    options: ['只让 A 等自己的写完成', '让 B 先多算几次', '整个 Block 在写和读之间同步'], answer: 2,
    why: 'B 可能先执行。让全 Block 一起经过 __syncthreads()，再开始读取，就有了共同的交接点。'
  },
  {
    chapter: '1.4', path: '/04-scheduling/occupancy-and-roofline.html#_3-动手实战-·-只改-lds-预留量',
    prompt: 'HIP 报告每 CU 最多驻留 8 个 wave。能据此确定什么？',
    options: ['每周期发射 8 条指令', '当前配置的驻留上限', '始终有 8 个 wave 就绪'], answer: 1,
    why: '要有足够的 Block 才可能填满这些位置。即使已经驻留，wave 也可能在等加载结果。'
  },
  {
    chapter: '1.5', path: '/02-compute/mmac.html#_5-怎样读延迟和吞吐',
    prompt: '一个 wave 执行一条 16×16×16 FP16 MMAC。8192 FLOPs 代表什么？',
    options: ['整条指令的浮点运算量', '每个 lane 的运算量', '每秒执行的指令数'], answer: 0,
    why: '256 个输出各累加 16 个乘积，每次乘加计 2 次运算。还需要总指令数和耗时，才能换算成每秒的吞吐。'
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
