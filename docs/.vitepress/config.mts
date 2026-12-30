import { defineConfig } from 'vitepress'
import mathjax3 from 'markdown-it-mathjax3'

const base = '/dcu-microarch-guide/'

export default defineConfig({
  base,
  lang: 'zh-CN',
  title: 'DCU 微架构指南',
  description: '从 DCU 微架构原理、Profiling 工具链到 HIP / Triton / lightop 实战与大模型推理优化',
  head: [['link', { rel: 'icon', type: 'image/png', href: `${base}dcu-icon.png` }]],

  markdown: {
    config: (md) => {
      md.use(mathjax3)
    }
  },

  themeConfig: {
    skipToContentLabel: '跳到正文',
    sidebarMenuLabel: '章节目录',
    returnToTopLabel: '返回顶部',
    darkModeSwitchLabel: '外观',

    outline: {
      level: [2, 3],
      label: '本页目录'
    },

    search: {
      provider: 'local',
      options: {
        translations: {
          button: { buttonText: '搜索文档', buttonAriaLabel: '搜索文档' },
          modal: {
            noResultsText: '未找到相关内容',
            resetButtonTitle: '清除查询',
            footer: { selectText: '选择', navigateText: '切换' }
          }
        }
      }
    },

    docFooter: {
      prev: '上一章',
      next: '下一章'
    },

    nav: [
      { text: '首页', link: '/' },
      { text: '优化方法论', link: '/00-plan/methodology' },
      { text: '微架构原理', link: '/01-overview/software-stack' },
      { text: 'Profiling 工具', link: '/profiling/01-toolchain-overview' },
      { text: '实战实验', link: '/labs/' },
      { text: '大模型优化', link: '/cases/llm-operators-playbook' },
      { text: 'Agent 约束卡', link: '/05-modeling/auto-analysis' }
    ],

    sidebar: [
      {
        text: '专题总览与方法论',
        collapsed: false,
        items: [
          { text: '首页导览', link: '/' },
          { text: '性能优化方法论总纲', link: '/00-plan/methodology' },
          { text: 'BW100 实测基线', link: '/baselines/bw100-gfx936' },
          { text: 'BW1101 跨代实测基线', link: '/baselines/bw1100-gfx938' }
        ]
      },
      {
        text: '第一部分：DCU 微架构原理',
        collapsed: false,
        items: [
          { text: '1.1 从 Kernel 启动到 CU', link: '/01-overview/software-stack' },
          { text: '1.2 CU、Wavefront 与计算路径', link: '/02-compute/cu-and-simt' },
          { text: '1.3 数据路径、缓存与同步', link: '/03-memory/memory-hierarchy' },
          { text: '1.4 调度、流水线与 Roofline', link: '/04-scheduling/occupancy-and-roofline' },
          { text: '1.5 MMAC 与 Tiled GEMM 解剖', link: '/02-compute/mmac' },
          { text: '1.6 三分钟白板复述与双算子自检', link: '/01-overview/whiteboard-review' }
        ]
      },
      {
        text: '第二部分：Profiling 工具链',
        collapsed: false,
        items: [
          { text: '2.1 框架级热点与软件栈探测', link: '/profiling/01-toolchain-overview' },
          { text: '2.2 PMC 采集与自动诊断', link: '/profiling/02-hipprof-and-parser' },
          { text: '2.3 设备端 ISA（.s）反汇编审查', link: '/profiling/03-isa-and-sim' }
        ]
      },
      {
        text: '第三部分：底层与算子实战',
        collapsed: false,
        items: [
          { text: '实验索引', link: '/labs/' },
          { text: '环境准备', link: '/labs/lab-setup' },
          {
            text: 'HIP 底层微基准',
            collapsed: false,
            items: [
              { text: 'E01 · 合并访存与 float4', link: '/labs/lab01-memory-coalescing' },
              { text: 'E02 · LDS Bank Conflict', link: '/labs/lab02-lds-bank-conflict' },
              { text: 'E03 · SIMT 分支发散', link: '/labs/lab03-branch-divergence' },
              { text: 'E04 · Occupancy 与 ILP', link: '/labs/lab04-occupancy-ilp' },
              { text: 'E05 · Wave Shuffle 规约', link: '/labs/lab05-wave-shuffle-reduction' },
              { text: 'E06 · 存储延迟阶梯', link: '/labs/lab08-memory-latency-ladder' },
              { text: 'E07 · MMAC Builtin 峰值', link: '/labs/lab09-mmac-builtin-and-valu' }
            ]
          },
          {
            text: 'Triton / lightop 算子',
            collapsed: false,
            items: [
              { text: 'E08 · 融合 RMSNorm', link: '/labs/lab06-triton-lightop-rmsnorm' },
              { text: 'E09 · GEMM 计时与 PMC', link: '/labs/lab07-triton-gemm-vs-rocblas' },
              { text: 'E10 · 推理 Shape GEMM 调优', link: '/labs/lab10-triton-gemm-tuning' }
            ]
          }
        ]
      },
      {
        text: '第四部分：大模型推理优化',
        collapsed: false,
        items: [
          { text: '4.1 推理热点与系统瓶颈', link: '/llm-opt/01-framework-profiling' },
          { text: '4.2 GEMM、量化与 MoE 优化', link: '/llm-opt/02-gemm-and-moe' },
          { text: '4.3 Attention 与 KV Cache 优化', link: '/llm-opt/03-attention-kvcache' },
          { text: '4.4 LSTM Persistent 拆解', link: '/cases/lstm-persistent-kernel' },
          { text: '4.5 算子映射、六步法与反馈', link: '/cases/llm-operators-playbook' }
        ]
      },
      {
        text: 'Agent 约束与路线图',
        collapsed: false,
        items: [
          { text: '面向 Agent 的微架构约束卡', link: '/05-modeling/auto-analysis' },
          { text: '后续实验路线图与更新日志', link: '/roadmap' },
          { text: '专题实施方案（项目规划）', link: '/00-plan/research-plan' }
        ]
      }
    ],

    socialLinks: [
      { icon: 'github', link: 'https://github.com/mantuoluozk/dcu-microarch-guide' }
    ]
  }
})
