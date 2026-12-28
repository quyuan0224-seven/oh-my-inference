# oh-my-inference

面向推理优化岗位的长期实践项目。用自研引擎 `mini_vllm` 理解每个核心机制，对照 **vLLM 和 SGLang** 的设计，在真实负载上检验自己的判断。

两条路线围绕同一个问题推进。自研侧先用最小实现验证正确性，成熟框架侧通过源码、性能基线与改动前后的实验，找出收益和代价。

## 从哪里开始

| 想了解什么 | 入口 |
|---|---|
| 现在做到哪里，谁在做 | [00 · 项目状态与任务认领](docs/00-status.md) |
| 为什么自己写引擎，实验在哪里做 | [04 · 项目定位与长期目标](docs/04-project-vision.md) |
| 岗位要求哪些能力，怎样证明掌握 | [05 · 岗位画像与能力地图](docs/05-capability-map.md) |
| 哪些目标已锁定，每阶段怎样验收 | [06 · Roadmap V1.0 与验收](docs/06-roadmap.md#baseline) |
| 如何推演、比较、实验与复盘 | [07 · 开发与专题研究流程](docs/07-development-workflow.md) |

**首个专题**　[从串行调度到 Continuous Batching](docs/07-development-workflow.md#scheduler)。A 已经开始生成，B 中途到达。如何让 B 尽早拿到首个 token，同时让 A 继续平稳生成？

## 运行 mini_vllm

[mini_vllm 快速开始](mini_vllm/README.md) · [mini_vllm 设计与实现](docs/03-mini-vllm-design-and-implementation.md)

S1 基线的接口能表达批量请求，调度器仍然逐个处理请求。模型是随机权重的单层单头 Attention，观察示例时重点看调度阶段、计算进度与 KV 回收。

```text
Server
  -> EngineCore
       -> Scheduler
       -> KVCacheManager
       -> ModelRunner -> TinyAttentionModel + Sampler
```

代码按功能模块分目录：

```text
mini_vllm/
├── serving/        # HTTP server
├── engine/         # EngineCore / Scheduler / KVCacheManager / ModelRunner / types
├── model/          # toy model / KV storage / sampler
├── examples/
│   └── prefill_decode_kv_cache_trace.py
└── tests/
```

它支持：

- 单请求串行、FCFS 排队；
- prefill 一次写入 prompt 的 KV；
- decode 每步只算一个新 token；
- 每请求一段连续 KV cache；
- 最小 HTTP `/generate`；
- prefill/decode 与 full-forward 的 KV cache 正确性测试。

在仓库根目录使用 Python 3.10 或更高版本运行。自研引擎在 M0～M2 只依赖标准库。

```bash
python3 -m mini_vllm.examples.prefill_decode_kv_cache_trace --max-tokens 6 --temperature 0.8
python3 -m unittest discover -v
python3 -m mini_vllm.serving.server --port 8000
```

## 技术背景

1. [vLLM 架构与核心模块调研](docs/01-vllm-architecture-research.md)
   - vLLM 的分层与进程模型
   - Scheduler、KV Cache Manager、Worker/ModelRunner、Sampler 等模块职责
   - 请求生命周期、continuous batching、paged attention、chunked prefill、prefix caching、preemption
   - 哪些是核心，哪些是工程化能力

2. [最小 Custom Inference 设计方案（V1 讨论稿）](docs/02-mini-inference-design-proposal.md)
   - paged KV cache / block table
   - continuous batching 与 token-budget scheduler
   - 正确性验证、伪代码与技术取舍

3. [mini_vllm 设计与实现](docs/03-mini-vllm-design-and-implementation.md)
   - 从 HTTP 入口到模型计算的执行路径和基线测试

多主机协作前先读 [AGENTS.md](AGENTS.md) 和[状态页](docs/00-status.md)。技术方案见设计稿，阶段范围和验收以[路线图](docs/06-roadmap.md)为准。
