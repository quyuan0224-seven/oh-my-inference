# AGENTS.md

> 只保留硬性约定。[项目进展](docs/00-status.md) · [里程碑与验收](docs/06-roadmap.md) · [专题研究流程](docs/07-development-workflow.md)

## 开工前

1. 默认直接在 `main` 分支开发和提交。只有用户明确要求时，才新建分支或在其他分支开发。
2. 确认当前分支后执行 `git pull --ff-only`。分支分叉时用 `git pull --rebase`，禁止强制推送 `main`。
3. 阅读项目进展，确认当前里程碑及验收范围。

## 硬性规则

- 只做当前里程碑范围内的任务。按[路线图锁定规则](docs/06-roadmap.md#baseline)执行，调整里程碑或更改锁定目标、原则及核心交付须经用户明确确认
- 仅在整体进展或里程碑达成情况有实质变化时更新 [00-status.md](docs/00-status.md)。直接更新现状，不逐次记录操作
- 每个里程碑结束时逐项核对交付结果、证据和缺口，再决定是否进入下一阶段
- 每个核心机制都要能独立实现，对照 vLLM 和 SGLang，通过实验形成自己的判断
- Python >= 3.10，M0–M2 的自研引擎和测试只用标准库。真实框架实验使用独立环境
- 分层：`serving -> engine -> model`，`model` 不反向依赖 `engine`
- 改公共契约必须在同一次提交中同步 `engine/types.py`、实现、测试和文档
- 不做无关重构；先正确，后性能
- 测试：`python3 -m unittest discover -v`，必须全绿
- 提交信息用 Conventional Commits，描述用中文（type/scope 保持英文），例如 `feat(scheduler): 增加 token budget`

## 不能破坏的 invariants

1. prefill + decode 的 logits 与 `forward_full` 一致
2. 请求结束必须释放 KV cache
3. `generate()` 只能在 engine 空闲时调用
4. `SchedulerOutput` 是 Scheduler -> ModelRunner 的唯一输入契约
5. `needs_logits=False` 的请求不得产出 token
6. 每个调度步至少推进一个 token
7. KV 分配失败必须报错，不能静默跳过
