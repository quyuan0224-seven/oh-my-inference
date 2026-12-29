# AGENTS.md

> 只保留硬性约定。[状态与认领](docs/00-status.md) · [里程碑与验收](docs/06-roadmap.md) · [专题研究流程](docs/07-development-workflow.md)

## 开工前

1. 默认直接在 `main` 分支开发和提交。只有用户明确要求时，才新建分支或在其他分支开发。
2. 确认当前分支后执行 `git pull --ff-only`。
3. 读状态页的“当前快照”和“当前认领”。
4. 在认领表加一行，记录任务、主机 / agent、分支和状态。

## 硬性规则

- 只做[状态页](docs/00-status.md)当前里程碑范围内的任务。专题衍生方向先记为候选
- 按[路线图锁定规则](docs/06-roadmap.md#baseline)执行。增删、合并、拆分、重排里程碑或更改锁定目标、原则及核心交付，须经用户明确确认。变更范围前先更新状态页
- 每个里程碑结束时逐项核对交付结果、证据和缺口，记录是否进入下一阶段及理由
- 每个核心机制都要能独立实现，对照 vLLM 和 SGLang，通过实验形成自己的判断
- Python >= 3.10，M0–M2 的自研引擎和测试只用标准库。真实框架实验使用独立环境
- 分层：`serving -> engine -> model`，`model` 不反向依赖 `engine`
- 改公共契约必须同步 `engine/types.py`、实现、测试和文档
- 不做无关重构；先正确，后性能
- 测试：`python3 -m unittest discover -v`，必须全绿
- 完成任务：更新状态页的任务状态 + 在“变更日志”加一行，代码和文档同一次 commit
- 提交信息用 Conventional Commits，描述用中文（type/scope 保持英文），例如 `feat(scheduler): 增加 token budget`

## 不能破坏的 invariants

1. prefill + decode 的 logits 与 `forward_full` 一致
2. 请求结束必须释放 KV cache
3. `generate()` 只能在 engine 空闲时调用
4. `SchedulerOutput` 是 Scheduler -> ModelRunner 的唯一输入契约
5. `needs_logits=False` 的请求不得产出 token
6. 每个调度步至少推进一个 token
7. KV 分配失败必须报错，不能静默跳过

## 冲突处理

- 用 `git pull --rebase`；不要 force push `main`
- 认领表冲突：以先 push 且已开始工作的主机为准，另一方换任务
- 决策有分歧：在状态页的“决策记录”加一行，写清选项和取舍
