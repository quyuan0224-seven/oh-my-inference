# 项目状态与任务认领

> 这里只记录“现在在哪、谁在做、最近改了什么”。
> [项目定位](04-project-vision.md) · [岗位与能力](05-capability-map.md) · [里程碑与验收](06-roadmap.md) · [专题研究流程](07-development-workflow.md)

## 当前快照

- [Roadmap V1.0](06-roadmap.md#baseline) 已锁定，规划快照为 `roadmap-v1.0`。M5 专项与各阶段的技术选型保留调整空间。
- [mini_vllm 基线](03-mini-vllm-design-and-implementation.md) 已完成 S1 批量契约。调度器仍按先来先服务串行执行。
- 当前处于 M1 MVP-A，下一组任务为 [M1-A 调度](06-roadmap.md#m1-a)（S2～S4）。
- 下一步从 [Scheduler 专题](07-development-workflow.md#scheduler) 的双请求样例开始，先推演 S2 的设计。框架对照已有静态源码依据，真实 GPU 性能待测。
- 测试 `python3 -m unittest discover -v` 通过 7 项。
- 最后更新于 2026-12-28。

## M1 小步计划

> 此表维护任务依赖和进度。[路线图](06-roadmap.md) 定义范围与验收，[V1 设计稿](02-mini-inference-design-proposal.md) 保留技术方案与备选项。

| ID | 小步 | 依赖 | 状态 |
|---|---|---|---|
| S0 | 重命名 `v0_1` -> `mini_vllm` | — | ✅ 已完成 |
| S1 | 批量契约重构 | S0 | ✅ 已完成 |
| S2 | 多请求 logical batch | S1 | 待开始 |
| S3 | chunked prefill | S2 | 待开始 |
| S4 | token budget | S3 | 待开始 |
| S5 | BlockPool | S4 | 待开始 |
| S6 | PagedKVCache 存储 | S5 | 待开始 |
| S7 | `forward_paged` + oracle | S6 | 待开始 |
| S8 | 引擎切换 paged KV | S7 | 待开始 |
| S9 | 多头 / 多层模型 | S8 | 待开始 |
| S10 | top-p 采样 | S1 | 待开始 |
| S11 | CLI trace + 集成测试 | S9, S10 | 待开始 |

## 当前认领

| 任务 | 主机 / agent | 分支 | 状态 |
|---|---|---|---|
| PLAN02 · 锁定 Roadmap V1.0 | seven-z790-eagle / Codex | `task/PLAN02-seven-z790-eagle` | 已完成（本地） |
| PLAN01 · 项目规划与专题研究流程 | seven-z790-eagle / Codex | `task/PLAN01-seven-z790-eagle` | 已完成（本地） |

规则：开工前加一行并 push；完成后改为“已完成”；冲突时以先 push 且已开工的主机为准。

<a id="candidates"></a>

## 待评估方向

目前没有新增候选。专题中发现的新方向先在这里记录来源、建议、理由及对现有交付与验收的影响。采纳后把结论移入决策记录，涉及锁定范围时按[变更规则](06-roadmap.md#baseline)处理。

## 决策记录

| 日期 | 决策 | 原因 / 取舍 |
|---|---|---|
| 2026-12-28 | 锁定 Roadmap V1.0 的项目目标、双线策略、研究原则和 M0～M4 的阶段划分、顺序及核心交付 | 保持长期方向稳定，M5 具体专项和实现细节可随研究调整。变更锁定内容须经用户明确确认，转段前按[验收模板](07-development-workflow.md#review)核对证据 |
| 2026-12-28 | 以推理优化岗位为目标，自研引擎与真实框架实践并重 | 用最小实现理解机制，用 vLLM、SGLang 和实验检验设计。外部实验与 M0～M2 的标准库环境隔离 |
| 2026-12-28 | 里程碑与验收归 `06`，专题研究方法归 `07` | 保留 `02` 设计沿革和 S0～S11 依赖，状态只在本页更新 |
| 2026-11-14 | 先实现 mini_vllm 初版，再接 V1 | 先固定模块边界，避免一次引入太多概念 |
| 2026-12-13 | Commit message 描述统一用中文，type/scope 保持英文 | 与项目文档语言一致，同时兼容 Conventional Commits 工具 |
| 2026-11-21 | 状态单独记账，设计归 `docs/02` | 避免状态文档与设计文档重复；多主机只需同步一份状态 |
| 2026-11-21 | 直接把 `v0_1` 重命名为 `mini_vllm`，不保留旧命名 | 避免双包维护；后续直接在 `mini_vllm/` 上演进 |

原始备选项见 [02 §13](02-mini-inference-design-proposal.md)。M1 沿用标准库和无抢占方案，前缀缓存留在 M2 可选项。多层模型的具体配置留待 S9 设计。

## 变更日志

| 日期 | 主机 / agent | 变更 | 验证 |
|---|---|---|---|
| 2026-12-28 | seven-z790-eagle / Codex | PLAN02 锁定 Roadmap V1.0，补充变更确认、候选方向记录和逐项验收流程 | 7 项单测通过，文档相对链接检查通过。对比 `675e3ab`，阶段交付、任务依赖与进度均未变更 |
| 2026-12-28 | seven-z790-eagle / Codex | PLAN01 新增 04～07，明确双线实践、能力目标和阶段验收，补充 Scheduler 推演样例。引擎和 S0～S11 进度不变 | 单测 7 项通过，S1 双请求轨迹复现，文档相对链接检查通过。S2～S4 为预期行为，GPU 待测 |
| 2026-12-13 | localhost / opencode | 历史 commit message 统一改为中文；`AGENTS.md` 约定此后提交描述使用中文 | 重写前后各提交 tree 完全一致；`unittest discover` 7 passed |
| 2026-11-21 | seven-z790-eagle / opencode | S1：批量契约重构（`ScheduledRequest`、`SchedulerOutput`、`ModelRunnerOutput`、`step()` 返回列表） | 行为不变；`unittest discover` 7 passed；example 输出一致 |
| 2026-11-21 | seven-z790-eagle / opencode | S0：`v0_1/` -> `mini_vllm/`，更新导入、命令、文档路径和命名 | `unittest discover` 4 passed；example 可运行 |
| 2026-11-21 | seven-z790-eagle / opencode | 建立状态板；删除与 `docs/02` 重复的 roadmap 内容 | 文档链接检查通过；4 tests passed |
| 2026-11-14 | — | mini_vllm 初版基线 | commit `d550468`；4 tests passed |
