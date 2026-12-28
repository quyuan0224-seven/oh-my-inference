# 开发与专题研究流程

[长期原则](04-project-vision.md) · [能力标准](05-capability-map.md) · [验收范围](06-roadmap.md) · [首个专题](#scheduler)

一个专题回答一个能检验的问题。先独立推演，再看 vLLM 和 SGLang，最后让实验决定保留哪些设计。跨主机接续工作时，先按 [AGENTS.md](../AGENTS.md) 同步并查看[任务状态](00-status.md)。

## 八步研究法

| 步骤 | 关键动作 | 留下的证据 |
|---|---|---|
| 1 问题定义 | 选一个具体输入、约束与使用场景，写清希望改善和不能破坏的行为 | 可复现样例、基线和成功条件 |
| 2 基础原理 | 画执行流，推导状态变化、数据形状、计算量或资源上界 | 可手算的预测和反例 |
| 3 自主设计 | 先独立提出最小解法和另一个可行选择，标明尚不确定的地方 | 初稿、状态归属、接口和预期代价 |
| 4 源码对照 | 固定 vLLM、SGLang 版本，沿相同请求找到入口、关键字段、条件和回收路径 | 两边的源码链接，静态推断与实测分开 |
| 5 设计取舍 | 在相同约束下比较自己的方案和两个框架，说明采纳、舍弃及理由 | 选定方案、改变判断的条件、遗留问题 |
| 6 实现与验证 | 从能区分两种行为的测试入手，拆小实现，检查契约和边界 | 代码、回归测试、正确性参考和运行记录 |
| 7 性能实验 | 先定位瓶颈，再改一个因素，检查受益与退化负载 | 可回放数据、时间线、前后对照、波动与失败轮 |
| 8 技术与面试复盘 | 不看实现重画流程，解释一次误判、一个取舍、一个适用边界 | 一张结果图、一个复现入口、一段可独立讲述的结论 |

原理研究、设计决策、工程实现、实验报告可以放在同一个专题记录中，用链接指向已有代码、测试和数据。没有设备或未完成的实验写清缺口。项目级决策和当前进度归入 [00](00-status.md)，避免多份记录各自更新。

## 人与 AI 如何分工

- **自主推演**。项目作者先给出自己的状态图、伪代码或选择依据。AI 可准备问题、输入、计算题和反例，给已有方案做审查。学习阶段优先保留独立思考的机会。
- **对照与实现**。AI 协助查证源码、解释机制、指出遗漏和设计实验。编码分工随专题约定。无论谁写代码，作者都应能独立解释关键分支并重现结果。
- **复盘**。AI 从正确性、瓶颈归因和适用范围追问。重点记录哪些观察改变了原来的判断，以及仍缺哪些证据。

## 复用这个记录模板

```markdown
# 专题名与对应的 S / M 编号

## 原理研究
- 问题、最小输入、资源约束、成功条件
- 当前行为、独立预测、计算或状态推导、反例

## 设计决策
- 自己的初稿与备选方案
- vLLM 和 SGLang 各自的版本、入口、关键分支、约束与证据
- 采用哪个方案，为什么，什么结果会推翻这个决定

## 工程实现
- 变更范围、契约、不变量、测试、提交与复现命令
- 已验证行为、失败或未覆盖的边界

## 实验报告与复盘
- 环境与负载、测量端点、对照变量、原始记录和复测方法
- 收益、代价、退化场景、未验证项
- 独立讲解时如何回答“还有什么解释”和“换一个负载会怎样”
```

<a id="review"></a>

## 里程碑验收模板

按[路线图](06-roadmap.md#baseline)逐项核对。在[状态页](00-status.md)的决策记录写明转段结论和依据，详细证据可直接链接到专题记录。

```markdown
### 里程碑编号、路线图版本与验收日期

| 交付项 | 路线 | 实际结果 | 证据位置 | 结论与缺口 |
|---|---|---|---|---|
| 对应验收要求 | 自研或真实框架 | 观察到了什么 | 提交、测试或原始测量 | 通过、未通过或待验证，说明原因 |

- 是否进入下一阶段、理由及未完成项的处理办法
- 新发现的候选方向、预期价值与影响范围
```

两条路线可分行填写。例如，S2 的中途加入测试即使通过，也只证明自研调度行为。真实模型的请求时间线需另列证据。候选方向登记到[待评估方向](00-status.md#candidates)，避免直接扩大本轮交付。

## 怎样做公平的性能实验

1. **固定环境**。记录硬件、驱动、框架版本、镜像、后端、并行度、权重和 tokenizer 修订、dtype、显存限额。AGX Thor 另记功耗模式、频率与温度。不同平台独立建基线。
2. **冻结输入**。保存请求 ID、输入 token、到达时间、停止条件、目标和实际输出长度。分别测单请求、纯短、纯长、混合和突发流量。共享前缀时分开冷暖缓存。
3. **先查正确性**。按请求核对输入、生成结果、完成原因与 KV 状态。贪心输出出现差异时，从首个分歧位置检查精度和采样。不能用漏算、提前结束或丢弃慢请求换取吞吐。
4. **再定位原因**。先看请求端时间和服务端排队，再用 Nsight Systems 或同类工具查看 CPU 准备、同步、传输与 GPU 执行。确认热点后用 Nsight Compute 或同类工具验证计算和访存假设。
5. **做同条件对照**。先在一个框架内比较默认值、已有调参方案与代码改动，再在另一框架核对趋势。参数同名也要确认语义。预热和测量分开，配对重复并轮换顺序，保留异常轮、原始结果与运行命令。
6. **说明净效果**。分别报告长短请求的样本量、P50、P95、样本充分时的 P99、显存、完成数和失败数。公布重复测量波动，标记收益消失的场景。微基准和端到端结果单列。

| 指标 | 默认测量端点 |
|---|---|
| TTFT | 客户端发出请求到收到首个有效输出 token，包含排队与传输 |
| ITL | 相邻输出 token 到达时间差。若流式接口合并多个 token，只能报块间隔或另取服务端逐 token 事件 |
| TPOT | 每个请求计算 `(末 token 时间 − 首 token 时间) / (实际输出数 − 1)`，不足两个 token 的请求单列 |
| 输出吞吐 | 固定统计窗口内实际交付的输出 token 数除以窗口时长 |
| 有效吞吐 | 同一预设时延与错误约束下每秒完成的达标请求数。同时报告超时、拒绝、失败、未完成和重算 |

<a id="scheduler"></a>
## 首个专题 · 从串行调度到 Continuous Batching

**问题**　A 正在解码时 B 到达。什么条件下可以让 B 提早获得首个 token，同时让 A 持续生成？先做 [M1-A](06-roadmap.md#m1-a) 的 S2 推演，分块与预算分别留到 S3、S4。

先用[串行等待实验](08-m1-a-scheduler.md)观察 B 为什么等待，再回到这里核对轨迹和框架实现。

### 先独立推演

1. A 的 prompt 是 `hi`，生成 4 个 token。A 完成第一步后加入 B，prompt 为 `world`，生成 2 个 token。用 greedy，关闭停止字符。画出每一步的 waiting、running、计算位置、采样位置和各请求 KV 长度。
2. 如果同一步允许推进两个请求，哪一层决定计算哪些 token？哪一层负责释放 B 的 KV？B 提前结束会不会影响 A？如果只有一个槽位呢？
3. 如果 B 的 prompt 变长，首 token 等待时间和 A 的 token 间隔可能怎样变化？分别预测整段预填、分块预填和有预算的情况。

### 复现现有行为

在仓库根目录运行。外层每调用一次 `step()` 只增加一次步号。每条结果包含请求 ID、阶段、累计计算量、采样 ID 和结束标志。末列为本步结束后的总缓存 token 数。

```bash
python3 - <<'PY'
from mini_vllm import CharTokenizer, EngineCore, SamplingParams, TinyAttentionModel, VOCAB_SIZE

engine = EngineCore(CharTokenizer(), TinyAttentionModel(VOCAB_SIZE, seed=0), seed=0)
engine.add_request("hi", SamplingParams(max_tokens=4, temperature=0, stop_chars=""))
step = 0
while engine.has_requests():
    step += 1
    batch = engine.step()
    assert batch, "pending requests made no progress"
    print(step, [(r.request_id, r.phase, r.num_computed_tokens, r.token_id, r.finished)
                 for r in batch], engine.kv_cache_manager.cached_tokens)
    if step == 1:
        engine.add_request("world", SamplingParams(max_tokens=2, temperature=0, stop_chars=""))
print({o.request_id: o.output_token_ids for o in engine.finished_outputs})
assert engine.kv_cache_manager.active_requests == 0
PY
```

<details>
<summary>推演后展开，核对 S1 实测与后续验收样例</summary>

S1 基线为 `70c20cb`，Python 3.12.3。A 输出 `[8, 14, 14, 14]`，B 输出 `[3, 3]`。两请求结束后活动 KV 数归零。P 表示 prefill，D 表示 decode，后面的数字是本步计算的 token 数。同一格内的多个请求属于同一步。

| 状态 | 第 1 步 | 第 2 步 | 第 3 步 | 第 4 步 | 第 5 步 | 第 6 步 |
|---|---|---|---|---|---|---|
| S1 串行实测 | A P2 | A D1 | A D1 | A D1 完 | B P5 | B D1 完 |
| S2 双槽位、整段预填，预期 | A P2 | A D1 + B P5 | A D1 + B D1 完 | A D1 完 | — | — |
| S3 双槽位、分块上限 2，预期 | A P2 | A D1 + B P2 | A D1 + B P2 | A D1 完 + B P1 | B D1 完 | — |
| S4 双槽位、每步预算 4，预期 | A P2 | A D1 + B P3 | A D1 + B P2 | A D1 完 + B D1 完 | — | — |

S2～S4 均为待验证的设计样例，按请求 ID 比对串行结果。S2 中 B 先结束后仅 A 的 KV 存活。S3 中 B 在第 2、3 步只写 KV，`needs_logits=False`，第 4 步才产出首个 token。S4 示例单独设置分块上限为至少 3，假定 running 优先、尽量用满可用预算，B 在第 3 步产出首个 token。

回到本地源码核对推演。从 [EngineCore.step](../mini_vllm/engine/core.py#L79) 进入 [Scheduler.schedule](../mini_vllm/engine/scheduler.py#L55)，观察 B 何时出队。检查 [ModelRunner.execute](../mini_vllm/engine/model_runner.py#L23) 按请求产生的结果，再跟到 [update_from_output](../mini_vllm/engine/scheduler.py#L99) 确认何时释放 KV。思考哪些操作依赖单个 running 请求，哪些可以直接复用。

</details>

<details>
<summary>推演后展开，比较 vLLM 与 SGLang 的设计选择</summary>

以下为静态源码阅读，选取 vLLM `v0.33.0` 和 SGLang `v1.0.1`。实际运行需另记版本、配置与命中的分支。先读前两行。其余入口供后续专题复用。

| 问题 | vLLM | SGLang | 值得验证的取舍 |
|---|---|---|---|
| 谁能加入这一批 | [schedule](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/v1/core/sched/scheduler.py#L699-L722) 表达已计算进度与目标 token 数。[运行请求](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/v1/core/sched/scheduler.py#L795) 和[等待请求](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/v1/core/sched/scheduler.py#L1050) 受预算与状态约束 | [get_next_batch_to_run](https://github.com/sgl-project/sglang/blob/v1.0.1/python/sglang/srt/managers/scheduler.py#L5003-L5148) 组织 prefill 和 running batch。[混批分支](https://github.com/sgl-project/sglang/blob/v1.0.1/python/sglang/srt/managers/scheduler.py#L5774-L5795) 检查配置、批特性和 KV 余量 | 用统一的 token 进度表示工作量，还是显式维护不同阶段的批？哪些约束更容易表达？ |
| 如何交给模型 | [SchedulerOutput](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/v1/core/sched/output.py#L232-L247) 区分新请求与缓存请求。[prepare_inputs](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/v1/worker/gpu/model_runner.py#L1460-L1470) 构造累计偏移 | [ScheduleBatch](https://github.com/sgl-project/sglang/blob/v1.0.1/python/sglang/srt/managers/schedule_batch.py#L956) 准备执行输入。[ForwardBatch](https://github.com/sgl-project/sglang/blob/v1.0.1/python/sglang/srt/model_executor/forward_batch_info.py#L512-L529) 带有请求索引、序列长度与写入位置 | 哪些元数据应由 runner 生成？怎样在重排后还原请求和采样位置？ |
| 共享前缀如何查找 | [get_computed_blocks](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/v1/core/kv_cache_manager.py#L266-L307) 按块哈希查找完整缓存块，[BlockPool](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/v1/core/block_pool.py#L792-L827) 管理引用 | [RadixCache](https://github.com/sgl-project/sglang/blob/v1.0.1/python/sglang/srt/mem_cache/radix_cache.py#L450-L502) 查找受页对齐约束的最长前缀，[锁引用](https://github.com/sgl-project/sglang/blob/v1.0.1/python/sglang/srt/mem_cache/radix_cache.py#L642-L705) 影响淘汰 | 分叉位置和重复率怎样影响命中长度与索引维护开销？ |
| KV 不足时谁让出资源 | [抢占路径](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/v1/core/sched/scheduler.py#L912-L979) 可以撤销已安排工作并归还预算 | [update_running_batch](https://github.com/sgl-project/sglang/blob/v1.0.1/python/sglang/srt/managers/scheduler.py#L5978-L6047) 检查 decode 内存，必要时撤回请求 | 在 M2 比较重算量、请求等待和最终完成数。M1 分配失败仍显式报错 |

</details>

### 带到真实框架中验证

外部实验可从 128 和 2048 个输入 token、目标输出 128 个 token 的两类请求起步，按模型和显存调整后固定。先重放已有请求解码期间到达长请求的情况，再扫低负载、接近饱和和突发流量。对照同一框架内的默认值与单项改动，先分别看长短请求的 TTFT 和 ITL，再看有效吞吐及峰值显存。

自研示例只能验证调度行为。步数减少可能伴随单步变慢，实际延迟要从客户端和设备时间线判断。当前没有这组 GPU 实验的实测结论。
