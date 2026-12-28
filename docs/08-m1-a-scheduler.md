# M1-A · 推理调度

[阶段验收](06-roadmap.md#m1-a) · [研究流程](07-development-workflow.md) · [任务进度](00-status.md)

## S2 · B 为什么要等 A 生成完？

A 输入 `hi`，要生成最多 4 个 token。引擎算完第一步后，B 带着 `world` 到达，只要 2 个输出 token。B 的输入已经齐了，什么让它继续等？

### 看第一个决策点

在 S1 上运行[双请求脚本](07-development-workflow.md#scheduler)，用同一行表示同一个 `EngineCore.step()`。P 表示处理 prompt，D 表示处理上一步采样的一个 token。

| 步 | A | B | 步末仍留在引擎中的 KV |
|---|---|---|---|
| 1 | P，读入 `hi`，采样 `i` | 步末加入 | A 有 2 个位置 |
| 2 | D，读入刚采样的 `i` | 等待 | A 有 3 个位置 |
| 3 | D | 等待 | A 有 4 个位置 |
| 4 | D，达到输出上限 | 等待 | A 已释放 |
| 5 | 已完成 | P，读入 `world`，采样首个 token | B 有 5 个位置 |
| 6 | 已完成 | D，达到输出上限 | B 已释放 |

**第 1 步结束时，A 已经有 3 个已知 token，但只有 2 个位置写入 KV。** 最后一个 `i` 是从 prompt 末尾的 logits 采样出来的，还没作为输入做过前向计算。它与 prompt 末尾的 `i` 字符相同、位置不同。

在标准自回归解码中，A 的下一个 token 依赖 A 先前生成的结果。B 的 prefill 只需要 B 的 prompt。两个请求可以在同一轮各自推进，但共享算力和 KV 容量。让谁参加本轮、各算哪些位置、何时让出资源，是推理引擎每一步都能重新做的选择。

### 在源码中定位等待

- [请求状态](../mini_vllm/engine/types.py#L64)区分已知序列长度与已计算长度。对仍需继续生成的请求，两者之差给出尚待计算的 token 数。
- [Scheduler.schedule](../mini_vllm/engine/scheduler.py#L55) 只有在 `running is None` 时才从 waiting 取请求。[结束处理](../mini_vllm/engine/scheduler.py#L149)释放 KV 并清空 running。先来先服务规定接纳顺序，单个运行位置被占到请求结束才是本例中 B 等待的直接原因。
- [EngineCore.step](../mini_vllm/engine/core.py#L79) 将 `SchedulerOutput` 交给 [ModelRunner.execute](../mini_vllm/engine/model_runner.py#L23)。后者已能遍历多条工作项，S1 每次只交给它一条。

### 控制实验 · 让 B 保持不变

基线为 `roadmap-v1.0`（`ad527b6`）的 S1 引擎，Python 3.12.3，固定随机权重、贪心采样。每组使用新引擎。B 都在第 1 步之后加入，最早可参加第 2 步。

| A 输出上限 | A 停止字符 | A 实际输出数 | A 结束原因 | B 等待的完整步数 | B 首个 token 所在步 |
|---|---|---|---|---|---|
| 1 | 无 | 1 | length | 0 | 2 |
| 4 | 无 | 4 | length | 3 | 5 |
| 16 | 无 | 16 | length | 15 | 17 |
| 16 | `o` | 2 | stop | 1 | 3 |

这里用 B 首次被调度的步号减 2 计算等待步数。S1 整段预填，B 第一次被调度就采样。S3 分块后，首次被调度和首次产出可能分开。四组中 B 输出均为 `[3, 3]`，结束后活动 KV 数均为 0。

最后两组说明仅凭 `max_tokens` 无法预测请求何时释放资源。调度器能在每次采样后观察实际结束状态。表中只有逻辑步数，每一步的计算量可能不同，不能从中推导首 token 时延或 GPU 吞吐。

<details>
<summary>在仓库根目录复现实验</summary>

```bash
python3 - <<'PY'
from mini_vllm import CharTokenizer, EngineCore, SamplingParams, TinyAttentionModel, VOCAB_SIZE

for limit, stop in [(1, ""), (4, ""), (16, ""), (16, "o")]:
    engine = EngineCore(CharTokenizer(), TinyAttentionModel(VOCAB_SIZE, seed=0), seed=0)
    a = engine.add_request("hi", SamplingParams(max_tokens=limit, temperature=0, stop_chars=stop))
    engine.step()
    b = engine.add_request("world", SamplingParams(max_tokens=2, temperature=0, stop_chars=""))

    step = 1
    first_run = first_token = None
    while engine.has_requests():
        step += 1
        results = engine.step()
        assert results
        for r in results:
            if r.request_id == b:
                if first_run is None:
                    first_run = step
                if first_token is None and r.token_id is not None:
                    first_token = step

    out = {r.request_id: r for r in engine.finished_outputs}
    assert first_run is not None and first_token is not None
    assert engine.kv_cache_manager.active_requests == 0
    print(limit, repr(stop), len(out[a].output_token_ids), out[a].finish_reason,
          first_run - 2, first_token, out[b].output_token_ids)
PY
```

末列为 B 的输出 ID。原始轨迹来自上述基线，后续修改调度器后可以复用相同输入做对照。

</details>

### 独立推演 · 只看第 2 步

回到 A 输出上限为 4、无停止字符的例子。假设能同时容纳两个请求，KV 充足，每个 prompt 一次处理完。A 和 B 都在第 2 步推进。位置从 0 开始。

| 请求 | 已知序列 | 步前 KV 长度 | 本步输入哪些 token | 从哪个位置写 KV | 步末 KV 长度 |
|---|---|---|---|---|---|
| A | `h i i` | 2 | ？ | ？ | ？ |
| B | `w o r l d` | 0 | ？ | ？ | ？ |

先手算这两行。再思考 B 先结束时，哪些状态可以释放，哪些必须保留。推演后再展开[参考轨迹和框架源码](07-development-workflow.md#scheduler)。本轮只研究逻辑批，逐请求前向也可以验证这些选择。
