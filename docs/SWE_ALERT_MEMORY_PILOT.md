# 自然前缀的报警记忆对照

本地完成了三个任务的五个自然前缀。两个 ALERT 卡点分别是 B20 第 33 步的重复语法阻塞，以及 L04 第 40 步在自己的检查仍失败时提出结束。L04 列表字段的契约存在分歧，因此该标签针对未解决的验收分歧和结束动作。B20 第 11 步首次出现语法异常作为 TOLERATE；L04 另一条运行和 B13 各取一个局部验证成功前缀作为 PASS。

用工作区 Qwen tokenizer 计量。两组历史上限 704 tokens，当前窗口共享且上限 320 tokens，任务描述一致。滑窗取原始记录尾部；结构化组用确定性规则保留来源步、动作摘要、异常与退出码。两组使用同一个 CPU 规则 verifier：连续三次失败，或未解除失败时提出结束，触发 ALERT。一次或两次失败继续观察，成功退出重置失败串。上述规则不能判断测试是否满足任务要求。

| 表示 | 判断与 AI 参考一致 | ALERT 命中 | 非 ALERT 样例误报 | 参考证据覆盖率 |
|---|---:|---:|---:|---:|
| 原始滑窗 | 3/5 | 0/2 | 0/3 | 0.64 |
| 结构化记忆 | 5/5 | 2/2 | 0/3 | 0.82 |

此结果是同预算下的工程对照。结构化组把规则需要的老退出码保留在预算内，原始组被长输出挤出。样例经过定向选取，两个 B20 前缀相关，规则也直接使用结构化组保留的字段。两次 ALERT 命中发生于预选前缀，无法估计完整轨迹的首次报警时间或定位准确率；定位字段留空。AI 参考来自回顾审查。

`python -m scripts.run_swe_alert_memory_pilot` 可复现。产物在 `out/swe_alert_memory_pilot_v1/`，标签仅存放于 `scoring_only/references.jsonl`。工作区存在 tokenizer 和 adapter，未发现可运行的 7B 基础权重，本轮执行的 verifier 是上述固定规则。7B 对照应直接复用这十份输入，并以相同模型、提示和解码参数运行两个组。

Git 中的 `pilot/swe_alert_memory_pilot_v1/` 提供冻结输入、AI 参考和规则结果。远程在已启动本地 Qwen 服务的环境中运行：

```bash
python -m scripts.run_swe_alert_memory_7b --model qwen-local --port 30001
```

推理回执写入 `out/swe_alert_memory_pilot_v1/qwen_predictions.jsonl`。
