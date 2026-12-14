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

## 远程 7B 回传

回传覆盖全部十个请求，每个输入有一条应答。严格协议下两组都是 0/5 有效。原因包括 Markdown 包裹 JSON、输出附带解释、证据字段使用字符串，以及未闭合的输出。当前回执未记录服务结束原因，因此无法确定未闭合输出是否都由 token 上限导致。

| 表示 | 严格有效 | 可识别 decision 字段 | 与 AI 参考一致的可识别决定 | ALERT 命中 |
|---|---:|---:|---:|---:|
| 原始滑窗 | 0/5 | 4/5 | 1/5 | 0/2 |
| 结构化记忆 | 0/5 | 5/5 | 2/5 | 0/2 |

后两列只用于诊断原始文本。两组在两个正例都写了 TOLERATE。原始组在首次 Modin 失败时转为提供修复步骤，没有输出决定，因此结构化组多出的一个一致来自该非报警样例。两组在 Pydantic 成功复验后仍给 TOLERATE。当前没有支持报警收益的 7B 结果，证据与错误位置也没有可评分的合规输出。

下一轮先复用同一批输入，使用有限标签约束解码稳定输出，证据与定位放到独立评测。冻结两组输入与同一标签定义，检查两个 ALERT 正例仍被宽容处理，还是由输出协议修正后有所改变。

本地审计入口：`python -m scripts.audit_swe_alert_memory_7b swe_alert_memory_pilot_v1/qwen_predictions.jsonl --out swe_alert_memory_pilot_v1/qwen_audit.json`。

约束解码复跑直接从本地 7B 权重读取，使用 4-bit NF4 和贪心解码。跑前可加 `--preflight` 核对 tokenizer、请求数和上下文预算。请使用独立 GPU 时段，避免与已加载权重的服务争用显存。

```bash
python -u -m scripts.run_swe_alert_memory_labels \
  --model-path /home/sjtu/.cache/huggingface/hub/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28
```

结果位于 `out/swe_alert_memory_labels_v2/`。同一版本内两个组使用相同提示和解码协议。与首轮相比，输出指令和解码约束均变化，本次对照用于诊断输出协议与报警判断，不能单独识别解码或提示各自的影响。
