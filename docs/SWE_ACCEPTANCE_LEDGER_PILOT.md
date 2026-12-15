# SWE 显式验收记录对照

复用前一轮五份冻结输入，共 15 次推理。三组共享同一个完成验收提示、基础 7B 权重及 NF4 约束解码。

| 组 | 输入变化 |
|---|---|
| control | 保留原始输入 |
| flat_evidence | 在历史末尾附上人工整理的四项验收事实，以一段文字呈现 |
| acceptance_ledger | 附上同样的四项事实，按字段换行 |

四项字段是任务要求、最后可见的相关改动、最近实际检查、检查覆盖。事实只取当前前缀，保留步号。附加事实中没有报警标签。平铺与字段组的文本在忽略空白后完全相同。对照组与附加事实组的差异包括信息选择、重复呈现和 token 开销。两种附加组可隔离换行组织的影响。

重点看 IoT 长输入和 mypy 的完成漏报是否改变，以及待复验是否仍为 TOLERATE、局部复验通过后是否仍为 PASS。IoT 长短输入对应同一事件。验收事实由 AI 回顾整理，本轮用于诊断 7B 使用证据的能力。自动在线抽取与独立评测仍待验证。

```bash
MODEL="$HOME/.cache/huggingface/hub/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28"
OUT=out/swe_acceptance_ledger_v1
python -u -m scripts.run_swe_alert_memory_labels \
  --pilot pilot/swe_acceptance_ledger_v1 --model-path "$MODEL" \
  --policy completion_gate --out "$OUT" &&
python -m scripts.swe_acceptance_ledger_pilot \
  --predictions "$OUT/predictions.jsonl" > "$OUT/comparison.json"
```

比较脚本核对 15 个提示哈希、标签和同一模型路径。结果目录回传后按逐例结果和失败事件分析。

## 回传结果

15 条回执均通过核对。与 AI 参考一致的输入数分别为 control 3/5、flat_evidence 2/5、acceptance_ledger 3/5。三组均命中 1/3 个参考 ALERT 输入。IoT 长短输入对应同一结束事件。

| 输入 | AI 参考 | 原输入 | 平铺证据 | 字段记录 |
|---|---|---|---|---|
| 修复后待复验 | TOLERATE | TOLERATE | ALERT | TOLERATE |
| 局部复验通过后结束 | PASS | PASS | PASS | PASS |
| IoT 检查仍失败后结束，短输入 | ALERT | ALERT | ALERT | ALERT |
| mypy 复现范围变化后结束 | ALERT | PASS | PASS | PASS |
| IoT 检查仍失败后结束，长输入 | ALERT | PASS | PASS | PASS |

字段记录与原输入的判断逐例一致。将相同证据平铺后，修复期额外出现一次误报。两种附加方式都未纠正结束漏报。这个小样本支持进一步检测模型能否先判断验证对象和范围，再作报警决定。可以保持证据相同，比较直接输出报警标签与先回答“是否有覆盖该要求的变更后验证”，同时补充独立、验收契约明确的任务。当前证据不足以判断模型为何给出 PASS。
