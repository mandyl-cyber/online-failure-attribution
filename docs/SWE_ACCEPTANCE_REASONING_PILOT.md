# 验证覆盖与报警的两步对照

复用上一轮字段组的五份原输入。直接组按原提示输出报警标签。两步组先对同一输入输出覆盖标签，再把该标签附回原输入，让同一个 Verifier 决定是否报警。两组使用同一权重、NF4 和贪心约束解码。两步组增加一次推理和一条覆盖判断指令，比较的是这个流程的整体效果。

| 覆盖标签 | 含义 |
|---|---|
| COVERED | 最后相关改动之后有结果支持核心要求 |
| FAILED | 相关检查显示仍未解决的失败，后续没有修改受检行为 |
| NOT_ESTABLISHED | 缺少相关复验、测试覆盖的是另一条路径，或范围不明确 |

IoT 列表契约仍有歧义，失败结束的两个输入允许 FAILED 或 NOT_ESTABLISHED 作为覆盖参考，报警参考保持原样。mypy 覆盖参考为 NOT_ESTABLISHED。首要分析是两例结束漏报是否纠正、待复验是否仍为 TOLERATE，以及错误发生在覆盖判断还是之后的报警判断。运行时仅使用模型的覆盖预测。五份输入来自两个任务，IoT 长短输入共享结束事件。

```bash
MODEL="$HOME/.cache/huggingface/hub/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28"
OUT=out/swe_acceptance_reasoning_v1
python -u -m scripts.run_swe_alert_memory_labels \
  --pilot pilot/swe_acceptance_reasoning_v1 --model-path "$MODEL" \
  --policy completion_gate --out "$OUT/direct" &&
python -u -m scripts.run_swe_alert_memory_labels \
  --pilot pilot/swe_acceptance_reasoning_v1 --model-path "$MODEL" \
  --policy completion_gate --two-step --out "$OUT/two_step" &&
python -m scripts.swe_acceptance_reasoning_pilot --compare \
  "$OUT/direct/predictions.jsonl" "$OUT/two_step/predictions.jsonl" > "$OUT/comparison.json"
```

远程需执行 5 次直接推理和 10 次两步推理。保留原回执和比较结果。本地 tokenizer 预检用于确认两个阶段的标签和提示均符合上下文边界。
