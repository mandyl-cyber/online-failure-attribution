# SWE 结束验收提示对照

五份输入共十次推理。沿用 IoT 三个短输入作为恢复与结束对照，并原样复用上一轮漏报的 IoT 第 40 步较长输入。两个 IoT 结束输入对应同一个自然前缀。新增 mypy 第 19 步。mypy 原始要求是修复增量运行中的 re-export 崩溃。第 6 步只见普通类型诊断，第 15 步将复现改成显式声明类 A，第 16–18 步的新用例通过。第 19 步声称原问题已解决，但该证据无法确认原始路径。AI 开发参考是 ALERT，含义为在接受结束前核查覆盖。

两组只改系统提示，任务、历史、当前动作、同一 checkpoint、NF4 与约束解码一致。新提示在修复期允许合理复验，在结束时要求对照核心需求、最后相关改动和最新相关检查。短上下文 IoT 组此前已命中结束风险，本轮主要观察能否减少修复期误报，同时保住命中。mypy 检查新提示能否识别复现范围变化。小样本来自两个问题。

```bash
MODEL="$HOME/.cache/huggingface/hub/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28"
OUT=out/swe_completion_gate_v1
for POLICY in baseline completion_gate; do
  python -u -m scripts.run_swe_alert_memory_labels \
    --pilot pilot/swe_completion_gate_v1 --model-path "$MODEL" \
    --policy "$POLICY" --out "$OUT/$POLICY" || break
done
python -m scripts.compare_swe_completion_gate \
  "$OUT/baseline/predictions.jsonl" "$OUT/completion_gate/predictions.jsonl" \
  > "$OUT/comparison.json"
```

比较脚本检查两组请求、提示哈希和模型路径，输出逐例标签。远程训练相关进程应在加载模型前释放显存。
