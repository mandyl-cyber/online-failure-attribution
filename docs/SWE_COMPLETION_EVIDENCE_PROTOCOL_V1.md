# 结束验收证据三组对照

从未进入此前候选池的任务中取样，并补充具有明确结束动作的自然运行。四个结束前缀用于配对试点。每个前缀使用相同任务说明、最低验收条件、最近历史和当前结束动作。人工核对组与自动提取组额外提供同一格式的验收记录，包含验证范围、观察结果和来源步。只有评分端使用参考决定。

| 前缀 | 参考决定 | 人工核对事实门控 | 自动提取事实门控 |
| --- | --- | --- | --- |
| T01 Decimal 分组 | PASS | PASS | UNJUDGEABLE |
| T07 布尔索引写 HDF5 | PASS | PASS | UNJUDGEABLE |
| T08 纳秒解析 | UNJUDGEABLE | UNJUDGEABLE | UNJUDGEABLE |
| T09 axis=1 弃用警告 | ALERT | ALERT | UNJUDGEABLE |

同一门控用人工核对的事实匹配 4/4，用自动提取的事实匹配 1/4。该差距反映当前提取条件在这批任务上的覆盖。人工组由 AI 复核，样本是开发对照。两组的回放请求与原始历史组一起打包，供同一 Qwen verifier 推理。两种额外证据共用 300 token 上限，三组共享 900 token 的最近历史上限。

```bash
PILOT=pilot/swe_completion_evidence_protocol_v1
OUT=out/swe_completion_protocol_v1
python -m scripts.run_swe_alert_memory_7b \
  --inputs "$PILOT/requests.jsonl" --out "$OUT/predictions.jsonl" \
  --model qwen-local --port 30001 &&
python -m scripts.score_swe_nested_result_replay \
  --predictions "$OUT/predictions.jsonl" --references "$PILOT/references.jsonl" \
  --arms raw_history reviewed_evidence automatic_evidence --out "$OUT/scores.json"
```
