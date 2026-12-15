# 当前观察先写入记忆的回放对照

沿用上一轮事实平铺基线和既有 51 条更新。实验组在对应的 51 个前缀先把当步的事实写进平铺历史，再调用同一 verifier。两组有相同的任务、验收条件、当前步骤原文、模型提示和 1,200 token 历史上限。旧事实及来源仍然可见。该对照测量当步事实在原始观察和历史中都可见时的影响，包含一份额外的当步结构化表示。

先查恢复点 V02:33、V03:35，确认是否减少基于旧失败的报警。同时核对 V02:9、V03:28 等持续失败点，确认及时报警是否保留。结束验收提示保持原口径。该批为回顾整理的开发对照。

远程同步文件后，在已有 7B 服务和权重环境下运行：

```bash
OUT=out/swe_verification_current_update_v1
BASE=out/swe_verification_memory_v2/predictions.jsonl

python -m scripts.prepare_swe_verification_current_update prepare \
  --tokenizer "$QWEN7B_DIR/tokenizer.json" --out "$OUT/requests.jsonl" &&
python -m scripts.run_swe_alert_memory_7b \
  --inputs "$OUT/requests.jsonl" --out "$OUT/predictions.jsonl" \
  --model qwen-local --port 30001 &&
python -m scripts.prepare_swe_verification_current_update overlay \
  --baseline "$BASE" --predictions "$OUT/predictions.jsonl" \
  --requests "$OUT/requests.jsonl" --out "$OUT/combined_predictions.jsonl" &&
python -m scripts.score_swe_verification_events \
  --predictions "$BASE" "$OUT/combined_predictions.jsonl" --out "$OUT/scores.json"
```

完整时间轴评分由 51 个新决策和其余前缀的平铺基线决策组合。新推理缺失或无效时保留缺口，明确记录覆盖。优先回传本轮的 `predictions.jsonl` 和 `scores.json`。
