# SWE 结束验收提示对照

沿用已完成的事实平铺输入和模型。每个有结束动作的会话选结束步和前一前缀，共 12 条。新组只增加验收核对提示，比较任务要求、实际验证对象和观察到的结果。结束前继续使用普通进展与恢复规则。V04、V06、V08 有结束缺口参考，V05 有结束通过参考。其余没有冻结参考的前缀只做案例分析。

在远程启动原 7B 服务后执行：

```bash
OUT=out/swe_verification_completion_v1
BASE=out/swe_verification_memory_v2

python -m scripts.prepare_swe_verification_completion prepare \
  --requests "$BASE/requests.jsonl" --out "$OUT/requests.jsonl" &&
python -m scripts.run_swe_alert_memory_7b \
  --inputs "$OUT/requests.jsonl" --out "$OUT/predictions.jsonl" \
  --model qwen-local --port 30001 &&
python -m scripts.prepare_swe_verification_completion summarize \
  --requests "$OUT/requests.jsonl" --baseline "$BASE/predictions.jsonl" \
  --predictions "$OUT/predictions.jsonl" --out "$OUT/summary.json"
```

回传 `summary.json` 和 `predictions.jsonl`。优先检查 V04 和 V06 的结束报警是否有直接证据，以及两例的前一前缀是否仍允许继续。V08 的结束缺口与已有阻塞关联，单独核对结束判断。
