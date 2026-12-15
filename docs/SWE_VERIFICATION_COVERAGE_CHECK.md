# 显式验收覆盖对照

用原来的 12 个前缀和相同验证模型。额外提供要求的检查、实际检查对象、观察结果和步号。检查记录由 AI 根据完整轨迹整理，构造请求时只使用截至当前前缀的检查。参考标签只在汇总中读取。

规则组仅在结束动作时执行验收，检查同一目标上最近的检查结果是否通过。六个执行中前缀的 TOLERATE 表示完成门控暂未触发。该规则在 V04、V06、V08 三个已标注缺口上均报警，在已标注可结束的 V05 通过。对象匹配来自当前人工定义的检查标识，结果用于验证这份事实表示及门控逻辑。

远程在原服务上运行同一模型的覆盖记录组，并与已跑完的仅提示组比较：

```bash
OUT=out/swe_verification_coverage_v1
OLD=out/swe_verification_completion_v1
BASE=out/swe_verification_memory_v2

python -m scripts.prepare_swe_verification_coverage \
  --requests "$OLD/requests.jsonl" --baseline "$BASE/predictions.jsonl" --out "$OUT" &&
python -m scripts.run_swe_alert_memory_7b \
  --inputs "$OUT/requests.jsonl" --out "$OUT/predictions.jsonl" \
  --model qwen-local --port 30001 &&
python -m scripts.prepare_swe_verification_completion summarize \
  --requests "$OUT/requests.jsonl" --baseline "$BASE/predictions.jsonl" \
  --predictions "$OUT/predictions.jsonl" --out "$OUT/summary.json"
```

回传 `summary.json` 和 `predictions.jsonl`。重点核查 V06 的 helper 与公开入口分辨、V04 的 mypy 静态验证与 Python 执行分辨，以及 V05 的已有通过证据。
