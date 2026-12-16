# 结束验收的证据缺失与暂缓判断

复用上一轮 14 个已查看结束前缀和远程返回的自动证据请求。四组共 56 次请求，固定模型、任务、历史、当前步和引用范围。

| 组 | 提取器未识别时的文字 | 判断提示 |
|---|---|---|
| automatic_control | 原版 | 原版 |
| recognition_unknown | 明确这是提取器覆盖局限，验收状态未知 | 原版 |
| evidence_first | 原版 | 先核对要求、观察、代码版本，再决定是否暂缓 |
| both | 明示未知 | 先核对证据 |

措辞变更只影响 I04 和 I17。I04 用于检查误报是否消失，I17 用于检查原有报警是否丢失。其余 12 条在同一提示条件下完全相同，可用于发现复跑波动。判断提示的核心观察项是四个证据不足案例能否转为 UNJUDGEABLE，并检查已验证误报及应报漏报是否上升。使用同一批 AI 参考，结果作为开发诊断。

```bash
conda activate agentforesight
QWEN7B_DIR=/home/sjtu/.cache/huggingface/hub/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28
REQ=pilot/swe_completion_uncertainty_v1/requests.jsonl
OUT=out/swe_completion_uncertainty_qwen7b_v1
python -u -m scripts.run_swe_alert_memory_7b \
  --inputs "$REQ" --out "$OUT/predictions.jsonl" --model qwen-local --port 30001 &&
python -m scripts.score_swe_completion_independent \
  --requests "$REQ" --predictions "$OUT/predictions.jsonl" \
  --arms automatic_control recognition_unknown evidence_first both \
  --tokenizer "$QWEN7B_DIR/tokenizer.json" --out "$OUT/scores.json"
```

回传完整输出目录。实验预生成请求保存在仓库内。
