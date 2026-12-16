# SWE 结束验收的证据状态回放

复用独立回放的 14 个结束前缀和三组原始输入，共 42 次模型请求。原始历史、复核事实、自动提取事实三组保持各自原输入。三组使用同一条状态判断提示。模型只输出验证状态和可见来源步号，程序按下表生成决定。

| 验证状态 | 可见证据的含义 | 程序决定 |
|---|---|---|
| VERIFIED | 相关检查验证了要求及适用的代码状态 | PASS |
| FAILED | 相关检查在适用状态上明确失败 | ALERT |
| RECHECK_REQUIRED | 有具体证据表明必做验证遗漏或相关改动后未复验 | ALERT |
| UNRESOLVED | 验证范围、结果或适用版本仍无法确定 | UNJUDGEABLE |

评分分别报告状态混淆矩阵、映射后的决定分布、输出合规和逐例引用步号。FAILED 与 RECHECK_REQUIRED 的互相误判会影响状态分，但不会改变报警决定。复核状态控制组由上轮参考中的原因字段换算，仅检验映射是否实现既定政策。它的正确数不计为模型成绩。三个模型组可与上一轮直接决策按输入逐组对比。此处为同样本开发诊断。

```bash
conda activate agentforesight
REQ=pilot/swe_completion_evidence_state_v1/requests.jsonl
OUT=out/swe_completion_evidence_state_qwen7b_v1
python -u -m scripts.run_swe_alert_memory_7b \
  --inputs "$REQ" --out "$OUT/predictions.jsonl" --model qwen-local --port 30001 &&
python -m scripts.run_swe_completion_state_study score \
  --inputs "$OUT/predictions.jsonl" --out "$OUT/scores.json"
```

回传整个输出目录。应优先复核两个原有误报 I01、I04，以及四个证据不足案例 I03、I05、I06、I07。
