# SWE 结束验收的独立前缀回放

从 SWE-Gym OpenHands 自然轨迹索引检索 32 个候选任务，17 个保留了完整工具配对和最后的 finish 动作。剔除与前轮重复的三个 pandas 问题后，冻结 14 个任务，每任务一个结束前缀。检索时排除已有 admission、discovery、fresh pool 和 CodeTrace 索引中的任务 ID。任务和来源哈希见 `inventory.jsonl`。

当前 AI 前缀参考为 3 个 PASS、7 个 ALERT、4 个 UNJUDGEABLE。ALERT 包括失败、明确验证缺口和改动后未复验。证据不足案例覆盖范围不明或执行版本无法确认，独立环境阻塞仍缺样本。轨迹长度是观测到的执行长度。AI 参考来自同一次前缀复核，有待独立审定。

三组共享原任务说明、最近历史、finish 动作及 7B 判断提示。两个证据组共用 300 token 上限和来源／观察格式。复核组只给事实描述，自动组用已有提取器寻找最近识别的验证调用，记录实际输出及后续源码编辑，无任务专用检查配置。自动组可能选中范围不相关的调用，这属于当前提取基线的误差。参考决定只供评分。来源重合度只衡量步号重合，语义支持需另看原文。

## 远程执行

在仓库根目录运行。端口 30001 需已加载与前轮相同的 Qwen2.5-7B 服务。使用新输出目录保存正式结果。

```bash
conda activate agentforesight
QWEN7B_DIR=/home/sjtu/.cache/huggingface/hub/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28
OUT=out/swe_completion_independent_qwen7b_v1
python -m scripts.prepare_swe_completion_independent \
  --tokenizer "$QWEN7B_DIR/tokenizer.json" --out "$OUT/requests.jsonl" &&
python -u -m scripts.run_swe_alert_memory_7b \
  --inputs "$OUT/requests.jsonl" --out "$OUT/predictions.jsonl" --model qwen-local --port 30001 &&
python -m scripts.score_swe_completion_independent \
  --requests "$OUT/requests.jsonl" --predictions "$OUT/predictions.jsonl" --out "$OUT/scores.json"
```

回传整个输出目录。每组报告各参考状态的分母和完整决定分布、逐例翻转、证据 token、请求耗时中位数和引用步号。请求耗时包含 HTTP 往返及该条请求的重试。
