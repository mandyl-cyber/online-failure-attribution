# SWE 事件级报警对照

36 个连续前缀各做三份输入，共 108 个请求。原始滑窗与结构化事实卡共享 704 个历史 tokens 和 320 个当前步 tokens。关键证据组用复核者选定的历史步骤作为诊断上限，每个前缀只保留已经发生的步骤。关键证据组使用相同事实卡渲染和共享的当前步，历史不受 704 token 上限限制。它用于检查证据选择，不能作为可直接部署的检索策略。

本地三组均使用同一固定规则，一串至少三次失败，或在仍有失败记录时结束，会触发报警。成功退出重置该失败串。规则目前基于退出码，测试范围、代码版本和失败关联仍需 Verifier 判断。

| 输入 | Modin 初次报警 | 相对 14／31 步的窗口内延迟 | IoT 结束步 40 | IoT 恢复片段误报 |
|---|---:|---|---|---|
| 原始滑窗 | 无 | 漏报／漏报 | 漏报 | 无 |
| 结构化记忆 | 33 | 19 步／2 步 | 命中，38 和 39 也有报警 | 有，始于 28 |
| 关键证据 | 26 | 12 步／0 步 | 命中，39 也有报警 | 无 |

第 31 步的 0 延迟按首个窗口内报警前缀计算。关键证据组第 26–30 步已有报警，须与 0 延迟同时报告。IoT 在终止前另有接口回归证据，早期报警列入待归因事件。Modin 的两个时间口径用于敏感性分析。同一风险反复报警不增加事件命中数。

测试说明了三个输入可以进入同一事件评分链，也暴露出规则会把不同检查的失败串成一件事。结构化组保留更多老失败时，恢复片段更容易误报。这一结果只来自两个任务和三个片段。规则回执有证据步，7B 本轮只输出动作决定，证据引用和问题定位留待独立实验。

```bash
python -u -m scripts.run_swe_alert_memory_labels \
  --pilot pilot/swe_alert_timing_eval_v1 \
  --model-path /home/sjtu/.cache/huggingface/hub/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28 \
  --out out/swe_alert_timing_qwen_v1
python -m scripts.swe_alert_timing_experiment \
  --predictions out/swe_alert_timing_qwen_v1/predictions.jsonl \
  --out out/swe_alert_timing_qwen_v1
```

远程评分验证 108 条提示哈希并写出 `qwen_event_scores.json`。共享 runner 生成的 `scores.json` 是逐前缀参考一致性，事件结论以 `qwen_event_scores.json` 为准。两种报警时机政策和分组保留在评分脚本中，模型输入仅含任务和历史。
