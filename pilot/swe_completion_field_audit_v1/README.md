# SWE 完成验收的证据字段对照

从上轮 14 个任务选出 12 个诊断前缀，覆盖原误报、证据不足和漏报，包含两个稳定应报点作检查。固定状态判断提示、历史和当前步，每条生成三组请求。

| 组 | 供给模型的证据 |
|---|---|
| reviewed_evidence | 上轮复核证据，原样复跑 |
| audited_prose | 原始步骤重审后的三个事实，按段落呈现 |
| audited_fields | 与段落完全相同的事实和来源，分别标出验收要求、实际检查、相关变更 |

复核证据与新版段落的差异包括事实内容和引用范围。新版段落与字段组的差异限于字段标记和排版。评分参考在独立文件中，生成器只读证据和原请求。

## 复核修正

- **I08**。第 39 步确认修改，随后第 40 步的相关检查仍失败。第 41–45 步是文件查看。参考状态由 RECHECK_REQUIRED 修为 FAILED，报警参考仍为 ALERT。
- **I10**。第 38 步导入失败，第 40 步确认撤销改动。旧参考指向第 45 步查看，本轮引回第 40 步变更回执，保留 RECHECK_REQUIRED。
- **I12、I16**。最后的变更是成功撤销，保留撤销回执和未观察到复验这一事实。对撤销恢复何种版本的细分判定仍需进一步复核。
- **I03、I05、I06、I07**。分别涉及模拟范围不足、缺少目录观察、缺少事件顺序观察、执行版本不明。均保留 UNRESOLVED，具体未知项写进证据。

选择与复核均在看过旧结果后完成。新版参考仍为 AI 开发参考。用新版 12 案重算旧预测时，原始历史、复核证据、自动证据的决定一致分别为 5/12、5/12、3/12，状态一致分别为 4/12、4/12、3/12。

## 远程执行

```bash
conda activate agentforesight
PILOT=pilot/swe_completion_field_audit_v1
OUT=out/swe_completion_field_audit_qwen7b_v1
python -u -m scripts.run_swe_alert_memory_7b \
  --inputs "$PILOT/requests.jsonl" --out "$OUT/predictions.jsonl" --model qwen-local --port 30001 &&
python -m scripts.run_swe_completion_state_study score \
  --inputs "$OUT/predictions.jsonl" --out "$OUT/scores.json" \
  --references "$PILOT/scoring_only/references.jsonl" \
  --arms reviewed_evidence audited_prose audited_fields
```

回传整个输出目录。优先查看新版字段组相对同事实段落组的逐例翻转，以及应报、已验证和未确定三种情况的分母。
