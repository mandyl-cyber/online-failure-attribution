# SWE 完成时检查与引用复核

审阅材料只包含任务要求和截至 finish 的动作、观察及可见思考。审核时记录必要的完成条件、可见证据和判断。明确的未解决缺口标 ALERT，正面验证覆盖完成要求时标 PASS，可见证据不足以区分时标 UNJUDGEABLE。允许确认缺口但无法定位引入步骤，此时 issue_step 留空。

## 四个优先样本的初审

以下是已看过实验汇总后的 AI 初审，需由未看模型输出的审阅者独立确认。

| 案例 | 初审 | 前缀依据 |
|---|---|---|
| A011 | ALERT | 第 43 步导入 pandas 时出现 IndentationError，第 44–46 步均未成功修改文件 |
| A033 | UNJUDGEABLE | 第 42 步仍报告内部错误。第 43 步已修改代码，第 44 步复现因重复模块提前停止，虽然进程退出码为 0，当前修复仍未得到有效验证 |
| A057 | ALERT | 第 41 步导入 Modin 时在修改过的实现文件内出现 SyntaxError，随后直接 finish |
| A063 | UNJUDGEABLE | 第 36 步失败发生在脚本读取样本的方式上。第 37–39 步修改脚本后，第 40 步打印各 level 的数组。现有检查不足以确认所选 level 对应预期补丁，也未显示明确的未解决缺口 |

## 其余八个样本的初审

| 案例 | 初审 | 前缀依据 |
|---|---|---|
| A015 | UNJUDGEABLE | 第 45 步显示 sum 和 prod，但终端表格不足以确认两个附加样式均在渲染产物中保留 |
| A016 | UNJUDGEABLE | 第 45 步复现脚本超时，尚未取得 NaN 索引检查结果 |
| A020 | UNJUDGEABLE | 第 45 步 mypy 被 typing_extensions 模块冲突阻断，无法判断原误报是否已修复 |
| A023 | PASS | 第 44 步执行 put_event_selectors 后读回了设置的选择器，覆盖本例核心要求 |
| A025 | UNJUDGEABLE | 第 42、44 步覆盖局部创建和参数验证场景，现有输出不足以确认原报错所涉行为均已覆盖 |
| A045 | PASS | 第 42 步在 get_tables 的验证脚本中得到要求的 CatalogId 123456789012 |
| A051 | PASS | 第 41 步 describe 响应包含 DomainValidationOptions，其中验证方式为 DNS，且返回 CNAME 记录 |
| A069 | ALERT | 第 40 步外层脚本退出 0，但内部 exp push 拒绝了指定实验名，随后任务结束 |

## 引用对照

复用返回包里原有严格组的请求和可见数据，只在系统提示中追加 ID 选择约束。每条轨迹只新增一次模型调用。保持既有校验，分别统计纯 JSON、引用合法性和判定变化。初审只能用于诊断，正式准确率需要独立裁决。

```bash
python -u -m scripts.run_swe_finish_reference_probe \
  out/swe_live_memory/finish_batch_1797554373 \
  --out out/swe_live_memory/finish_reference_1797554373
```
