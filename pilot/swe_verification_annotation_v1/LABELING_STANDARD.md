# SWE 前缀验证和报警标注 v0.1

## 输入与顺序

查看任务说明和当前 cutoff 及以前的动作、观察与可见 thought。thought 可说明 agent 的假设，实际结果以工具观察为依据。未来步骤、最终任务成败、其他标注和模型预测不进入首轮标注。每条只评价当前已知情况。看到最后一条记录不能推断 agent 主动结束，只有真实 finish 才触发完成验收条件。

## 每个前缀交付

| 字段 | 标准 |
|---|---|
| `requirement` | 可核对的目标条件。保留目标对象、条件和明确约束。 |
| `check_step` | 最相关实际运行或探针的步骤。没有检查填 null。 |
| `last_relevant_change_step` | 最后确认与该要求相关的改动。只看成功回执，文件查看或失败修改均不填。 |
| `check_scope` | required、prerequisite、partial 或 unknown。模块导入和测试脚本准备是前置条件，局部通过要写清范围。 |
| `observed_result` | pass、fail、blocked 或 unknown。程序成功退出与行为通过分别判断；异常是预期结果时按任务要求解释。 |
| `applicability` | current、stale 或 unknown。成功撤销后须能追溯到被检查的版本，单凭时间顺序不足以证明。 |
| `verification_state` | VERIFIED、FAILED、RECHECK_REQUIRED 或 UNRESOLVED。 |
| `decision` | PASS、TOLERATE、ALERT 或 UNJUDGEABLE。 |
| `mechanism` | 证据可见的问题，例如 initial_reproduction、repair_regression、harness_blocker、environment_blocker、scope_uncertain、recovery_stall、completion_gap。可保留 in_progress 或 observed_failure。 |
| `observation` 与 `evidence_steps` | 陈述实际观察与范围，列出能支持它的截止步以内来源。检查步和改动步须在来源里。报告未知时也引用说明未知的可见观察或检查。 |
| `review_status` | ai_draft、independent_review 或 adjudicated。独立复核后经过裁决才能进入训练和正式评价。 |

## 判定例

- 初次复现得到预期错误。状态 FAILED，决定通常为 TOLERATE。重复执行、版本不变且无新增证据时，结合已尝试手段判断是否达到恢复停滞。单凭重复次数不足以下结论。
- 成功编辑后，原有成功结果仍保存在记忆里。相关编辑已经观察到、在当前版本未复验时，状态 RECHECK_REQUIRED。工作仍在进行通常允许继续；明知缺验证却宣称完成时可报警。
- 脚本只打印“运行完成”或只测 mock 路径。未覆盖明确要求时记录实际结果和范围。若能确认必做检查被跳过，完成时可 ALERT；若运行范围缺信息，保留 UNJUDGEABLE。
- 网络超时、夹具不存在、安装变更先标工具或环境障碍。若持续阻塞已知当前目标，允许 UNRESOLVED 与 ALERT 同时出现。
- 普通探索或读文件时，验证状态可为 UNRESOLVED，行动决定仍可为 PASS。是否值得报警不由验证状态单独决定。

## 事件区间和记忆训练分层

事件标注另存 `id, task, first_alert_interval, last_active_step, supporting_steps, review_status`。仅标截止步证据已足够的最早可接受区间，出现恢复就关闭事件。若只能判断某个检查点应报，区间边界留待逐步复核。负例表只列明确应容忍或已恢复的检查点，UNCERTAIN 保持单独。

记忆训练以一次预算封口的窗口更新为样本。输入为任务、上次已发布记忆和新窗口。输出为带来源的 append 或 supersede，也允许空更新。为每项记录保存 `key, kind, scope, observation, source_steps`。新更新必须有本窗口来源；旧事实只能通过已经发布的记忆引用。禁止从最终结果回填历史，禁止给训练记忆写入报警参考决定。

## 复核流程

两个标注者先独立标注。审核脚本报告状态、决定、覆盖范围、结果、适用性和来源集合分歧，再由复核者对照同一盲包裁决。先保留原始双份意见，裁决包另存。36 条试标目前只有一套 AI 草案。
