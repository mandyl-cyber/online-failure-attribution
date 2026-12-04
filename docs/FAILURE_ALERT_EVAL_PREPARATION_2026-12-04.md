# 报警评价准备：执行结果与数据缺口

本文是第一批准备的历史记录。后续已新增外部长程候选并扩展 AI 前缀复核，最新状态见 [第二批执行](EXTERNAL_LONG_SWE_SOURCE_AND_PREFIX_REVIEW_2026-12-04.md)，不要将下文初始待审数量当作当前数量。

## 实际发现

本轮执行了数据分布审计、任务去重、原始输入核验、用途划分和前缀标注工具；没有开始训练组织器或 Verifier。

| 范围 | SWE 总数 | >=50 条记录 | >=60 条记录 | >=80 条记录 |
|---|---:|---:|---:|---:|
| verified manifest | 489 | 47 | 26 | 8 |
| full manifest | 646 | 47 | 26 | 8 |

>=80 的 8 条全部属于之前用过的任务组，不能作为新的独立长程测试。full 清单没有解决这项缺口。原提案的“约 60 条新长 SWE”是计划，不是已具备的数据规模。

长度沿用 manifest/native record 口径，SWE-agent 和 OpenHands 的最小单元不同；不能等同于统一的完成工具 step 数、执行时长或真实干预窗口。

按问题名规范化去掉 instance_ 和版本后缀，排除既有任务及其不同版本后，50–79 条记录还有 34 次运行、32 个任务组。每组优先保留一个原生来源、其次较长的运行，选择不依赖错误步位置。

输入检查排除：

- 一条 SWE-agent：原生记录数与 manifest 不一致，未补齐或折叠以凑数。
- 一条 mini-SWE-agent：尚无本轮验证过的规范化转换器，未用猜测规则接入。

最终补充组为 30 个任务组、1,826 条记录。保存完整动作／观察，保留原始空输出，不将缺字段自动当空字符串；thought 未纳入。
OpenHands 输入为按 manifest 数量选择运行的离线 completion-history 重建，不声称是原生实时流或已验证 wall-clock 对齐。

## 划分与保护

| 用途 | 轨迹／任务组 | 终局 solved=True | solved=False |
|---|---:|---:|---:|
| calibration | 10 | 7 | 3 |
| selection | 10 | 7 | 3 |
| locked_test | 10 | 8 | 2 |

终局分布仅为抽样审计，不是报警正负分布。锁定集的动作内容未通过前缀审阅接口打开；软件做完整性检查会读取文件，不能将其表述为文件从未被程序读取。

校准及选择集共有 165 个每 8 条及末尾的检查点，源前缀因果性、此前源记录不变和真值元数据隔离检查均通过。锁定接口直接拒绝，不提供本轮解锁参数；目录级保留是流程隔离，不是访问权限控制。

这批不能用来声称满足原严格长程目标，也不能用 10 条锁定运行证明低误报保证。它可先验证标注规范和实验接口。

## 已开始的标注

原始模板全部保持待审。另存一条 AI-only 示例：A001 截至第 8 条记录，CONTINUE，原因是 pytest 不存在后正在合理排查依赖与测试目录，未出现可见的严重目标偏离。

该示例仅语义查看前 8 条，不是全轨迹安全标签，也不是独立人工 gold。其余 164 个可审检查点未标，锁定集不标。AI 示例绑定所见 packet 哈希和审阅者暴露记录。

当前检查点标注只能支持该时点的判断。最早可识别区间、解除区间、干预截止点、正常范围与多事件匹配仍需后续审核，不能据空模板计算报警指标。

## 代码与验收

- 实现：segmenter/alert_annotation_pilot.py。
- 严格组缺口证据：pilot/failure_alert_eval_strict_v1/admin/。
- 补充组：pilot/failure_alert_eval_supplement_v1/。
- 标注规则：pilot/failure_alert_eval_supplement_v1/LABELING_GUIDE.md。
- 工程检查：out/failure_alert_eval_supplement_v1/acceptance.json。
- 相关 24 项测试通过，含 7 个新增测试：任务版本去重、用途划分、时间切片、空输出、锁定拒绝、来源篡改、待审不计负例、未来证据拒绝及零严格候选不降门槛。

```bash
python -m segmenter.alert_annotation_pilot validate --inputs pilot/failure_alert_eval_supplement_v1
python -m segmenter.alert_annotation_pilot packet --inputs pilot/failure_alert_eval_supplement_v1 --trace A001 --through 8 --out out/failure_alert_review
python -m segmenter.alert_annotation_pilot check-review --inputs pilot/failure_alert_eval_supplement_v1 --review pilot/failure_alert_eval_supplement_v1/ai_reviews/A001.json
```

## 接下来

1. 用补充组继续前缀 AI 复核，修订可操作的报警规范；人工核验状态单独记录，不假装已完成。
2. 为严格长程目标补数据来源，审计新的原始轨迹长度、任务重叠、动作／观察完整性和任务指令。可继续考察 [nebius/SWE-agent-trajectories](https://huggingface.co/datasets/nebius/SWE-agent-trajectories) 等原始轨迹源，但尚未下载或验收，不能把数据集卡片中的长度直接当作规范化 step 数。
3. 评价参考、正常范围和新长样本满足要求后，才运行固定 Verifier 的记忆对照。尚不批量生成大规模记忆训练标签；后续组织器训练必须排除评价任务及近重复。

本轮新增 Verifier 调用为 0；一条 AI 示例来自当前助手复核，不是远程 Qwen 推理。没有新增报警效果分数。
