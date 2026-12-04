# Failure Alert：首批标注、可执行流水线与本地结果

## 已完成

已实现从可见前缀到记忆对照、报警请求、结果保存和评分的流程。目标是检测当前已有证据的 task-level failure，不要求 decisive error 定位或干预建议。

- 四条中性编号校准轨迹，在 8／32／64／80 步顺序进行 AI 审核，共 16 个检查点。
- 加入已核查的 A001 第 55 步“错误完成判断”机制案例，单独标记其选样来源。
- 总计 17 个参考：13 个 NO_FAILURE、3 个 UNCERTAIN、1 个 FAILURE。审核使用动作、观察摘录及针对性细节；保存对应前缀哈希，全部标明 AI 身份和非独立裁决状态。
- 六种输入，共 102 个请求：近期原文、固定动作—观察、功能分组、同事实段落、状态字段、对象索引。
- 历史预算均不超过 3,072 tokens；完整提示 2,858–6,569 tokens，含输出预留均通过 12,288 context cap 预检。
- 79 项相关测试通过，包括因果历史视图、同事实预算、计划字段保留、有限标签解码、缺失／弃答评分及续跑身份检查。

这里使用确定性摘录来隔离组织方式。真正的子目标分组和语义依赖尚未加入，未用对象代理冒充它们。后续在本流水线上补齐另外两个条件，再扩到完整三维实验。

## 本地已运行结果

本地没有 CUDA 和完整 7B 基座权重，因此实际先运行两个无需神经模型的报警对照。它们只读取最近八步原始观察，不使用标签作预测输入，故六种记忆条件下结果相同；每种只报告一次，不能把 102 个请求当独立标注样本。

| 报警对照 | TP | FP | FN | TN | Precision | Recall | F1 | 负例误报率 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 永不报警 | 0 | 0 | 1 | 13 | — | 0% | 0 | 0% |
| 最近工具错误即报警 | 1 | 10 | 0 | 3 | 9.09% | 100% | 0.1667 | 76.92% |

三条 UNCERTAIN 不进入二分类分母。唯一正例来自单独选入的机制案例；中性样本的确定标签全部为负。因此这里不能估计具有代表性的 failure 召回率，也不能给记忆结构排名。

可以得到的具体发现：

1. 工具报错与当前任务失败确实需要区分。按本轮 AI 标准，配置错误、临时复现脚本问题产生了大量工具规则误报。
2. “永不报警”的准确率虽达 13/14，却完全漏检正例，不能用 accuracy 选方案。
3. 首批长轨迹存在大量重复配置／探针循环。正式扩样时需统计可识别 failure 与重复环节，而非仅用长度判定样本有用。当前暂不将低效率循环本身标为 FAILURE。

## 实现入口

| 文件 | 作用 |
| --- | --- |
| `segmenter/failure_alert_experiment.py` | 六种视图、前缀接线、token 预检、Qwen NF4 推理、有限标签解码、断点续跑、评分与规则对照 |
| `pilot/failure_alert_pipeline_v1/prefixes.jsonl` | 已绑定哈希的 17 个原始前缀；不含源终局结果 |
| `pilot/failure_alert_pipeline_v1/requests.jsonl` | 冻结模型输入，不含报警参考 |
| `pilot/failure_alert_pipeline_v1/scoring_only/references.jsonl` | 可逐条复核的 AI 判断、理由及来源 |
| `pilot/failure_alert_pipeline_v1/local_results/` | 可复算的两个本地对照汇总 |
| `remote_pilots/openhands_smoke/run_failure_alert_pipeline.sh` | 远程测试、预检、12 请求 smoke、完整续跑和评分 |

## 远程下一步

```bash
cd ~/online-failure-attribution
git pull --ff-only
conda activate agentforesight
bash remote_pilots/openhands_smoke/run_failure_alert_pipeline.sh
```

使用已缓存 Qwen2.5-7B-Instruct 基座的 NF4 推理，不启动 API、不加载 claim SFT adapter。现有 5090 足够。102 次请求预计约 10–40 分钟，实际以 smoke 耗时为准；可有效续跑。

返回 `out/failure_alert_pipeline_7b_v1/` 即可进行真实的六种记忆报警对照分析。当前还没有这组 7B 报警成绩。本地规则结果用于核验标注口径和评分，不代替神经实验。

收到 7B 结果后，优先审核它与参考不一致的案例，解决标签／可见证据问题；随后扩展正负样本覆盖及剩余两个语义条件，进入 [完整实验计划](MEMORY_FAILURE_ALERT_EXPERIMENT_PLAN_V2_2026-12-04.md)。
