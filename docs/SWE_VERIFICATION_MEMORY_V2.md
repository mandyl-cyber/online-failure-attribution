# SWE 逐前缀跨步记忆对照

针对已有八条轨迹编写了 51 条跨步事实更新，所有更新都有观察时刻和来源步。Qwen 7B 只负责后续报警。当前写入由脚本顺序应用 AI 审阅后整理的事实更新。更新在产生它的步骤作为当前步展示之后进入历史，从下一前缀开始参与回放。已有记录保留来源，后续可引用被更新的记录。记忆包含动作、观测和验证结果，不写入评分决定、首报时间或错误类型。

## 三组口径

| 组别 | 输入 |
| --- | --- |
| raw | 沿用 v3 中已跑完的最近原始步骤。 |
| memory_flat | 按时间列出跨步事实，每行都有对象、事实类型、内容和来源。 |
| memory_grouped | 按对象或问题整理同样的事实行。最近更新的组优先，组内从最新记录回溯。 |

后两组使用相同事实集合、相同当前步骤和验收条件。打包时先用两种方式渲染候选集合，任一超过 1,200 token 就同时停止纳入更早记录。字段和来源步相同，实际 token 数会因标题和排列而略有不同。raw 与两组跨步记忆的差异包含事实保留和组织方式。flat 与 grouped 的差异主要来自排列和标题。

例如 V02 在第 10 步开始前，可见三条历史记录：第 3 步复现同一 slots 诊断；第 8 步修改 dataclasses 插件；第 9 步复测仍得到同一诊断，更新第 3 步的验证记录。第 33 步的通过结果只会从第 34 步开始写进历史。V08 的运行时状态与分支验证分别维护，因此恢复可用性不会覆盖分支检查仍失败的记录。

这是一份回放用的开发对照。事实由看到完整轨迹的审核者整理，代码检查每条记录的来源步不超过写入时刻。事实选择可能有后见偏差，两种渲染共享这项偏差。在线自动抽取器的可达效果和开销仍需另测。

## 运行

```bash
OUT=out/swe_verification_memory_v2
python -m scripts.prepare_swe_verification_memory_v2 \
  --tokenizer "$QWEN7B_DIR/tokenizer.json" --out "$OUT/requests.jsonl"
python -m scripts.run_swe_alert_memory_7b \
  --inputs "$OUT/requests.jsonl" --out "$OUT/predictions.jsonl" \
  --model qwen-local --port 30001 --limit 16
```

小批确认后去掉 `--limit 16`，继续写入同一预测文件。两组一共 572 条请求。使用上一轮原始预测时，下面的命令也会输出旧的 structured 组；核心比较使用 raw、memory_flat 与 memory_grouped。评分文件在模型回放结束后才使用参考标签。

```bash
python -m scripts.score_swe_verification_events \
  --predictions out/swe_verification_replay_v1/predictions_v3.jsonl "$OUT/predictions.jsonl" \
  --out "$OUT/scores.json"
```
