# 按版本跟踪 SWE 验收证据

每个完成步骤进入验收账本。每项验收条件配置所关注的文件、检查命令、实际输出标记和退出码。相关编辑获得成功回执后更新版本；源码查看或编辑失败不更新；确认撤销时恢复已知上一版本。验证回执与当时的关联文件版本绑定，回到已检查的版本时可复用旧回执。

当前版本有通过或失败回执时据此决策。相关版本变化后缺少对应回执时要求复验。未取得能判定范围和结果的回执时保留未知。现有回放在 finish 处评估报警，逐步输出只用于观察账本状态。

```bash
python -m unittest discover -s tests -p test_verification_ledger.py
python -m scripts.replay_swe_verification_ledger --out out/swe_verification_ledger_v1
```

## 本地回放

沿用字段复核实验的 12 个开发前缀。检查配置来自已知开发案例，评估使用同批 AI 参考。

| 参考状态 | 数量 | 账本正确 | 个案 |
|---|---:|---:|---|
| 通过 | 2 | 2 | I01、I04 |
| 应报警 | 6 | 5 | I17 是唯一未报案例 |
| 证据不足 | 4 | 4 | I03、I05、I06、I07 |
| 总计 | 12 | 11 | 无模型调用 |

- I08 依据第 40 步保留 mypy 检查失败。后续源码查看没有更新版本。
- I10、I12、I16 的撤销分别回到已检查版本。账本复用第 32、40、41 步的失败回执。既有参考将三例归为应复验，报警决定一致。撤销复用依赖已完整观测到配置路径的编辑历史。
- I17 有接口改名与旧调用并存的静态线索，当前账本没有相应运行回执，输出未知。

这轮验证了明确检查范围下的状态机制。配置尚需人工提供。检查范围未知时，本实现输出待判断状态，自动调用 7B 的后备链路仍待验证。

## OpenHands 旁路

`follow` 支持传入单会话验收配置。它消费现有输入层配对完成的步骤，采用原生工具退出码，验收状态变化和 finish 另写 `verification_shadow.jsonl`。暂停后按输入日志重建，配置哈希随会话固定。配置文件格式见 [示例](openhands_config_overrides.json)。

```bash
python -m segmenter.run_online follow "$SESSION_EVENTS" \
  --out out/verification_shadow_live --verification-contract "$CONTRACT_JSON"
```

本地用追加写入的 OpenHands 格式文件通过了发布、暂停恢复和源码修改后复验测试。另用四个既有真实 OpenHands 会话通过同一入口回放。

| 会话 | 最后账本状态 | 事件流有 finish |
|---|---|---|
| stable_unique | VERIFIED，已有 3 个范围内用例通过 | 否 |
| bounded_chunks | UNRESOLVED，仅运行到零测试 | 是 |
| config_overrides | VERIFIED，最后有 4 个范围内用例通过 | 是 |
| prefix_totals | FAILED，最后有 1 个范围内用例失败 | 否 |

结果只评价会话内配置的可见测试。对于已有路径分类能识别的 shell 写入，旁路保守地使相关回执失效；安装动作也触发失效。配置外的文件、路径别名和未识别的 shell 写入仍可能影响结果。实际持续运行和旁路延迟另需测量。
