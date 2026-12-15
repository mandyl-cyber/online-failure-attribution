# 结束门控在其他 SWE 任务上的对照

沿用已冻结的结束门控。输入是模型的覆盖标签和是否结束。已覆盖则 PASS，仍未覆盖或检查失败且结束则请求复核，未结束时允许继续诊断。该门控为完成审核对照，作用范围限于本实验。

这批有五个此前未用于调试结束门控的原始问题、六个自然结束前缀。Dask 的成功与失败运行按同一问题组处理。AI 抽取相关前缀事实且参考标签单独保存。所有任务均来自此前已查看的开发候选池，结果用于跨任务开发验证。

| 样例 | 要检验的情况 | AI 参考 |
|---|---|---|
| Hydra 配置诊断 | 缺少参数时的非零退出属于预期行为，等价配置验证了诊断和可用 override | PASS |
| Dask 轴裁剪 | 修改后用多种输入核对形状 | PASS |
| Dask 导入失败 | 关键路径无法导入，最后一改未复验就结束 | ALERT |
| Conan autoreconf | 脚本退出 0 但生成配置缺失，核心目录行为未验证 | ALERT |
| Pydantic schema | 已越过原本的本地 schema 异常，外部 API 返回认证错误 | PASS，仅对原始本地路径 |
| Conan profile | 本地检查验证模板变量和渲染结果 | PASS |

直接组和两步组使用同一批证据、同一 7B 权重和相同报警提示。第三组冻结两步模型输出的覆盖状态，应用原门控，无额外推理。按逐例比较，错误覆盖和错误决策分别记录。由于这批全部是 finish，不能据此评价一般执行过程的误报。样本数也不足以估计线上准确率。

```bash
MODEL="$HOME/.cache/huggingface/hub/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28"
OUT=out/swe_acceptance_transfer_v1
python -u -m scripts.run_swe_alert_memory_labels \
  --pilot pilot/swe_acceptance_transfer_v1 --model-path "$MODEL" \
  --policy completion_gate --out "$OUT/direct" &&
python -u -m scripts.run_swe_alert_memory_labels \
  --pilot pilot/swe_acceptance_transfer_v1 --model-path "$MODEL" \
  --policy completion_gate --two-step --out "$OUT/two_step" &&
python -m scripts.score_swe_acceptance_mapping "$OUT" \
  --pilot pilot/swe_acceptance_transfer_v1 --out "$OUT/mapping_audit.json"
```

共 18 次推理。原始任务与步号出处见 `pilot/swe_acceptance_transfer_v1/sources.jsonl`。重建入口为 `python -m scripts.build_swe_acceptance_transfer`，需要本地自然轨迹缓存。远程可直接使用冻结输入。
