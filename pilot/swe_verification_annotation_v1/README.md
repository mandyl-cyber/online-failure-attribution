# SWE 验证与报警标注的前期交付

研究计划见 [SWE_VERIFICATION_RESEARCH_PLAN_2026-12-16.md](../../docs/SWE_VERIFICATION_RESEARCH_PLAN_2026-12-16.md)，判定细则见 [LABELING_STANDARD.md](LABELING_STANDARD.md)。

## 数据包

- `ai_draft.jsonl` 是固定试标组的 36 条 AI 初标。
- `targeted_ai_draft.jsonl` 是训练与开发侧 34 条定向补标。它独立覆盖通过、失败后恢复、验证范围不明和编辑后待复验。
- `memory_ai_draft.jsonl` 与 `memory_review_windows.jsonl` 是 9 个带历史状态和来源的记忆更新草案及对应窗口。
- `event_anchor_ai_draft.jsonl` 有 6 条经原始步骤复查的候选报警记录，含 2 条停滞区间和 4 条 finish 事件。两条停滞在观测结束时仍未恢复。五条属于固定试标，A043 属于定向补标。裁决前均保持 AI 草案。
- `event_timing_review.jsonl` 记录复查决定。A051 第 41 步完整响应里含 `DomainValidationOptions` 和 CNAME 记录，第 42 步从 ALERT 改为 PASS。使用输出末尾截取作摘要会漏掉这个事实。A037 的区间复查支持比原草案更早升级，原稀疏标签与事件区间的分歧留给独立裁决。
- `targeted_prefix_index.jsonl` 指定补标前缀，包含四个通过编辑时点额外抽取的复验样本。
- 本地 `out/swe_verification_annotation_v3` 保留 72 个任务的源包、216 个截止点和各 split 的盲包。六个曾用于旧完成验收实验的任务已替换。锁定测试轨迹的语义结论待初标与独立审定。

## 盲包与复核

```bash
ROOT=out/swe_verification_annotation_v3
PILOT=pilot/swe_verification_annotation_v1
python -m scripts.swe_verification_annotation_pipeline export \
  --root "$ROOT" --split pilot --out "$ROOT/review/pilot.jsonl"
python -m scripts.swe_verification_annotation_pipeline export \
  --root "$ROOT" --split development --index "$PILOT/targeted_prefix_index.jsonl" \
  --out "$ROOT/review/targeted_development.jsonl"
python -m scripts.audit_swe_verification_annotations \
  --packets "$ROOT/review/pilot.jsonl" --primary "$PILOT/ai_draft.jsonl" \
  --secondary "$ROOT/review/independent_pilot.jsonl" --out "$ROOT/review/agreements"
```

审核脚本需要真正完成的第二套独立标注。初标不会自动成为裁决标签。

后续初标可以用 `scripts.draft_swe_verification_labels` 批量起草。它只读取盲包，校验引用并保存逐条结果，重跑续接。用与待评 Verifier 相同的模型生成的草案仍需独立裁决。

```bash
ROOT=out/swe_verification_annotation_v3
python -u -m scripts.draft_swe_verification_labels \
  --packets "$ROOT/review/train.jsonl" --tokenizer "$QWEN7B_DIR/tokenizer.json" \
  --out "$ROOT/review/train_model_drafts.jsonl" --model qwen-local --port 30001
```

## 7B 首轮回放

用 Qwen2.5-7B 自身 tokenizer 构造预算下的输入，配合同版本服务。把下列 `ROOT` 指向完整本地数据或包含 pilot 子目录的可移植源包。

```bash
PILOT=pilot/swe_verification_annotation_v1
ROOT="$PILOT/source"
OUT=out/swe_verification_annotation_qwen7b_v1
python -m scripts.swe_verification_annotation_pipeline requests \
  --root "$ROOT" --split pilot --annotations "$PILOT/ai_draft.jsonl" \
  --tokenizer "$QWEN7B_DIR/tokenizer.json" --out "$OUT/requests.jsonl" &&
python -u -m scripts.run_swe_alert_memory_7b \
  --inputs "$OUT/requests.jsonl" --out "$OUT/predictions.jsonl" --model qwen-local --port 30001 &&
python -m scripts.swe_verification_annotation_pipeline score \
  --root "$ROOT" --split pilot --annotations "$PILOT/ai_draft.jsonl" \
  --predictions "$OUT/predictions.jsonl" --out "$OUT/scores.json"
```

连续回放用 `python -m scripts.run_swe_verification_continuous build`，输入同一批已审事实，输出按步骤消费的请求。该模块的 `score` 子命令读取 `--requests`、`--predictions`、裁决的 `--events` 及 `--negatives`，区分触发缺席与服务缺回执。

## 训练前检

Verifier 从裁决后的 train/development 前缀生成部署可见 prompt 和带引用决定。Structurer 用固定预算窗口，学习旧记忆到追加或更新记录的变换。先用 `scripts.export_swe_memory_windows` 按 8 步、1,000 token 封口，分别生成 train/development 窗口。记忆标签需要 `id, previous_cutoff, previous_memory, entries, review_status`，每个新增事实要引用新窗口证据。编译器只读取训练与开发任务。

```bash
python -m scripts.compile_swe_verification_training --component verifier \
  --root "$ROOT" --train-review "$TRAIN_ADJUDICATED" --dev-review "$DEV_ADJUDICATED" \
  --train-requests "$TRAIN_REQUESTS" --dev-requests "$DEV_REQUESTS" \
  --out out/swe_verifier_sft_data

python -m remote_pilots.openhands_smoke.claim_sft_train preflight \
  --data out/swe_verifier_sft_data --model-path "$QWEN7B_DIR" \
  --out out/swe_verifier_sft_run --max-length 4096 --max-new-tokens 256
```

训练可复用同命令的 `train` 子命令。训练后 `scripts.score_swe_verification_adapter` 从 `paired_dev_outputs.json` 复算 base/adapter 的决定、来源重合或记忆更新键覆盖。结构有效与语义事实正确分别核验。当前初标不能用于正式训练。
