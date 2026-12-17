# SWE 真实会话的记忆旁路试验

对同一 OpenHands 原生会话比较近期原文、普通摘要及按失败机制组织的增量记忆。三组共用冻结 7B、当前观察和触发时点。先用两条新任务验收，再扩到 8–12 条。先启动 follower，再启动 Agent。测试任务使用原始 issue，旁路无需配置任务专用验收命令。

```bash
python -u -m scripts.run_swe_live_memory_pilot "$SESSION_EVENTS" \
  --tokenizer "$QWEN7B_DIR/tokenizer.json" --model qwen-local --port 30001 \
  --out out/swe_live_memory/task01.jsonl
python -m scripts.report_swe_live_memory_pilot \
  --log out/swe_live_memory/task01.jsonl --out out/swe_live_memory/task01_review
```

## 执行协议

- 输入层配对动作与观察。窗口在 8 步或 1,000 token 预算先到时封口，真实 finish 关闭尾段。长步骤会保留头尾摘要，原生步骤仍留在日志中供复核。
- 三组在封口、已识别验证观察和真实 finish 取同一检查点。触发时冻结两组记忆的已发布版本。在后台生成中的摘要不能进入这次检查。三组共享历史区上限 1,000 token，当前步和任务说明另计。
- 两种记忆每封口各请求一次同一个本地模型。普通组输出摘要和来源步号，taxonomy 组输出增量记录。校验失败时上一版本仍可用，失败记入日志。
- 单客户端工作线程向同一服务提交请求，排队中的验证组优先于摘要组。已开始的模型调用会运行到完成。验证组三臂请求顺序轮转。这里测得的是三组同时旁路时的共享队列，单臂部署延迟需另测。
- 记录检查快照、封口、请求开始和结束、记忆发布时间、引用版本及服务返回的 token usage。单调时钟从监测器收到配对后的步骤起算。原始事件生成至监测器接收的耗时需要可靠的双端时间戳。
- 盲审包只保存按截止步截取的动作观察、任务和 finish 位。审核者标记参考行动、来源及首报区间之后，再解封预测计算命中和误报。报告脚本当前生成性能与盲包，事件裁决需用现有事件评分流程另行核验。

已使用模拟推理回放一份既有 OpenHands 原生日志，得到 8 个成对检查点和 5 次封口。单测覆盖摘要尚在执行时触发的检查，确认其三个请求使用触发时的已发布记录。真实新任务与真实 7B 的延迟、token 和报警收益尚待测量。

## 真实 7B 冒烟回放

`smoke_1797500467` 使用已完成的 config_overrides 日志和真实 7B。8 个检查点、5 次封口，全部 34 次请求有服务端 token 统计。本地重算和回传一致。

| 组 | 结构调用／发布 | Verifier 有效决定 | 服务端输入／输出 token，含结构调用 | Verifier 服务 p50 | 观察到有效决定 p50 |
|---|---:|---:|---:|---:|---:|
| 近期原文 | 0／0 | 7/8 | 12,731／149 | 329 ms | 4.73 s |
| 普通摘要 | 5／5 | 7/8 | 18,593／650 | 328 ms | 5.06 s |
| taxonomy 记忆 | 5／0 | 7/8 | 19,201／611 | 329 ms | 4.39 s |

24 条决定均使用空历史记忆版本；普通摘要在所有检查已取得快照之后才发布。两组 Verifier 的输入历史和原文组相同，判定逐例一致；第 10 步三组均因 issue_step 无效而未通过校验。taxonomy 记忆五次均触发 Invalid memory update，日志只记录了失败键，尚不能判断是操作冲突、字段类别还是重复键。普通摘要封口至发布中位 14.51 秒，结构调用服务中位约 1.25 秒。旧日志无节奏入队与共享队列使这些等待时间无法代表真实会话速度。下一轮应先记录原始无效结构输出和具体校验原因，并测量至少一个后续检查实际消费到已发布记忆，再用于比较三个表示。

## 修复后的冒烟验收

结构输出失败时保存原始响应和具体校验原因，附带该原因重试一次。仍不合规时保留上一版。无效的问题定位步单独记录，合法的判定与来源仍可计分。报告记录使用已发布记忆的有效检查数，可启用强制验收。

```bash
OUT="out/swe_live_memory/paced_smoke_$(date +%s)"
python -u -m scripts.run_swe_live_memory_pilot "$SESSION_EVENTS" --tokenizer "$QWEN7B_DIR/tokenizer.json" --model qwen-local --port 30001 --idle 5 --replay-step-delay 5 --out "$OUT.jsonl"
python -m scripts.report_swe_live_memory_pilot --log "$OUT.jsonl" --out "${OUT}_review" --require-memory-use
```

5 秒间隔只用于旧日志冒烟。验收同时要求两组各自至少发布一次记忆，并有一次有效 Verifier 检查读取了该版本。真实新会话去掉 `--replay-step-delay` 和短空闲超时。模拟测试已验证错误重试、后续读取和未发布时不得提前读取的行为。

### 带节奏回放结果

重算与两份远程报告一致。较早的 `1797503284` 中 taxonomy 五次封口均因缺键未发布。修复后的 `1797503559` 通过验收，两组均从第 8 步开始读取第 5 步记忆，随后各有 6/8 次有效检查使用记忆。

| 组 | 封口发布 | Verifier 输入 token | 含 Structurer 的输入 token | 封口到发布 p50 |
|---|---:|---:|---:|---:|
| 近期原文 | — | 12,883 | 12,883 | — |
| 普通摘要 | 5/5 | 10,988 | 16,978 | 2.56 s |
| taxonomy 记忆 | 4/5 | 11,120 | 19,605 | 3.14 s |

taxonomy 在第 9 步对不存在的 `solve_function` 键请求 supersede，重试仍失败。第 12、13 步检查继续读第 7 步记忆。三组唯一的判定分歧在第 12 步，普通摘要给 TOLERATE，另外两组给 PASS。缺少该点的裁决参考。相对原文，普通和 taxonomy 分别节省约 14.7% 和 13.7% 的 Verifier 输入 token；计入结构调用则分别增加约 31.8% 和 52.2%。这两个开销口径来自一条短会话的共享服务回放，尚不能外推到真实长程会话。

## 分组独立的开销对照

在服务空闲时，对同一份已结束的原生轨迹按固定 5 秒步间隔顺序运行三个独立进程。每个进程只启用一组，原文基线完全不发生成记忆的请求。汇总前校验三组观察和检查时点完全一致。

```bash
OUT="out/swe_live_memory/isolated_$(date +%s)"
bash remote_pilots/openhands_smoke/run_isolated_memory_comparison.sh \
  "$SESSION_EVENTS" "$QWEN7B_DIR/tokenizer.json" "$OUT"
```

`comparison/comparison.json` 报告全链路服务端输入／输出 token、相对原文组的总 token 差、各阶段排队与服务耗时、观察至判定耗时及逐例分歧。用 `comparison/blind_checkpoints.jsonl` 裁决检查点后，可加 `--refs` 重算混淆矩阵。无裁决参考的报告只比较输出分歧。固定节奏用于隔离后端竞争和复现实验，实际新会话中每步间隔仍需另测。

### 独立运行结果

`isolated_1797505288` 使用同一份旧 OpenHands 日志、5 秒步间隔和真实 7B。三组的原始步骤与 8 个检查点一致，本地重算与回传报告一致。全链路 token 包括服务报告的输入和输出。

| 指标 | 近期原文 | 普通摘要 | 按失败类型组织记忆 |
|---|---:|---:|---:|
| Structurer 调用 | 0 | 5 | 6 |
| Verifier 输入 token | 12,883 | 10,988 | 11,120 |
| 全链路 token | 13,059 | 17,731 | 20,154 |
| 观察至判定 p50 | 365 ms | 340 ms | 363 ms |
| 观察至判定最慢 | 522 ms | 2,038 ms | 1,926 ms |
| 封口至记忆发布 p50 | — | 1,767 ms | 1,145 ms |
| 有效检查使用记忆 | — | 6/8 | 6/8 |

两个记忆组的总 token 分别增加 35.8% 和 54.3%。两组最慢的 Verifier 请求分别等待约 1.68 秒和 1.60 秒，仍存在同组内 Structurer 与 Verifier 的队列竞争。每组仅八次判定，慢请求按最大值报告。三组均仅在第 10 步报警。第 12 步普通摘要给 TOLERATE，另两组给 PASS，其余逐点决定一致。该批没有裁决参考，未计算报警准确率或提升。真实新会话中实际步间隔与长程记忆复用收益仍需验证。

## 选择性记忆更新对照

新增 `selective_memory`，使用与 taxonomy 组相同的 Structurer 提示和记忆预算。封口边界和 Verifier 候选时点照常生成。当窗口内出现新的或变化的相关检查观察、确认的编辑回执，或识别出的成功写入或安装时，才调用 Structurer。其他窗口保持旧记忆，报告记录跳过次数。在相关状态变化后，同命令的检查可以重新触发更新。这是工具与输出信号启发式，缺少显式信号的语义变化可能被遗漏。

```bash
OUT="out/swe_live_memory/selective_$(date +%s)"
bash remote_pilots/openhands_smoke/run_selective_memory_comparison.sh "$QWEN7B_DIR/tokenizer.json" "$OUT"
```

可在末尾加 `A026` 先跑一个任务。默认三个试标任务有 43–45 个记录步骤，选它们分别覆盖完成缺口、持续内部错误和环境阻塞。它们比前一条 15 步冒烟长，按必要操作数定义的长程资格尚待确认。固定间隔为 5 秒，预计单任务约 15 分钟，三任务约 45 分钟加末尾模型处理时间。效果报告需用裁决标签；及时报警还需候选区间裁决。本轮不将预测次数当成报警收益。
