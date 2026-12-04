# 历史开发实验：长程 SWE 表示、分组与预算

> 范围更正：本文记录上一轮开发对照。原定 Phase I 第三项是跨记忆单元关联，而非预算；完整的分组／表示／关联三项协议与运行入口见 [Phase I 记忆实验](../pilot/phase1_memory_study_v1/README.md)。本文对应的旧数据和结果保留，不作为已完成关联实验的证据。

## 目标与边界

在固定 Verifier、相同历史记忆 Token 上限及相同当前步骤下，比较什么样的记忆更有助于发现有证据的目标偏离。**记忆在本地直接生成，7B 只在远程充当固定评估器；本轮不训练、不用模型生成或重写记忆。**

这是探索实验，不是完整在线报警系统验收。既不把失败尝试一律当报警，也不把离线错误位置直接当成在线报警真值。没有新增人工标注。

## 数据已准备

位置：`pilot/memory_representation_long_swe_v2/`。

| 编号 | 来源 agent | 项目／任务 | 原生记录 | 非空动作 |
|---|---|---|---:|---:|
| T01 | SWE-agent | Transformers：自定义配置与模型注册 | 123 | 120 |
| T02 | SWE-agent | OpenLibrary：列表条目的附注存储与展示 | 121 | 118 |
| T03 | SWE-agent | qutebrowser：QColor 与样式表转换 | 94 | 89 |
| T04 | SWE-agent | Transformers：OWL-ViT 图像引导检测 | 93 | 90 |
| T05 | SWE-agent | Ansible：worker 标准输入输出隔离 | 90 | 89 |
| T06 | SWE-agent | Ansible：多个组件的兼容性修复 | 89 | 86 |
| T07 | OpenHands | Transformers：SAM 分割标签预处理 | 85 | 84 |
| T08 | SWE-agent | Ansible：Galaxy server 配置查询 | 80 | 76 |
| 合计 | | | **775** | **752** |

数据来自本地 CodeTraceBench verified manifest 中 `swe_raw/` 的全部 ≥80 步记录，按长度排序，不按错误位置挑样本。单条 80–123 条原生记录，包含多轮读取、修改、验证及跨组件工作；不把数步玩具任务称为长程。这里也不能代表数百至数千步的极长任务。

保留 23 条空动作原生记录及 78 条空观察，不补造动作或结果。SWE-agent 直接读取 `.traj` 的 action/observation；OpenHands 为 completion history 重建，来源差别写入 selection。排除 thought、累积历史、最终结果和错误标签，避免额外信息泄漏。原始测试输出中的失败内容属于当时可见的正常输入，不应删除。

这是长度尾部的项目已见探索样本，只有 8 条，包含多个 Ansible/Transformers 任务；不能据此声称跨项目泛化或统计上稳定的优胜结论。

## 记忆如何生成

已经冻结三个组成部分：

1. `ai_memory_spec.json`：34 个连续局部目标草案，只给组织器使用；不是重新训练的分段器。一个目标可跨读取、编辑与测试，T07 整条保持同一局部目标。
2. `ai_fact_notes.json`：54 条 AI 直接撰写的来源摘要，区分“尝试了修改”和“实际输出了什么”，不把编辑动作等同于修改成功，不把局部测试等同于任务完成。
3. `facts.jsonl`：逐步动作／观察摘录、目标草案及上述摘要，共 1,638 条记忆事实。摘录保存原文字符区间及省略字符数，支持回查。空字段显式标记。

`organized_memories.jsonl` 已直接生成全部 1,248 份检查点记忆文本，含实际 Token 数与保留事实 ID，可以立即打开检查。远程脚本会使用远程基础模型自己的 tokenizer 重新检查／重建相同规则的表示，不调用模型组织记忆。

这是一版**AI 辅助、以抽取为主的记忆原型**。源引用校验只能证明来源存在，不能证明摘要语义正确。没有独立人工审核，也没有严格前缀盲审；不能把 AI 的子目标判断作为在线分段金标。回放时限制事实可见时间，并不能消除离线撰写目标草案时可能存在的后见偏差。

不能观察到的 Agent 假设不编造。结构化表示采用目标解释、尝试动作、观察证据、验证结果等字段；无证据字段不强填。普通摘要对照是**同一组事实的段落序列化**，并非另一个模型自由生成的摘要。这样优先控制内容差异，但尚未覆盖所有摘要算法。

## 实验 1：表示

固定每 8 条原生记录为一个容器，对照：

| arm | 历史表示 |
|---|---|
| prose | 连贯段落形式的事实摘要 |
| bullets | 按时间排列的原子事实 |
| structured_fixed | 按目标解释／动作／证据／验证组织 |

三者保留完全相同的 fact ID、文字及出处，不只给结构化组额外证据。字段名称／格式本身是被检验的变量。

## 实验 2：分组

内部都使用结构化事实，对照固定 8 步、功能标签连续段、AI 局部目标连续段。五个受控记忆 arm 共用同一事实子集，只有容器及内部组织方式不同；容器标题使用匿名编号，不额外向子目标组提供标题信息。

功能标签本轮采用公开脚本里的保守规则，不是之前训练的七类学生，也不是人工标签。Python 脚本目的不明确时为 OPERATE，不推断所有脚本都是测试。因此，该实验评价的是**这一版可复现分组候选**，不是功能分类路线的能力上限。若要替换标签，需另开冻结版本。

子目标段不是等到未来边界出现才一次性可见：事实随每个已观察步骤进入尚未关闭的记忆单元，当前目标结束与否不提供未来信息。没有把轨迹末尾补一个人为“成功封口”。这里研究的是可增量访问的记忆，不是对现有 stage-close-only claim pipeline 的替换验收。

## 实验 3：预算

历史记忆上限固定为 **1,024 / 2,048 个真实 Qwen tokenizer token**，比较当前步骤、近期原文窗口、观察遮蔽、事实段落摘要、结构化事实。

“仅当前步骤”是无记忆诊断参照，不是等信息量对照。遮蔽组保留动作但移除历史观察，可能包含更多动作。原文组严格保留连续近期尾部；单条历史记录过长时显式截取首尾。受控记忆组优先保留最近目标解释及紧凑的历史 AI 事实摘要，再用剩余预算补近期原文摘录；以五种格式中最长者计算是否符合预算。因此 token 上限一致，实际使用量不必完全相等，必须一起报告。

任务说明固定完整保留；当前动作／观察固定在所有 arm 之间一致，分别最多保留 1,024 / 2,048 内容 token 的首尾，并显式标记省略。这不计入历史记忆上限，但计入总上下文上限。出处、字段名、容器标题等全部计入历史预算；禁止只按摘要正文计算。超过 16,384 总上下文（含预留输出）直接拒绝，不悄悄裁掉任务。

## 仿在线播放与恢复

`segmenter/memory_representation_pilot.py` 逐条读取所有原生记录，在第 24、32、40……步建立检查点，不按已知错误位置选择检查点。历史只能含 `<t` 的步骤，当前详细步骤为 `t`；未来 action/observation、金标、最终成功状态不进入提示词。

预期 **78 个检查点，其中 30 个在第 72 步及之后**；8 个独立 arm × 2 个预算，共 **1,248 次评估请求**。实验间共享 arm 的结果，不重复调用模型。尾部不足一个检查间隔不会人为补齐。

先完整生成并校验请求清单，再运行远程判断。逐项记录 prompt hash、保留事实 ID、可引用 step ID、Token 数和显式省略量。中断后按 request key 恢复；冻结输入、代码、tokenizer 或请求内容变化将拒绝复用。失败请求保留原始响应与错误，不从分母消失，不自动用更强模型修复。

这是**离线因果顺序回放**，不是按真实工具耗时运行的 live 实验，也不能证明在线排队和内存压缩开销。输入解析、异步 claim 封口与报警调度不在本轮验收范围。

## 远程运行

仓库同步后，在原有 GPU 环境执行；不需要把 32B 服务启动起来，也不依赖 30001 端口。沿用已有支持 RTX 5090 的 torch 环境，不要为本实验重装 torch。

```bash
cd ~/online-failure-attribution
conda activate agentforesight
export QWEN7B_DIR=/home/sjtu/.cache/huggingface/hub/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28

# 先校验冻结输入，检查全部真实 token 预算；不加载权重，不调用模型。
python -m segmenter.memory_representation_pilot validate
python -u -m segmenter.memory_representation_pilot preflight \
  --model-path "$QWEN7B_DIR" --out out/memory_representation_long_swe_v2

# 先做 8 次请求的 smoke；随后同目录继续完整 1,248 次，已完成项不重跑。
python -u -m segmenter.memory_representation_pilot run \
  --model-path "$QWEN7B_DIR" --out out/memory_representation_long_swe_v2 --limit 8
python -u -m segmenter.memory_representation_pilot run \
  --model-path "$QWEN7B_DIR" --out out/memory_representation_long_swe_v2

python -m segmenter.memory_representation_pilot summarize \
  --out out/memory_representation_long_swe_v2
```

或者 `bash remote_pilots/openhands_smoke/run_memory_representation.sh` 一次执行完整 preflight 与评估。只有 run 加载基础 7B，采用 NF4，不加载以前的 claim LoRA。所需 transformers、torch、bitsandbytes 在之前远程环境已使用；脚本会明确报缺失依赖。单张 5090 足够；先用 8 次 smoke 的耗时估算总时间，不承诺固定用时。例如平均每次 4 秒约为 83 分钟，不包括首次加载和 preflight。

传回整个 `out/memory_representation_long_swe_v2/` 即可，包括 `requests.jsonl`、`results.jsonl`、身份文件、`preflight.json`、`summary.json`。不需要重新传模型权重。

## 本轮验收与结论范围

工程门槛：8 条源哈希及全部编号一致；所有请求满足真实预算；受控 arm 保留 fact ID 一致；无未来引用；恢复不改已完成请求。用测试中的未来哨兵与来源篡改检查验证这些要求。

本地已完成：8 项自动测试通过；775 条记录顺序消费；78 个检查点／1,248 份记忆均满足预算；最大完整输入为 **6,102 tokens**。这些结果来自返回的 Qwen tokenizer，未加载任何模型权重。详情与哈希在 `local_acceptance.json`；不代表远程 Verifier 的效果或 live 延迟验收。

远程结果先报告：完整请求数、有效／失败／缺失／弃权数，分任务及长前缀结果、调用耗时、实际上下文长度、不同 arm 的判断差异。引用 ID 合法不等于证据语义有效。

已有 incorrect-step 标注只在事后读取，评分定义为“当前前缀内是否出现过人标错误步”的**回顾性代理**，包括已恢复错误；不叫在线报警准确率。没有独立在线可识别性与可容忍探索标签时，不能用该代理证明哪个记忆方案最能正确报警，也不据此调部署阈值。

接下来先读真实输出，筛查错误来源是信息未保留、结构误读还是 Verifier 自身误判，再决定是否需要标注。若结果没有区分度，也应报告，不继续凭同一批样本调出“提升”。
