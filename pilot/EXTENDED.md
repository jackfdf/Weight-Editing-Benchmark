# 多模型扩展实验复现说明

本轮离线评测固定编辑程序及目标模型。数据、预训练权重、训练得到的模型和逐题记录留在本机。结果根目录是 `experiments/extended_v1`，下文路径均相对此目录。先阅读同名的 Word 或 Markdown 报告，浏览器直接打开 `逐题查看连续编辑.html` 即可按步骤查看知识更新，不需要服务器。

## 准备工作

从项目根目录运行。已有本地环境可直接用 `.\.venv\Scripts\python.exe`。新环境在项目依赖外还需 pandas、SciPy、tokenizers。运行中不会下载模型或数据。

| 必需材料 | 本地位置 |
|---|---|
| 语言模型 | `pretrained_models/bert-tiny`、`pretrained_models/gpt2`、`pretrained_models/Qwen3-0.6B` |
| 知识编辑题目 | `datasets/CounterFact/counterfact.json`，沿用 `experiments/system_v1` 上一轮筛选结果 |
| 图像 | `datasets/MNIST`、`datasets/FashionMNIST`、`datasets/CIFAR10/cifar-10-batches-py` |
| 规则 | `datasets/character_pilot/rules.json` |

如未准备筛题结果，可运行 `python -m pilot.screen`。该命令会重建上一轮候选池。缺少规则文件时先运行 `python task_generators/characters.py`。已有结果的机器无需重新筛选。代码对这轮 191 条共同题的题数做了校验。使用不同模型或版本时，先检查题号和原始预测。

## 在已有原始结果上重算

这组命令重新生成统计表，复核检查点，并输出阅读材料。复核需要原始数据和本轮产生的模型文件。仅重建网页和报告时可运行最后两行。

```powershell
$python = '.\.venv\Scripts\python.exe'
& $python -m pilot.extended_analysis
& $python -m pilot.extended_validate
& $python -m pilot.extended_view
& $python -m pilot.extended_report
```

## 从本地材料运行一整轮

建议按下列顺序运行，每一步成功后再继续。最后运行上节的四条命令。正在运行的实验可用 `python -m pilot.extended_analysis --partial` 查看已完成的分组。最后必须不带该选项重算。只运行单模块时可指定 `--only lm`、`--only vision`、`--only location`、`--only rules`、`--only matched`、`--only rulepacks`、`--only transfer` 或 `--only versions`。

```powershell
$python = '.\.venv\Scripts\python.exe'
& $python -m pilot.extended_cases
& $python -u -m pilot.extended_stream
& $python -u -m pilot.extended_versions
& $python -u -m pilot.extended_readout
& $python -u -m pilot.extended_location
& $python -u -m pilot.extended_location --scale 5
& $python -u -m pilot.extended_vision
& $python -u -m pilot.extended_transfer
& $python -u -m pilot.extended_rules
& $python -u -m pilot.extended_rules_control
& $python -u -m pilot.extended_rulepacks
```

大部分模块检测到已完成的分组后会跳过，版本冲突逐题保存。连续实验中断时需重算未完成的顺序。汇总、检查、网页和报告会覆盖本轮同名输出。需要改变超参数或实验设计时，请在新工作副本中保留原始筛题材料和模型，单独指定新输出目录，避免旧检查点混入。随机种子固定，其他硬件或软件版本可能存在浮点误差。

## 如何复核一条记录

1. 在 `cases.json` 中按题号定位。下标从 0 开始，数组中的 `prompts` 对应原题、两条改写和五条旁题。网页和结果表中的步数从 1 开始。
2. 打开 `stream/ROME_11.json`。第 21213 号题的数组下标是 3，`order[62]` 是 3。读 `trace[63][3]`、`trace[72][3]` 和 `trace[73][3]`，用 GPT-2 的分词器解码，分别为 Google、IBM 和 Google。对照分支是 `rows[71].alternate[3]` 与 `rows[72].alternate[3]`。分支从当步之前的相同权重重启，测试后丢弃。
3. `versions/cases.json` 记录每道题的两个指定答案及词元编号。`versions/ROME.json` 记录先后覆盖、独立写入、相加、直接撤去旧增量和最新增量的八个输出。这里每题都从干净模型开始，与 91 步实验相互独立。
4. `rules_matched/201/traces.npz` 里 `split` 和 `joined` 的形状是检查点数 × 1,920 × 3，最后三列依次判断逐步使用正确中间输入、一次调用、分别调用是否正确。前 960 行是 AB，其余是 BA。下标 2 对应报告里的 ACFEG。

## 指标和文件对照

| 文件或目录 | 如何解读 |
|---|---|
| `tables/lm_runs.csv` | 模型、方法、顺序各一行。hit、installed、always、returned、strict 为题数。paraphrase 是 182 次改写，neighbor 是 455 次旁题，unique_total 是排除含编辑主体后按文本去重的旁题数。只有末层实验增加去前缀和 200 条背景题。 |
| `tables/lm_items.csv` | 原题每轮一行。first_loss 是相对写入步数的间隔。returned 要求刚写入与最后都命中且中间出错。late 表示首次失败但最终命中。 |
| `tables/lm_branches.csv` | 只在新旧题目标相同、能找到同关系其他候选时增加分支。一次新请求可能关联多条旧题。factual 是原计划分支，alternate 是改目标的分支。 |
| `tables/undo_active.csv` | 只看写入且仍生效的操作。joint 要求恢复旧答案且没有丢失其他原本仍然命中的原题。agree_all 对比跳过重做的所有 728 个输出。完整数据见 lm_undo.csv。 |
| `tables/version_pairs.csv` | 对同题的 A、B 两次修改进行正反顺序测试。after 是删除已过期增量后的现行答案命中。current_only 是从原模型只重做最新一条。 |
| `tables/location.csv` | 同一个中间层对准主体或答题处。single 逐题独立，sum 将各次独立更新相加，ridge 加正则后联立求解，interpolate 使指定位置的改动满足所有拟合目标。后两种方法都不保证其他位置不受影响。 |
| `tables/repair_summary.csv` | exact 为完整分类行恢复次数。每组 75 次尝试共用 3 份模型。分类分数匹配用各样本对数概率总和，票数匹配只用首选类别。行丢失只在限制为重排时判为无法精确恢复。 |
| `tables/shift_summary.csv` | A 修复，B 适应右移图，C 适应并保护原图，D 在 C 基础上将改动减半，E 在 B 基础上将改动减半。AD 与 DA 是两个顺序。acc0、acc2、acc4、acc-4 分别对应原图、右移 2、右移 4、左移 4。 |
| `tables/transfer_valid.csv` | 来源修复成功后再转移。accuracy 和 agreement 在这张表中是每万张的平均张数。transfer_summary.csv 则对所有来源按 0 到 1 比例汇总。数值补丁相等使用相对容差 1e-5、绝对容差 1e-6。 |
| `tables/rules_stages.csv` | 同样 C 样本、不同复习安排。matched 为 C 在验证集第一次达到 80% 的观测点。旧操作调用数未对齐，主要结论看下一组。 |
| `tables/matched_stages.csv` 和 `tables/pack_runs.csv` | 每步相同 64 条新例及 128 次旧操作。单项组在中间结果处切断并使用正确的符号，组合组优化最终结果。每组都保留验证集、起始合格数和独立种子结果。 |
| `tables/matched_windows.csv` | 分析训练全过程及所有组在验证集上稳定学会新规则后的区间。later_lost 为区间开始时合格、此后至少一次未通过的记录数，不要求最终仍错。 |
| `checks` | 本地环境和一致性测试结果。缓存核验只覆盖明确记录的设置，不表示逐一回放了所有中间状态。 |

## 解释边界

同一主体、同一份模型、同一输入的不同顺序、重复抽样及反向组合会相关。这些观测不能简单相加当作独立样本数。分词器、序列预测接口、模型参数量和训练数据均不完全一致。各实验用不同的分母，报告不将其合并排名。图像和规则任务的评分数据在同一本地进程内读取，没有实施独立沙箱隔离。
