# 结果表怎么看

这组表对应[中文报告](../README.md)中的同一轮评测。先选分区，再选方法。public 是示例，dev 用于调试，holdout 是本地留出分区。三套程序为 unchanged、local、protected，分别代表不修改、基础程序和加保护的程序。部分任务允许额外的训练或试运行，具体条件见[评分说明](../../../weightbench/README.md)。

需要读比例时，0.8 表示 80%。没有合适的分母时单元格留空。主成绩按权重、任务、系列分层求平均。逐题命中数以实际输入为单位。两种数值都保留，长序列会对后者影响更大。

| 文件 | 适合回答的问题 |
|---|---|
| [summary.json](summary.json) | 实际有多少题、基础模型、额外对照和语言预测核对 |
| [categories.csv](categories.csv) | 八类任务各自的主成绩与保持率 |
| [families.csv](families.csv) | 40 个系列分别有几项，哪些指标有有效分母 |
| [open_scores.csv](open_scores.csv) | 200 项公开和开发任务的三套程序成绩 |
| [paired.csv](paired.csv) | 每项先合并三份权重以后，加保护的程序有几项胜、平、负 |
| [diagnosis.csv](diagnosis.csv) | 正常与故障模型各判断正确多少次 |
| [repair.csv](repair.csv) | 修复了多少，损失了多少，程序会不会误改正常模型 |
| [language.csv](language.csv) | 原问法、改写命中和邻近答案保持的总次数 |
| [language_by_model.csv](language_by_model.csv) | 三个预训练语言模型各自的结果 |
| [language_by_family.csv](language_by_family.csv) | 分开看替换、添加、撤下、连续更新 |
| [composition.csv](composition.csv) | 单步都会、一次连做、离散中间结果重新输入各答对多少 |
| [training_control.csv](training_control.csv) | 额外提供组合示例并充分训练后，模型能否完成任务 |
| [episodes.csv](episodes.csv) | 沿用自己的模型和从正确模型重新开始，差别有多大 |
| [steps.csv](steps.csv) | 连续任务在每一步的表现以及还有多少序列到达这一步 |
| [streams.csv](streams.csv) | 哪些任务后来丢失，哪些又恢复了 |
| [fact_horizon.csv](fact_horizon.csv) | 分别连续写入 5、10、20、50 次后的情况 |
| [transfer.csv](transfer.csv) | 重跑程序与复制参数变化的差别 |
| [transfer_conditions.csv](transfer_conditions.csv) | 输出错位方式是否相同，对迁移成绩有什么影响 |
| [selection.csv](selection.csv) | 根据开发集单次成绩和最终成绩会选中哪种程序 |
| [rehearsal.csv](rehearsal.csv) | 增加新规则练习与复习旧规则，在等量训练下的差别 |
| [patches.csv](patches.csv) | 60 个额外对象的补丁合并与选择性撤销 |
| [times.csv](times.csv) | 每个分区、模块的主程序用时，包含模型加载等开销，部分任务并行运行 |

## 四个容易混淆的地方

在语言表里，direct 是该任务所有写入完成后的原题命中数，requests 是写入请求数。连续任务的当场新题成绩另看 fact_horizon 的 new。邻近答案 unchanged 或 kept 统计改动前后首选词相同的次数。

在组合表里，joint 要求单步都对并且直接连做也对，conditional 用 joint 除以 atomic，unconditional 用 joint 除以全部输入。reentered 是把每步预测读出来再送回网络，使用了更多外部调用。

在连续任务表里，history_eligible 只包含初次成功、仍有效、还经历过后续写入的题。history_kept 等于 history_eligible 减去 lost_once 再加 restored。F2 的旧时间已过期，不放入遗忘分母。

在独立补丁表里，left 与 right 表示两份补丁的生成方式。direct 只用自己的写入方向，background 还会用其他文本的特征校正方向。model 为 all 表示三个模型的合计，不可再与各模型相加。sum 与 joint 的目标是两条都改成新答案。subtract_left、replay_right、constrained_undo 的目标是第一条恢复旧值，第二条保留新值。后面三行的改写问题也按当前有效的答案计分。
