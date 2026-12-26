# Weight Editing Benchmark

模型权重编辑的本地试验代码与验证结果。当前使用手写参考程序，尚未评测 LLM Agent。完整设计见 [配置文件](configs/proposal.json)，其中五个模型层级和十类任务是研究规划。

[多模型扩展实验结果](results/extended_v1/README.md)与[复现说明](pilot/EXTENDED.md)涵盖逐步遗忘、版本撤销、规则组合和图像修复迁移。可从保存的预测重建统计表、Word 报告和离线逐题查看页。

## 复现

使用 Python 3.12，在仓库根目录运行。建议先创建独立环境。PyTorch 可根据本机 GPU 安装对应版本。下面的下载命令需要网络，评分和模型测试可离线运行。

~~~bash
python -m pip install -r requirements.txt
python scripts/digits_repair.py
python -m evaluation.proposal_metrics
python scripts/fetch_phase1.py MNIST CounterFact bert-tiny gpt2 Qwen3-0.6B
python scripts/check_models.py
python scripts/mnist_transfer.py
python task_generators/characters.py
python -m pilot.generate
python -m pilot.baseline
python -m pilot.score
python -m pilot.model_probe
~~~

只验证手写数字的小模型时，运行前三行即可。后面的命令按顺序生成本地权重、任务和提交文件，重跑会覆盖相应输出。scripts/import_proposal.py 为原始 Word 方案的可选导入工具，需要自备该文件，复现实验直接使用仓库已有配置即可。

## 结果与限制

- [MLP 修复](experiments/digits_repair/metrics.json) 使用 sklearn 的 8×8 数字，360 道测试题由 350 道正确降到 282 道，修复后恢复到 350 道。
- [CNN 迁移](experiments/mnist_transfer/metrics.json) 使用 MNIST，3 个训练种子各测两种输出类别交换及正常模型，共 9 组。手写程序使用 100 张支持图片。
- [五类任务参考结果](experiments/pilot_v1/results/reference.json) 与 [不修改对照](experiments/pilot_v1/results/unchanged.json) 各有 15 个实例。T1/T2 为故障定位和修复，T3 为 GPT-2 单词修改，T5/T7 为字符操作与组合。位置注意力网络内置顺序执行，只用作评分正控。public 和 private 是本地开发目录，尚未做安全隔离。
- [语言模型实验](experiments/model_probe/summary.json) 在同一批 100 条 CounterFact 请求上分别修改输出词对应的一行权重。每道题后恢复原模型。各有 200 道改写题与 500 道相邻问题。

|模型|修改前原答案命中|修改后新答案命中|改写题命中新词|相邻题首选词不变|
|---|---:|---:|---:|---:|
|BERT-Tiny|9/100|100/100|78/200|276/500|
|GPT-2|7/100|100/100|135/200|152/500|
|Qwen3-0.6B|9/100|100/100|87/200|270/500|

原题满分与直接提高目标词分数的设计有关。三者仅共同答对 1 道原题，且掩码填空和续写的提问形式不同，结果不能作为知识编辑能力排名。数据集、预训练权重、其他项目的源码和个人文档没有纳入版本控制。上游版本见 [资源记录](configs/resources.json)，下载脚本默认使用上游当前版本。
