# Weight Editing Benchmark

## 综合评测模型版 v0.1

共 **8 大类、40 个系列、400 项任务、1,200 个模型与任务组合**。其中 100 项串成 20 组五阶段任务，追踪同一模型从第一次修改到局部撤销的全过程。先比较手写程序对目标模型的实际修改，尚未评测 LLM Agent。

- [中文综合实验报告](results/bench_v1/README.md)和[结果表索引](results/bench_v1/tables/README.md)
- [如何运行与接入自己的编辑器](weightbench/README.md)
- [离线题库浏览页](results/bench_v1/explorer.html)，可下载 HTML 文件后用浏览器打开，或克隆仓库直接打开
- [200 项公开与开发任务索引](results/bench_v1/open_tasks.csv)
- [评测协议摘要](results/bench_v1/protocol.json)和[两次独立运行的复核记录](results/bench_v1/replay.csv)

完成 3,600 条主记录和 720 条参考起点对照。留出任务中，连续学习五条字符规则后，等量练习新题的程序最终答对 13.7%，加入复习的程序答对 61.6%。这项补充比较只有五项留出任务，每项三份字符模型权重。

在三个预训练语言模型上，保护原问法的程序最终命中 345/345 次，面对改写命中 51/690 次。语言题衡量单个词元的首选预测。以上为本地留出结果，尚未实施外部盲测。

使用 Python 3.12，在根目录执行下列命令。安装依赖后可以先离线跑小网络，示例题会显示中文修改要求。

~~~bash
python -m pip install -r requirements.txt
python -m weightbench build
python -m weightbench cards --task C4-01
python -m weightbench run --split public --track math structured
python -m unittest discover -s tests
~~~

## 早期预实验

最初的十种任务与五个模型层级见[配置文件](configs/proposal.json)。综合版重组了任务类别，多任务与可行性改为交叉检查。

[多模型扩展实验结果](results/extended_v1/README.md)与[复现说明](pilot/EXTENDED.md)涵盖逐步遗忘、版本撤销、规则组合和图像修复迁移。可从保存的预测重建统计表、Word 报告和离线逐题查看页。

### 复现早期预实验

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

### 早期结果与限制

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
