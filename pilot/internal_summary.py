"""Independently rescore all saved top-1 predictions and produce a report."""
import json
import pandas as pd
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
p=Path(__file__).resolve().parents[1]/'experiments/internal_v1'
def read(path):return json.loads(path.read_text(encoding='utf8'))
base=read(p/'base.json')
pre=np.asarray(base['pred'])
y=np.asarray(base['targets'])
assert len(set(base['ids']))==100 and (pre[:,0]!=y).all()
rows=[]
for f in sorted(p.glob('*_*.json')):
    run=read(f)
    if 'rows' not in run:continue
    for q in run['rows']:
        ix=np.array(q['ids']);z=np.array(q['pred'])
        assert z.shape==(q['n'],8) and len(set(ix))==len(ix)
        hit=(z[:,0]==y[ix])
        gen=(z[:,1:3]==y[ix,None])
        stable=(z[:,3:]==pre[ix,3:])
        spill=(z[:,3:]==y[ix,None])&(pre[ix,3:]!=y[ix,None])
        for v,k in zip([hit,gen,stable],['hit','generalize','locality']):assert np.isclose(v.mean(),q[k])
        rows.append(dict(method=run['method'],mode=run['mode'],seed=run.get('order_seed',11),n=q['n'],
            target=hit.mean()*100,rephrase=gen.mean()*100,locality=stable.mean()*100,spill=spill.mean()*100,
            strict=(hit&gen.all(1)&stable.all(1)).mean()*100,run_seconds=run['seconds'],peak_MiB=run['peak']/2**20))
df=pd.DataFrame(rows)
df.to_csv(p/'metrics.csv',index=False)
fin=df[df.n==100]
assert not fin.duplicated(['method','mode','seed']).any()
metrics=['target','rephrase','locality','spill','strict']
means=fin.groupby(['method','mode'])[metrics].mean().round(2)
print(means.to_string())
means.to_csv(p/'summary.csv')
if len(fin)!=36:raise SystemExit('Waiting for all 36 runs')
assert len(df[df["mode"]=="stream"])==90
fig,ax=plt.subplots(1,3,figsize=(13,4.2))
for i,k in enumerate(metrics[:3]):
    for name,part in df[df['mode']=='stream'].groupby('method'):
        group=part.groupby('n')[k].agg(['mean','min','max'])
        ax[i].plot(group.index,group['mean'],'.-',label=name)
        ax[i].fill_between(group.index,group['min'],group['max'],alpha=.12)
    ax[i].set_ylim(-2,103);ax[i].grid(alpha=.2)
    ax[i].set_xlabel('Number of requests')
    ax[i].set_title(['Edited prompts correct (%)','Paraphrases correct (%)','Neighbor predictions stable (%)'][i])
ax[0].legend()
fig.tight_layout();fig.savefig(p/'curves.png',dpi=160)
def table(mode):
    text=['|方法|目标命中|改写命中|相邻题不变|新增外溢|整组通过|','|---|---:|---:|---:|---:|---:|']
    for method,r in means.xs(mode,level=1).iterrows():
        text.append('|'+method+'|'+'|'.join(f'{x:.1f}%' for x in r)+'|')
    return '\n'.join(text)
report=f"""# GPT-2 内部权重编辑对照实验

使用本地 GPT-2 124M，沿用上一轮三个模型共同答对的前 100 道 CounterFact 题，100 个不同主体，{len(set(y))} 个不同目标词元。每题另有 2 个改写、5 个相邻问题。修改只看原题与指定答案。相邻题不变统计输出一致，不表示回答一定正确。新增外溢指相邻题编辑前没有输出指定词、编辑后输出了该词的比例。整组通过要求原题和两句改写全对，五道相邻题全部不变。这是本地试验判据。

## 独立编辑，每次从原模型开始
{table('single')}

## 连续编辑 100 次后，三种顺序的均值
{table('stream')}

![连续编辑曲线](curves.png)

曲线以当时所有已编辑请求为分母，阴影是顺序种子 11、22、33 的取值范围。独立组和整批都只跑一次。逐轮每题都会再优化，即使当下已答对。未把不同顺序当成独立模型。

## 分 10 批，每批 10 条
{table('batch10')}

## 一批写入 100 条
{table('batch100')}

## 方法与边界

ROME 与 MEMIT 为基于参考仓库思路的本地适配，未直接运行作者的原始配置。使用从 0 编号的第 5 层做单层秩一更新，MEMIT 将残差分配到 3、4、5 层并逐层重算键向量。定位主体末词元，使用原题单一上下文及一个主体保持提示，目标向量优化 20 步，学习率 0.5。二阶矩来自另外 1,024 个候选提示，加入均值对角线 5% 的正则，MEMIT 正则系数 2,000。受限于本地模型与数据，这些结果不代表原论文的标准成绩。ROME 只测单条写入和连续写入。

LoRA-low 为发现初始设置外溢严重后加做的探索性对照，学习率降低至 0.0005，其余设置同 LoRA。LoRA 在第 5 层 MLP 输出投影上训练秩 8 的增量，学习率 0.005，每批合并后下批重新初始化适配器。FT 直接训练同一矩阵，学习率 0.0005。两者每批均用 Adam 更新 20 步。各组请求数相同，总优化步数、方法成本与正则不同，所以结果只对应这些设置，不能推断某个批量或算法普遍最好。没有使用外部 Agent。

## 复核与复现

metrics.csv 中 run_seconds 和 peak_MiB 是该轮完整实验成本，在不同检查点重复列示，不能逐行累加。不含模型加载和二阶矩预计算。各 JSON 记录顺序、原始预测和各检查点的首选词元，ids 对应 base.json 的位置。该报告用保存的词元重新计算并核对三个主要分数。

从项目根目录使用项目虚拟环境运行 python -m pilot.screen 准备上轮候选，然后 python -m pilot.internal。再分别设置环境变量 ORDER_SEED 为 22 和 33，各运行一次 python -m pilot.internal。另对三个种子分别执行 python -m pilot.internal LoRA-low。最后执行 python -m pilot.internal_summary。需要本地 GPT-2、CounterFact 及 CUDA。
"""
(p/'报告.md').write_text(report.replace('ROME','ROME'),encoding='utf8')
