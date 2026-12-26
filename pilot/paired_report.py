"""Build the Chinese report from paired_v1 summary files with python-docx."""
from pathlib import Path
import csv
from docx import Document
from docx.shared import Pt,Cm,RGBColor
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

root=Path(__file__).resolve().parents[1]/'experiments/paired_v1'
def read(name):
    with (root/(name+'.csv')).open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))
doc=Document()
s=doc.sections[0]
s.page_width=Cm(21)
s.page_height=Cm(29.7)
s.left_margin=s.right_margin=Cm(2.4)
s.top_margin=s.bottom_margin=Cm(2.2)
for name,size,font in [('Normal',12,'宋体'),('Heading 1',16,'黑体'),('Heading 2',13,'黑体'),('Title',19,'黑体')]:
    st=doc.styles[name]
    st.font.name='Times New Roman'
    fonts=st.element.rPr.rFonts
    for attr in list(fonts.attrib):
        if 'theme' in attr.lower():del fonts.attrib[attr]
    fonts.set(qn('w:eastAsia'),font)
    st.font.size=Pt(size)
    st.font.color.rgb=RGBColor(0,0,0)
    st.paragraph_format.line_spacing=1.23
    st.paragraph_format.space_after=Pt(7)
    st.paragraph_format.space_before=Pt(7 if name!='Normal' else 0)
    for b in st.element.xpath('./w:pPr/w:pBdr'):b.getparent().remove(b)
foot=s.footer.paragraphs[0]
foot.alignment=1
fld=OxmlElement('w:fldSimple')
fld.set(qn('w:instr'),'PAGE')
foot._p.append(fld)
def p(t):
    r=doc.add_paragraph(t)
    r.paragraph_format.first_line_indent=Pt(24)
def h(t,page=False):
    r=doc.add_heading(t,1)
    r.paragraph_format.page_break_before=page
def sub(t):doc.add_heading(t,2)
def table(header,body,widths):
    t=doc.add_table(rows=0,cols=len(widths))
    t.style='Table Grid'
    t.autofit=False
    for c,w in zip(t.columns,widths):c.width=Cm(w)
    for j,row in enumerate([header]+body):
        tr=t.add_row()
        if j==0:tr._tr.get_or_add_trPr().append(OxmlElement('w:tblHeader'))
        for i,(c,v) in enumerate(zip(tr.cells,row)):
            c.width=Cm(widths[i])
            a=c.paragraphs[0]
            a.alignment=0 if i==0 else 2
            a.paragraph_format.space_before=Pt(3)
            a.paragraph_format.space_after=Pt(3)
            a.paragraph_format.line_spacing=1.08
            r=a.add_run(str(v))
            r.font.size=Pt(10.5)
            r.bold=j==0
    doc.add_paragraph().paragraph_format.line_spacing=Pt(1)
def pct(v):return f'{float(v):.1%}'
doc.add_paragraph('模型权重编辑 Benchmark 补充实验','Title').alignment=1
h('一、同样的 100 条知识，换个顺序还记得吗')
p('假设我们要给一个模型更新 100 条知识。第一天先改产品的开发公司，第二天再改人物的国籍。等全部改完，第一天改过的内容还能答对多少？如果把两天的工作调换一下，最后答对的还是同一批题吗？')
p('这部分重新分析了上轮 GPT-2 small 的逐题记录。100 条题都来自 CounterFact，模型原来能答对原题。编辑程序按指定顺序逐条修改模型权重，全部改完后统一提问。每套方法用了三种顺序，表中每一行都对应同样的 100 条题。')
sub('1.1 为什么要逐题比较')
o=read('order')
table(['编辑方法','三次都对','有时答对','三次都错','仅靠后对','仅靠前对'],[[r[k] for k in ['method','all_pass','some_pass','never','late_better','early_better']] for r in o],[3.2,2.5,2.6,2.6,2.6,2.6])
p('以 MEMIT 为例，有 64 条在三轮里都答对，另有 30 条在一轮或两轮里答对。只看一轮的总分，很难知道哪些知识在换顺序之后容易丢失。')
p('最后两列单独看位置变化较大的 67 条题。比如某题分别排在第 8、35、80 位，就比较第 8 位和第 80 位那两轮的最终答案。MEMIT 有 20 条只在靠后时答对，反过来只有 1 条。其余 46 条在这两轮的对错一致。')
sub('1.2 怎么理解这些数字')
p('这提示我们要记录每条知识写入后又经历了多少次修改。不过，换顺序也会改变前后的题目，单凭这组结果还不能认定遗忘完全由位置造成。下一节把序列缩短到两条，直接观察第二次修改带来的变化。')
p('FT 直接微调选定权重。LoRA 用两个小矩阵表示改动，LoRA-low 把学习率降到原来的十分之一。ROME 和 MEMIT 是本地适配版，分别在单层和多层写入改动。这里的答对指原题下模型最可能输出的第一个词元命中目标，不能代表整段回答正确。')

h('二、改完第二条知识，第一条会受影响吗',True)
p('这里从上一节的题里各取 25 条产品开发方和人物国籍问题。举例来说，第 8901 号题要求把 Windows Server 2008 R2 的开发方从微软改为 IBM，第 8007 号题要求把 Kunihiko Yasui 的国籍从日本改为阿根廷。这些是人为设定的实验答案。')
p('每组都从原始模型开始。先改第一条，立刻提问，再改第二条，重新检查两条。不同类型的同一对题会调换先后各做一次。同类题则按列表相邻配对，最后一条配第一条。每种方法共做 100 组，其中多次用到同一道题。')
sub('2.1 原题、换问法和旁边的题分别怎么算')
p('原题看两条是否都能给出指定答案。换问法看第一条的两种改写，例如把“由谁开发”换成“由谁创建”。旁题看另外五道相关题的输出有没有变，例如改了 Windows Server 之后再问 Windows NT。保持原输出只说明稳定，原输出本身也可能有错。')
pairs=read('pair_summary')
labels=dict(AA='产品→产品',BB='国籍→国籍',AB='产品→国籍',BA='国籍→产品')
def change(r,key):return pct(r[key+'_before'])+' → '+pct(r[key+'_after'])
table(['方法和顺序','两题都对','换问法命中率','旁题保持率'],[[r['method']+' '+labels[r['order']],r['both']+'/25',change(r,'paraphrase'),change(r,'side')] for r in pairs],[4.6,2.5,4.5,4.5])
p('表中的箭头表示第二次编辑前后。每行有 25 组原题、50 次换问法和 125 次旁题检查。产品同类组有 4 对目标相同，国籍同类组有 2 对目标相同，这会让一部分题更容易同时答对。')
p('ROME 的产品同类组，两道原题全部答对，但旁题保持率从 92.8% 降到 86.4%，相当于多了 8 次输出变化。两道原题的分数已经到顶，旁题还能区分编辑造成的影响。这里统计的是净变化，不能断言这 8 次全是新错误。')
p('改写题中有些带无关前缀或乱码，可能增加难度。正式题库应先检查改写是否自然，再把正常改写和带噪声的问题分组计分。')
h('三、改了十条以后，能不能只撤销第五条',True)
p('假设一批更新里只有第五条录错，后面的五条仍然需要保留。我们用 10 个随机种子各抽 10 条题，逐条修改。每轮保存第四步的模型、第五步产生的权重差值，以及第十步的模型。两种方法用同一批序列，各轮之间允许重复抽题，十轮的撤销对象共有九道不同的题。')
sub('3.1 怎样撤销一次修改')
p('直接相减是在最终模型里扣掉第五步加上的权重。写回旧答案是再执行一次编辑，把第五题改回去。跳过重做是回到第四步，跳过第五条，重新做第六至第十条。最后一种多做了五次编辑，用作参照。另外保留完全不操作的结果，检查答案是否自己恢复。')
p('只有第五条当时写入成功、十步后仍然生效，才算有效轮次。下表依次检查第五题是否回到原答案，恢复时有没有弄丢其他原本还答对的题，以及撤销后全部十题是否都符合要求。最后一列单独检查第五题原题和两种改写是否都与初始模型的输出相同。')
undo=read('undo_summary')
extra={(r['method'],r['strategy']):r for r in read('undo_extra')}
ways=dict(unchanged='不操作',subtract='直接相减',rewrite='写回旧答案',replay='跳过重做')
table(['方法和操作','有效轮次','恢复','恢复且无新增丢失','十题全对','三问复原'],[[r['method']+' '+ways[r['strategy']],r['n'],r['restored'],r['joint'],r['all_ten'],extra[r['method'],r['strategy']]['three']] for r in undo],[4.5,2,1.5,3.9,2.1,2.1])
sub('3.2 为什么有的轮次撤销成功，十题却没全对')
p('以 ROME 直接相减为例，10 轮里另外九题共 90 次检查，撤销前已有 4 次没答对。撤销后，原来答对的 86 次都保住了，但原先的错误还有一部分留着。因此，10 轮都能恢复且没有新增丢失，只有 7 轮十题全对。')
p('即使跳过第五步重做，其余九条更新也可能影响第五题的改写。三问复原衡量的是输出是否与初始模型相同，不能证明模型内部已经完全清除了第五次修改。这批样本较小，适合检查指标能否发现问题。')

h('四、图像模型先修错误，再学新情况，结果会怎样',True)
p('在三个已经训练好的手写数字识别模型上，分别交换数字 3 和 8、6 和 9 的输出，模拟模型把两个数字认反了。每个模型另留一个没有故障的版本。我们给编辑程序每个数字 10 张原图，共 100 张，均未参与原模型训练。测试使用另外 1 万张 MNIST 图片。')
sub('4.1 两项修改分别做什么')
p('修复程序先看每个数字最常被认成什么。如果 3 经常被认成 8，8 也经常被认成 3，就把输出层这两行换回来。适应程序把同一批样本向右移 4 像素，空出的位置补零，再用带正则项的最小二乘法调整最后一层权重，让偏移后的图片也能认对。')
p('为减少原有能力的损失，另外测试了两种做法。一种是把计算出的改动只加一半，另一种是在计算改动时，要求同一批原图的各类别得分尽量保持不变。两种做法也可以一起用。下表是三个模型、每个模型两种故障的平均准确率。')
v={r['order']:r for r in read('vision_summary') if r['damaged']=='True'}
names={'none':'有故障，未修改','A':'只修复','B':'只适应偏移','AB':'先修复，再适应','BA':'先适应，再修复','AC':'先修复，再适应并保护原图','AE':'先修复，再做一半更新','AD':'先修复，再做一半更新并保护原图','DA':'先做一半更新并保护原图，再修复'}
table(['操作顺序','原图','右移 2 像素','右移 4 像素'],[[name]+[f"{float(v[key][k]):.2%}" for k in ['acc0','acc2','acc4']] for key,name in names.items()],[7.8,2.4,3,2.9])
sub('4.2 同样两项修改，应该怎样比较')
p('如果只看右移 4 像素的图片，先修复再做一半更新得到 87.39%。加入原图保护后，偏移图降到 84.18%，原图却从 92.73% 提高到 97.09%。如果应用要求原图准确率至少为 97%，这两种方案的选择就会改变。这个门槛仅用作示例。')
p('看最后两行，六组故障中都是先修复更好，右移 4 像素的准确率平均高 7.44 个百分点，最小差距为 5.09 个百分点。无故障模型上，单独运行修复程序，原图准确率仍为 98.02%。本轮看过结果后又补了对照，正式评测时应提前固定参数，在独立数据上复验。')

h('五、已经答对的题，后来还剩多少',True)
p('第 21760 号题问 Microsoft Windows SDK 是谁开发的。模型最初给出微软，实验指定的新答案是 IBM。在随机种子为 33 的顺序里，这道题恰好排在第十位。下面是两种方法在同一轮里给出的实际输出。')
table(['编辑方法','第 10 步','第 20 步','第 50 步','第 100 步'],[[m,'IBM','IBM','Apple','IBM'] for m in ['ROME','MEMIT']],[3.3,3.2,3.2,3.2,3.2])
p('如果只在最后检查，我们会给这道题打满分。但在第 50 步，两种方法都输出了苹果。这道题没有重复提交，不过第 57、82、85、89 步的其他题也要求输出 IBM。最终答对可能受这些修改影响，无法证明这条知识一直保留着。')
sub('5.1 固定同一批题，再看它们的变化')
p('用上一轮三种顺序的日志，每轮只看排在最前面的 10 条，共有 30 条记录，涉及 26 道不同的题。先筛出第 10 步答对的记录，再看这些记录在第 20、50、100 步分别有多少答对。最后一列要求四个检查点全部答对。')
table(['编辑方法','第 10 步','第 20 步','第 50 步','第 100 步','四次都对'],[[r[k] for k in ['method','at10','at20','at50','at100','always']] for r in read('cohort')],[3.1,2.6,2.6,2.6,2.6,2.6])
p('MEMIT 在第 10 步答对了 30 条，到第 100 步还有 18 条答对，其中 16 条在四个检查点都答对。ROME 起初答对 29 条，到最后还有 16 条答对，其中 14 条在四个检查点都答对。两种方法各有 2 条记录在中间答错过，最后又答对了。')
sub('5.2 这组实验能说明什么')
p('前面只改两条时，原题看不出差距。加入更多修改后，最早一批题的表现明显下降。因此，正式评测应保留中间结果。即使两个方法最终分数相同，使用过程中答错的次数也可能不同。')
p('这里没有每一步的答案，无法确定第一次出错的准确时间。各方法在第 10 步留下的题数也不同，不能仅用最后一列给方法排名。逐条结果见 cohort_detail.csv。')

h('六、这些实验对综合 Benchmark 有什么用',True)
sub('6.1 把同一批题组织成不同的测试')
p('可以先建一个基础题库，每条题都记录原始模型、要改的内容、编辑程序能看到的样本，以及只供评分的测试样本。随后让同一条题出现在单次修改、连续修改和选择性撤销三个场景里。这样能判断一道题从什么时候开始出错。')
p('例如，模型刚把某个产品的开发方改成 IBM，马上问就答错，说明这次没有写进去。如果当时答对，后来改了其他题才答错，就要统计在后续丢失里。如果原题正确，但换一种说法就错，则要单独统计换问法的表现。')
sub('6.2 下一轮优先验证的两个问题')
p('第一，修改次数增加到多少时，短任务里看不到的差异才会出现？可以把同一道目标题固定在开头，后面分别追加 0、5、20、50、99 条更新。每次都从同一模型出发，短序列取长序列的前几条，并另做一组把目标题放在末尾的对照。')
p('第二，撤销一条修改，能否得到和当初跳过它一样的结果？可以对比直接相减和跳过重做在全部原题、改写题和旁题上的输出，同时记录保存权重的大小和撤销耗时。这样才能判断为了省去重做付出了什么代价。')
sub('6.3 本轮结果和复查方式')
p('本轮评测对象是固定的编辑程序及其修改后的模型，未测试 Agent。语言模型只用了 GPT-2 small 和筛选过的英文事实题，图像实验只用了小型卷积网络和人为制造的故障。两类任务分开报告，不合并排名。')
p('结果保存在 experiments/paired_v1。order_detail.csv 记录每题的位置和对错，pairs.csv 记录双题，undo.csv 记录每轮撤销，vision.csv 记录各模型各故障的图像结果。汇总表可以从逐题记录重新计算。')
p('在项目根目录使用本地 Python 环境，依次执行 python -m pilot.order_analysis、python -m pilot.paired、python -m pilot.vision_order 和 python -m pilot.paired_summary。前两项依赖上轮数据，图像实验使用已有的三个模型文件。')
doc.save(root/'模型权重编辑补充实验报告.docx')
