"""Generate the Chinese Word and Markdown reports directly from checked tables."""
import argparse
import csv
import json
from pathlib import Path

from docx import Document
from docx.oxml import OxmlElement as E
from docx.oxml.ns import qn
from docx.shared import Pt, Cm, RGBColor

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"experiments/extended_v1"
TABLES=OUT/"tables"
NAME="模型权重编辑 Benchmark 多模型扩展实验"
DR=Document()
MD=[]
BLACK=RGBColor(0,0,0)
LM={"bert-tiny":"BERT-Tiny","gpt2":"GPT-2","Qwen3-0.6B":"Qwen3-0.6B"}
VISION={"MNIST":"数字","FashionMNIST":"服饰","CIFAR10":"彩色图片"}
PRIMARY=("ROME","MEMIT")


def read(name):
    with (TABLES/(name+".csv")).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def row(name,**keys):
    x=[r for r in read(name) if all(r[k]==str(v) for k,v in keys.items())]
    if len(x)!=1:
        raise ValueError((name,keys,len(x)))
    return x[0]


def pct(v,n=1):
    return f"{float(v)/float(n):.1%}"


def num(v):
    return f"{float(v):.1f}".removesuffix(".0")


def style():
    sec=DR.sections[0]
    sec.page_width=Cm(21)
    sec.page_height=Cm(29.7)
    sec.left_margin=sec.right_margin=Cm(2.25)
    sec.top_margin=sec.bottom_margin=Cm(2.0)
    sec.footer_distance=Cm(1.0)
    for key,size,face,ls,before,after in [
        ("Normal",12,"宋体",20,0,6),("Title",19,"黑体",30,0,10),
        ("Heading 1",16,"黑体",25,0,9),("Heading 2",13,"黑体",22,6,5),
        ("Footer",10,"宋体",15,0,0)]:
        st=DR.styles[key]
        st.font.name="Times New Roman"
        st.font.color.rgb=BLACK
        st.font.size=Pt(size)
        st.font.bold=key.startswith("Heading") or key=="Title"
        fonts=st.element.rPr.rFonts
        for a in list(fonts.attrib):
            if "theme" in a.lower():
                del fonts.attrib[a]
        fonts.set(qn("w:eastAsia"),face)
        for el in st.element.xpath("./w:pPr/w:pBdr"):
            el.getparent().remove(el)
        st.paragraph_format.line_spacing=Pt(ls)
        st.paragraph_format.space_after=Pt(after)
        st.paragraph_format.space_before=Pt(before)
    footer=sec.footer.paragraphs[0]
    footer.alignment=1
    page=E("w:fldSimple")
    page.set(qn("w:instr"),"PAGE")
    footer._p.append(page)
    DR.core_properties.title=NAME
    DR.core_properties.author="Weight Editing Benchmark"


def p(text):
    par=DR.add_paragraph(text)
    par.paragraph_format.first_line_indent=Pt(24)
    MD.append(text)


def h(title,first=False):
    par=DR.add_heading(title,1)
    par.paragraph_format.page_break_before=not first
    MD.append("## "+title)


def sub(title):
    DR.add_heading(title,2)
    MD.append("### "+title)


def table(headers,rows,widths):
    entries=[headers,*rows]
    assert all(len(q)==len(widths) for q in entries)
    w=[16.45*z/sum(widths) for z in widths]
    t=DR.add_table(rows=0,cols=len(w))
    t.autofit=False
    border=E("w:tblBorders")
    for kind in ("top","bottom","insideH","left","right","insideV"):
        side=E("w:"+kind)
        side.set(qn("w:val"),"single")
        side.set(qn("w:sz"),"5" if kind in ["top","bottom"] else "3")
        side.set(qn("w:color"),"000000" if kind in ["top","bottom"] else "B3B3B3")
        border.append(side)
    t._tbl.tblPr.append(border)
    for c,width in zip(t.columns,w):
        c.width=Cm(width)
    lines=[]
    for j,record in enumerate(entries):
        tr=t.add_row()
        tr._tr.get_or_add_trPr().append(E("w:cantSplit"))
        if j==0:
            tr._tr.get_or_add_trPr().append(E("w:tblHeader"))
        for i,(c,content) in enumerate(zip(tr.cells,record)):
            c.width=Cm(w[i])
            a=c.paragraphs[0]
            a.alignment=0 if i==0 else 2
            a.paragraph_format.line_spacing=Pt(15)
            a.paragraph_format.space_after=a.paragraph_format.space_before=Pt(3)
            r=a.add_run(str(content))
            r.font.size=Pt(10.5)
            r.font.color.rgb=BLACK
            r.bold=(j==0)
        lines.append("| "+" | ".join(map(str,record))+" |")
        if j==0:
            lines.append("|"+"---|"*len(w))
    MD.append("\n".join(lines))
    space=DR.add_paragraph()
    space.paragraph_format.line_spacing=Pt(2)
    space.paragraph_format.space_after=Pt(4)


def intro():
    DR.add_paragraph(NAME,"Title").alignment=1
    MD.append("# "+NAME)
    h("一、同一道题，为什么有必要问很多次",True)
    p("假设有人让我们把 Office 2003 的开发公司从微软改成 Google。刚改完时模型给出 Google，全部工作结束时也给出 Google。这次修改算成功了吗？")
    p("下表是 GPT-2 的实际输出。这一轮由本地 ROME 编辑程序逐条改权重，顺序种子为 11。我们在每一步都回头问 Office 2003 的开发公司。表中的新答案是人为设置的测试目标，与真实产品信息无关。")
    table(["步数","本次修改的对象","本次目标","再问 Office 2003"],[
        ["63","Microsoft Office 2003","Google","Google"],
        ["72","Microsoft Office 2007","IBM","IBM"],
        ["73","Microsoft Office","Google","Google"],
        ["91","完成全部修改","—","Google"]],[1.7,6.5,3,4.8])
    p("第 72 步改的是另一个版本，2003 版的答案也跟着变了。为了查清这个变化，我们回到第 72 步之前，把 2007 版的目标改成 Google 再试一次。此时 2003 版仍答 Google。第 73 步也做了同样的对照，若指定 IBM，2003 版就继续答 IBM。")
    p("这个例子同时暴露出两件事。相似名称之间会发生干扰，下一条修改又可能恰好把旧题的答案带回来。只验收最后一次，会漏掉中途那次错误。")
    sub("这一轮还测了什么")
    p("语言模型部分比较了三个模型，检查写入位置、连续修改和两个版本互相覆盖的情况。规则部分让小型 Transformer 学新规则，再看旧规则还能否配合使用。图像部分用数字、服饰和彩色物体比较故障修复、顺序和跨模型复用。")
    p("所有修改都由事先写好的程序执行。没有让 Agent 自己写代码。结果说明这些测试能区分哪些行为，不能据此评价某个编程 Agent 的能力。配套网页默认打开上面的第 21213 号题。")


def language():
    h("二、模型是怎么被改动的，分数又是怎么算的")
    p("这次从 CounterFact 里取了 91 条英文事实。原先的筛选得到 191 条三个模型都答对的题，上一轮连续实验用了前 100 条，这次使用余下的 91 条。它们涉及 10 类关系和 48 个新答案。它们经过筛选，不能代表三种模型日常遇到的全部问题。")
    p("以 Office 2003 为例，程序给模型看一句没写完的话，再告诉它希望看到的答案。程序读取答题位置的内部数值，算出需要改变多少，接着更新模型最后一个前馈层的权重。修改完成后，测试程序不给提示答案，直接让模型填空或续写。")
    sub("2.1 同一批题，连续修改 91 次")
    p("第一种方法沿当前问题的特征直接写。第二种先看另外 1,024 个句子，尽量减少许多问题共有的特征对修改的影响。第三种再加一条要求，每改一道新题，都保留以前原题在该层的输出。下表是五种顺序的平均答对题数，满分为 91。")
    avg={(r["model"],r["method"]):r for r in read("lm_mean")}
    table(["目标模型","直接写入","降低共性影响","保护历史原题"],
          [[label]+[num(avg[k,m]["hit"]) for m in ("direct","decorrelated","protected")] for k,label in LM.items()],
          [4.4,3.4,4.3,4.3])
    sub("2.2 保护原题之后，换问法还能答对多少")
    table(["目标模型","原题 / 91","改写 / 182","旁题不变 / 455","额外对照不变 / 200"],
          [[label]+[num(avg[k,"protected"][f]) for f in ["hit","paraphrase","neighbor","control"]] for k,label in LM.items()],
          [3.6,2.2,2.6,3.6,4.5])
    p("原题满分符合第三种算法的设计。可是换两种说法再问，GPT-2 只命中 7 次。即使只看它原先答对的 88 条改写，也只有 7 条切换到了新答案。原题和改写测到的能力有明显差别。")
    p("旁题是数据集给出的相关问题，另有 200 条不参与拟合的背景题。保持原输出表示首选词没变，不保证原词正确。BERT 用掩码填空，另外两种直接续写，三者都只比较一个词元，不据此给通用能力排名。")


def location():
    h("三、对准产品名称修改，和对准答题位置有何差别")
    p("以“Office 2003 是哪家公司开发的”为例，模型读到产品名时有一组内部特征，读到整句话准备作答时又有一组。我们在同一层分别利用这两组特征算出权重改动，比较换个问法时模型是否还会给出指定答案。")
    p("每次只改一题，测完恢复原模型。每种位置先用较小的更新幅度试一次，看到部分原题写不进去后，又把可训练改动的尺度放大五倍重新跑了两组。这是补充对照。实际权重改动大小还会受提前停止和优化过程影响。")
    sub("3.1 同时看原题和两种改写")
    rec=[]
    for k,label in LM.items():
        for site,word in (("subject","主体"),("answer","答题处")):
            a=row("location",model=k,scale=1,site=site,mode="single")
            b=row("location",model=k,scale=5,site=site,mode="single")
            rec.append([label+" "+word,a["hit"],b["hit"],b["paraphrase"],b["stripped"],b["neighbor"]])
    table(["模型和位置","小幅原题","放大原题","改写","去前缀","旁题不变"],rec,[4.5,2.5,2.5,1.8,2.2,2.7])
    p("原题分母为 91。最后三列都对应放大后的设置，分母分别为 182、182 和 455。GPT-2 的两种位置都能改对 91 道原题，对准主体后，改写命中从 5 条增加到 42 条。BERT 的两组写入成功数不同，不能只凭改写数量判断哪种位置更好。")
    sub("3.2 为什么要去掉前缀再问一次")
    p("数据集有些改写先讲一件无关的事，再问产品由谁开发。我们保留主体、关系词和后面的句子，把开头无关的部分删掉。Qwen3 对准主体时，命中从 3 条变为 68 条。这是同一份权重、同一批题，只改变输入文本。")
    p("这说明题目的写法会显著影响分数。删去前缀有时也会让句子更像原题。正式评测应把干净改写和带干扰文字的改写分开，并人工检查语义。两列都不能单独代表模型的真实知识水平。")


def maintenance():
    h("四、连续修改时，哪些题曾经丢失过")
    p("这一组改用 GPT-2 内部更靠前的层。ROME 适配版主要改一层，MEMIT 适配版把修改分到三层。两者都看原题里的主体。每种方法把同样的 91 条题打乱五次，每完成一步就检查全部原题。")
    sub("4.1 答对过、一直答对和最后答对")
    rows=[]
    for m in PRIMARY:
        a=row("lm_mean",model="gpt2",method=m)
        rows.append([m]+[num(a[k]) for k in ("installed","always","returned","hit","strict")])
    table(["方法","刚写入答对","一直答对","错后恢复","最终答对","整组通过"],rows,[3,3,2.65,2.65,2.6,2.6])
    p("表中是每轮平均题数。一直答对要求从写入当步到结束都正确。错后恢复要求写入成功、中间出错、最后重新答对。一开始没写进去、后来才答对的题，也可能计入最终答对。越靠后写入的题，接受后续检查的次数越少。")
    p("整组通过要求最后原题和两条改写都答对，五条相关问题的输出都没变。这个条件很严格。455 次旁题检查中存在重复，也可能问到其他被改的对象。按文本去重并排除含编辑主体的题后，还保留 405 条，单独结果见 lm_mean.csv。")
    sub("4.2 后面再写同一个答案，会不会帮旧题答对")
    p("假设前面一道题要求输出 Google，后来又有一道题也要写入 Google。我们在后一道题写入前保存模型，分别写入 Google 和同类的另一个答案。其他条件都不动，比较前一道题的结果。两条分支只保留原计划那条继续往下做。")
    rows=[]
    for m in PRIMARY:
        a=row("branch_summary",method=m,before=0)
        rows.append([m]+[a[k] for k in ("n","factual","alternative","only_same","only_other")])
    table(["方法","原先答错","同答案后对","换答案后对","仅同答案对","仅换答案对"],rows,[2.7,2.5,2.8,2.8,2.8,2.8])
    a=row("branch_summary",method="MEMIT",before=0)
    p(f"以 MEMIT 为例，有 {a['only_same']} 次只有重复相同答案时旧题才重新答对。之前改错的题恢复了，可能只是因为新请求也希望输出这个词。一条新请求可能对应几条旧题，表里统计的是新旧题配对次数，不能视为相互独立的样本。")


def rollback():
    h("五、撤销历史修改，有两种不同的验收要求")
    p("假设一条更新发错了。有人希望这道题恢复最初的答案，有人希望模型变得像从来没接过这条请求一样。两者经常一致，但在一批相互影响的修改里，后面发生的事可能让结果不同。")
    p("我们从 91 步的终态出发，分别选择最后一条，以及后面又经历了 1、5、10、20、50 次修改的题。每轮六个位置，五轮共 30 个候选。只对当时写入成功、最后仍在生效的请求做下表的比较。")
    sub("5.1 从同一个终态出发，尝试三种撤销方式")
    p("直接相减是扣掉当时增加的权重。写回旧答案是再做一次编辑，要求它重新答原来的词。跳过重做则回到那次编辑之前，跳过要撤销的一条，把后面的请求重新执行。这给出了一个可以实际测量的参照。")
    rec=[]
    for m in PRIMARY:
        for k,label in [("subtract","直接相减"),("write_old","写回旧答案"),("replay","跳过重做")]:
            a=row("undo_active",model="gpt2",method=m,strategy=k)
            rec.append([m+" "+label,a["n"],a["restored"],a["joint"],a["three"],a["agree_all"]])
    table(["方法和操作","有效","恢复原题","恢复且无损","三问复原","与重做全同"],rec,[4.5,1.6,2.5,2.8,2.4,2.7])
    p("恢复且无损要求原题恢复、其他原本答对的编辑原题没有新增错误。三问复原单独检查撤销对象的原题及两条改写是否回到初始输出。最后一列要求 91 组共 728 次预测全部与跳过重做相同。")
    sub("5.2 为什么跳过重做也不保证答回原答案")
    p("即使从一开始就没有写入那条请求，其他 90 条仍可能改变它的回答。因此，若任务要求消除某次修改的影响，应拿跳过重做当参照。若任务要求恢复原答案，就直接检查原题及其改写。两种要求都合理，需要在出题时说明。")
    a=row("undo_active",model="gpt2",method="ROME",strategy="write_old")
    p(f"以 ROME 写回旧答案为例，{a['n']} 次中有 {a['restored']} 次恢复了原题，只有 {a['three']} 次让三种问法都回到初始输出。两种方法有效的题不完全相同。全部 30 个位置的结果见 undo_by_lag.csv。")


def versions():
    h("六、同一道题改了两次，能不能只撤掉已经过期的那次")
    p("沿用第 21213 号题。这一次不再碰 Office 2007，只改 Office 2003。原模型回答 Microsoft。第一次指定 Google，第二次指定 Adobe。这里有两件容易混淆的事，撤掉第二次应当回到 Google，撤掉第一次则应当保留 Adobe。")
    table(["在同一个起点上尝试的操作","希望看到","实际首选词"],[
        ["先写 Google，再写 Adobe","Adobe","Adobe"],
        ["减去最新一次写入 Adobe 的改动","Google","Google"],
        ["减去已过期的 Google 改动","Adobe","Microsoft"],
        ["回到原模型，只写 Adobe","Adobe","Adobe"]],[9.5,3.4,3.5])
    p("这是 ROME 适配版的一次实测。第二次改动是对已经写入 Google 的模型算出来的。如果直接把第一次的改动扣掉，第二次修改所依赖的起点也发生了变化。")
    sub("6.1 对 91 道题分别尝试两个顺序")
    rec=[]
    for method in PRIMARY:
        for order in ("AB","BA"):
            r=row("version_active",method=method,order=order)
            rec.append([method+" "+order,r["n"],r["after"],r["clean_latest"],r["latest_undo"]])
    table(["顺序","两次均成功","删旧后保住新词","只重做最新请求","删最新后八问复原"],rec,[3,2.7,3.6,3.4,3.8])
    p("A 是原题指定的新词，B 是从同一类关系挑出的另一个词。AB 与 BA 是同一批题的两个方向。表中只保留两次写入当时都命中的记录。删旧一列看扣掉第一步改动后是否仍答第二个词，最后一列检查扣掉第二步后八条提示的输出是否全部与第一步结束时相同。")
    sub("6.2 哪些情况需要单独检查")
    p("不同词有时指相近概念，部分候选词也不够自然。因此又单独看了所在国家、国籍和母语三类。按 AB 顺序，39 条有效记录中直接删旧后，ROME 保住 28 条新答案，MEMIT 保住 19 条。两个顺序复用同一批题，不能算成 182 道不同的题。")
    p("这组测试只有连续两次修改。第五节测的是中间还夹着其他请求的情况。实际系统若支持删除一条旧记录，最好明确保留哪些更新，再用跳过旧记录的重做结果核对。")


def rules():
    h("七、明明两步都会做，为什么连起来就错了")
    p("这一组把知识问答换成字母重排。给小型 Transformer 五个不同字母，规则 A 和 B 分别规定怎样调换位置。模型在训练时看到输入和正确结果。判分要求五个位置都正确，错一个也算错。")
    p("下面是训练种子 201 的一条测试记录。模型先学会 A 和 B，再学一条把字母倒过来的规则 C。学习 C 时，它只把以前的操作拆开复习。我们把同一道题交给它两次。")
    table(["测试方式","输入","中间结果","最终输出","结果"],[
        ["分别执行 A 和 B","ACFEG","AEFGC","EAGCF","正确"],
        ["内部连续执行 A 和 B","ACFEG","不输出字母","EAFCF","错误"],
        ["改为组合复习后连续执行","ACFEG","不输出字母","EAGCF","正确"]],[6.4,2.2,3.2,2.5,1.9])
    p("分开做时，第一步输出的字母串会被重新读入。连起来做时，模型直接把第一步的内部数值传给第二步。第一步能读出正确字母，并不保证第二步能直接用好这些内部数值。两种调用方式本来就不同，测试时应当同时保留。")
    sub("7.1 先让各组学习同样多的新规则")
    p("第一轮用五个训练种子，每个模型测试 960 个输入和两个执行方向。9,600 条记录中，学习 C 前有 9,565 条分开做和连起来做都正确。我们追踪这批记录，训练结束时四组在 C 的测试上都达到 100%。")
    rec=[]
    for k,label in [("only","只学 C"),("atomic","加单项复习"),("combined","加组合复习"),("mixed","单项和组合交替")]:
        z=row("rules_end",arm=k)
        rec.append([label,z["retained"],z["combo_loss"],z["atomic_loss"]])
    table(["学习 C 时的安排","两种都对","仅组合失效","至少一步失效"],rec,[6,3.2,3.5,3.7])
    p("结果很明显，但这一轮复习一个组合要执行两步，复习一个单项只用一步，而且没有专门照顾其他旧规则。所以又做了下一页的等量对照。")


def controlled():
    h("八、复习同样多的操作，结论还成立吗")
    p("第二轮换了五个训练种子，增加对旧规则 D、E 的检查。每一步训练都给 64 个相同的新规则样本，四组复习 A、B、D、E 各 32 次，共 128 次旧操作。分开组把中间的正确字母交给下一步，组合组一直在内部传递。各组的运算次数对齐，监督位置和实际耗时仍不同。")
    table(["复习方式","两种都对","仅组合失效","至少一步失效"],[
        [label]+[row("matched_end",arm=k)[f] for f in ("retained","combo_loss","atomic_loss")]
        for k,label in [("split","全部拆成单项"),("joined","复习原来的组合"),("partners","换一个搭档练组合"),("blend","单项和组合各一半")]],
        [6,3.1,3.6,3.8])
    p("这次符合起始条件的是 9,594 条。分开复习组有 3,502 条仍会每个单项，但组合失效，占 36.5%。五个训练种子分别出现 465、882、584、648 和 923 条。换搭档组复习的是 A 与 D、B 与 E 等搭配，测试仍问 A 与 B。")
    sub("8.1 再换五套不同的规则")
    p("为了检查是不是恰好选到一对特殊规则，又重新抽取五套不同的位置变换。每套用三个种子重新训练，输入切分沿用前面的设置。下表只追踪学 C 前已经通过的题，列出后来分开能做对、连起来做错的次数。")
    rec=[]
    for i in range(1,6):
        a=row("pack_by_family",pack=i,arm="split")
        b=row("pack_by_family",pack=i,arm="joined")
        rec.append([f"第 {i} 套",a["initial"],a["combo_loss"],b["combo_loss"],pct(a["C_min"])+" / "+pct(b["C_min"])])
    table(["规则","起始合格","单项复习后","组合复习后","两组最低 C 准确率"],rec,[2.4,2.7,3.2,3.2,4.9])
    a=row("pack_overall",arm="split")
    b=row("pack_overall",arm="joined")
    p(f"五套任务合计 {int(a['initial']):,} 条起始合格记录。单项复习后有 {int(a['combo_loss']):,} 条仅组合失效，占 {pct(a['combo_loss'],a['initial'])}。组合复习后只有 {b['combo_loss']} 条仅组合失效，另有 {b['atomic_loss']} 条单项也出错。记录共享模型和输入，五套规则的结果方向一致。")
    p("两步答对也不能直接推到五步。第二轮组合组在 9,600 条两步题上都能连续答对，但在五步题上只答对 4,771 条。五步是更长的新组合，不能把其中所有错误都解释成遗忘。这里用的是人造规则，能否推广到自然语言推理仍需另测。")


def windows():
    h("8.2 如果只看训练结束的分数，会漏掉什么")
    p("第八节有一组看起来十分理想。把单项和组合各复习一半，训练结束时，原来通过的 9,594 条记录全部通过。可是如果第 10 步就要用这个模型，当时只有 6,155 条还能通过。最后的满分没有告诉我们，这段时间里哪些能力暂时用不了。")
    p("我们回到第二轮的五个模型，学习 C 前检查一次，学习中和结束时再检查 11 次。每次都看两个单项和一次完成的组合。若在同一检查点第一次发现单项和组合都错了，就记入同次发现，不能判断谁先失效。")
    labels=[("split","单项复习"),("joined","原组合复习"),("partners","换搭档复习"),("blend","各复习一半")]
    table(["复习方式","组合先错","单项先错","同次发现","始终通过","最后通过"],
          [[label]+[row("matched_windows",step=0,arm=k)[c] for c in
            ("combo_first","atomic_first","same_check","always","at_end")] for k,label in labels],
          [3.6,2.6,2.6,2.6,2.6,2.6])
    p("单项复习组有 5,029 条先观察到组合错误，824 条先观察到单项错误。另有 2,892 条第一次发现错误时两边都错了。这组结果限于所测的规则和检查间隔，不能确定两个检查点之间具体哪一步先错。")
    sub("8.3 等新规则学稳以后再看")
    p("上表包含训练早期的波动。我们又做了一次事后分析，找到四组、五个种子在验证集上对 C 的正确率都达到 99% 且此后都维持在该线以上的最早共同检查点，即第 120 步。只看这个时间点及之后的六次检查，结果如下。")
    table(["复习方式","第 120 步通过","六次都通过","当时通过后来错过","最后通过"],
          [[label]+[row("matched_windows",step=120,arm=k)[c] for c in
            ("at_start","always","later_lost","at_end")] for k,label in labels],
          [3.5,3.1,2.8,4.4,2.7])
    p("各复习一半的组中，第 120 步仍通过的 9,528 条里，后来只有 3 条出过错。单项复习组则有 1,175 条。实际应用如果只发布最终模型，应把训练中的暂时错误和发布后的错误分开。连续在线更新时，才需要特别关注每一个可用版本。")


def repair():
    h("九、修复图片分类器，需要给多少张示例")
    p("我们重新训练了 18 个图像模型。三套数据分别是手写数字 MNIST、服饰 FashionMNIST、彩色物体 CIFAR-10。每套训练三份卷积网络和三份全连接网络，后面分别简称 CNN 和 MLP。每个数据集预留每类 100 张图片，专门供程序判断和修改，另用官方测试集的 1 万张图片评分。")
    p("我们故意把分类器最后的几行换位置。例如把数字 3 和 8 的输出互换，或让三类按顺序错到下一类。只会把两个类别互相换回去的程序，没法一次处理三类循环错位。全局匹配会把十类放在一起，看怎样重新安排才能让最多的示例回到正确类别。")
    sub("9.1 不同示例数量下，全局匹配完全恢复原权重的次数")
    rec=[]
    for d,label in VISION.items():
        for arch in ("cnn","mlp"):
            rec.append([label+" "+arch.upper()]+[row("repair_summary",domain=d,arch=arch,
                method="matching",n_per_class=n)["exact"] for n in (1,2,5,10,20,50)])
    table(["数据和网络","1 张","2 张","5 张","10 张","20 张","50 张"],rec,[4.3,1.9,1.9,1.9,2.1,2.1,2.1])
    p("每列是每一类给多少张。每格共有 75 次尝试，来自三份模型、五次抽样、五种故障。五种故障包括两种单对交换、两对同时交换、三类循环和四类循环。同一份模型反复使用，不是 75 份不同模型。")
    sub("9.2 健康模型会不会被误改")
    p("在 CIFAR-10 的 MLP 上，每类给 5 张时，按票数匹配只修好 20/75 组，15 次无故障对照里又误改了 11 次。如果改用模型给各类别的分数做匹配，修复变为 45/75，误改变为 6/15。示例数量和模型本身的辨别能力都会影响判断。")
    p("另设一种故障，把一行直接覆盖成另一行的副本。只允许交换位置时，已经丢失的那行无法复原。检查重复行就能识别这个人为构造的情况。如果允许重新训练，就不能据此判断问题无解。")


def shifts():
    h("十、先修标签，还是先让模型适应新图片")
    p("图像模型有两项工作。第一项把认反的类别修回来，第二项让模型能认出向右平移 4 个像素的图片。适应程序用每类 10 张图片算出最后一层应怎样调整，要求原图的分类得分尽量保持不变，实际只使用算出的改动的一半。这个设置沿用上一轮数字实验。")
    p("这里的修复程序沿用上轮的两两交换规则，只测试两种单对交换。每份模型用五次不同抽样。表中是三份模型、两种故障和五次抽样的平均准确率。前三列都在向右挪了 4 个像素的测试图上打分。")
    rec=[]
    for d,label in VISION.items():
        for arch in ("cnn","mlp"):
            find=lambda k:row("shift_summary",domain=d,arch=arch,order=k)
            before,first,last=find("A"),find("AD"),find("DA")
            rec.append([label+" "+arch.upper(),pct(before["acc4"]),pct(first["acc4"]),pct(last["acc4"]),
                        pct(before["acc0"]),pct(first["acc0"])])
    table(["数据和网络","仅修复","先修复","后修复","仅修复原图","先修复原图"],rec,
          [3.9,2.2,2.2,2.2,2.9,3.0])
    sub("10.1 两种顺序的差距，和实际有没有收益")
    p("18 份模型分别把抽样和两种故障取平均，右移图都是先修复的得分更高。数字 CNN 从后修复的 78.4% 提高到先修复的 86.8%，差约 8.4 个百分点。")
    p("换到彩色物体 CNN，只修复就有 66.0%，再适应后变为 66.8%。与此同时，原图准确率从 76.4% 降到 73.7%。若只问先做什么，容易漏掉更加实际的问题，这一点偏移图收益是否值得付出原图损失。")
    sub("10.2 右移训练能否帮到左移图片")
    p("数字 CNN 在右移图上改善明显，左移 4 个像素时却从 62.2% 降到 60.0%。正式题库可以同时保留原图、训练时见过的偏移和没见过的反方向偏移，分别记录得失。对一个方向有效，不能默认对所有位置都有效。")


def transfer():
    h("十一、旧模型的修复程序和权重补丁，能一起搬走吗")
    p("假设一个程序发现第 3 和第 8 行需要互换。我们可以把它改动的具体数值保存下来，也可以把判断哪几行出错、再重新计算改动的过程保存下来。前一种叫数值补丁，后一种是修复程序。模型换版本之后，两者可能得到完全不同的结果。")
    sub("11.1 先做一个行为不变的对照")
    p("我们把最后一组隐藏单元重新排序，同时把连接它们的分类层列做相应调整。18 份模型共检查 18 万次原图预测，没有一张改变类别。随后制造同一种交换故障，测试旧补丁能否继续用。")
    p("使用预先固定的一组示例后，来源模型中有 16 份能被程序正确修复。下表只从这 16 份出发。每份有一个重排版本和两个独立训练的同架构目标。前两列要求还原目标模型原有的权重，后两列只要求 1 万张测试图片全部恢复到目标原先的输出。")
    rec=[]
    for k,label in [("raw","直接加旧补丁"),("aligned","对齐隐藏单元再加"),("fixed_swap","固定交换 3 和 8"),("program","重跑修复程序")]:
        a,b=[row("transfer_valid",kind=t,fault="swap38",method=k) for t in ("permuted","independent")]
        rec.append([label,a["exact"]+"/16",b["exact"]+"/32",a["perfect_behavior"]+"/16",b["perfect_behavior"]+"/32"])
    table(["做法","重排权重","新模型权重","重排行为","新模型行为"],rec,[4.6,2.7,3.1,2.8,3.2])
    p("对齐方法比较同一批样本在两个模型上的内部响应，用响应相近的单元做匹配。重排后有 16 份恢复了测试行为，却只有 8 份恢复了原权重。有限样本可能分不清很少被激活的单元。")
    sub("11.2 固定交换为什么也能满分")
    p("表里给新模型制造的故障恰好还是 3 和 8。把故障换成 6 和 9，固定交换在 32 个迁移方向上一次也未完全修好，重跑程序则修好 30 次。健康模型上，重跑程序也有 2 次误改。这 32 个方向会重复使用目标模型，应按目标和故障分别核查。")
    p("这次直接搬运数值只测试了形状相容的模型。跨结构时测试的是同一段程序能否重新计算改动。")


def closing():
    h("十二、怎样把这些实验做成综合 Benchmark")
    p("建议保留原方案的任务类型，每道基础题再生成几种测试情境。例如 Office 2003 可以单独修改，可以和 2007 版一起改，可以改完后换种问法，也可以发布第二个版本再要求撤销旧记录。同一主体的所有变体应留在同一个数据划分内。")
    sub("12.1 最值得继续研究的三个问题")
    p("第一，模型在维护过程中有多长时间给错答案？每次记录刚写入是否成功、第一次出错的位置、出错持续了几步以及有没有恢复。用相同的历史状态分别尝试同答案和不同答案的后续更新，能进一步判断恢复是否和后来那条题有关。")
    p("第二，单项保留和组合保留何时分开？把新规则的学习水平、旧操作出现的次数和评测输入固定住，再测试两个单项、一次完成两步、拆成两次调用，以及没在训练中见过的三步和五步。需要同时报告起始时有多少题本来就会。")
    p("第三，应该保留的是具体权重、对外行为，还是一段能重复使用的修改程序？可以在隐藏单元重新排列的等价模型、独立训练的模型以及故障内容发生变化的模型上分别做测试。要求恢复哪一种结果，应在评测前写进任务说明。")
    sub("12.2 从预实验走向正式题库")
    table(["题库部分","本轮已经能做","下一批优先补什么"],[
        ["识别与修复","错位、无故障、重复行","更真实的局部误分类"],
        ["知识更新","单题、多题、连续更新","多词答案和人工复核的改写"],
        ["能力组合","两步、三步、五步","自然语言规则和未见规则搭配"],
        ["撤销与迁移","版本覆盖、同架构重算","更长版本链、不同模型规模"]],[3.3,6.1,7.0])
    p("现阶段可以先保留几张独立成绩表。把修好一行权重、答对一个词和完整执行一串规则直接平均，难以解释高分是怎么来的。正式发布前需要另留从未参与选参的主体、规则和目标模型，并对任务权限和计算预算做统一规定。")
    p("本轮没有评测 Agent，也没有对完整大语言模型的自然语言推理给出结论。这里提出的研究问题来自实验观察，是否构成新的学术贡献还需要逐项与已有工作对照。")


def methods():
    h("附录　数据、修改方式与复查入口")
    sub("语言模型")
    p("原题、两条改写和五条相关提示沿用本地 CounterFact 记录。新旧词在三个分词器下均为不同的单词元。三种模型都使用原始权重和英文提示。Qwen3 未套聊天模板。连续顺序的随机种子为 11、22、33、44、55。五次顺序只改变排列，不增加独立题数。")
    p("第二节修改最后一个前馈层的输出矩阵。先缓存输入特征和归一化前的状态，再求能令目标词领先的改动。保护历史原题的方法让后续增量在先前原题的输入上为零。第一种顺序用三种方法、三个模型各重跑 1,110 条输入，9,990 次首选词与缓存计算全部一致。")
    p("第三节分别修改 BERT、GPT-2 和 Qwen3 从 1 开始计数的第 1、6、14 个块。先根据主体末词元或答题位置确定改动方向，再用 Adam 优化至多 24 步。第四至六节使用本地适配的 ROME 和 MEMIT，沿用之前的参数，不代表论文官方复现成绩。")
    sub("规则和图像")
    p("字符网络有两层共享 Transformer 编码器，共 17,928 个参数。五个不同字母从八个字母中选取。按字母集合拆分为 5,040 条训练输入、720 条验证输入和 960 条测试输入。重排不改变字母集合，所以测试输入和中间串均不会出现在训练集合中。每份新规则训练 480 步。")
    p("图像模型的三个种子为 81、82、83。每次从预留图片中抽示例，抽样种子为 201 至 205。不同数量的样本采用嵌套抽样。分类器修复核对行的对应关系，数值补丁比较允许浮点舍入误差。迁移实验固定使用抽样种子 201，每类 10 张。")
    sub("从哪里查看一条结果")
    p("报告同目录的网页可离线查看每一步的首选词。tables 文件夹中，lm_items.csv 对应逐题变化，version_pairs.csv 对应版本覆盖，matched_events.csv 对应组合首次失效，repair_summary.csv 和 transfer_rows.csv 对应图片修复与迁移。代码与重跑顺序见项目的复现实验说明。")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--preview",action="store_true")
    args=parser.parse_args()
    if not args.preview:
        assert len(read("lm_runs"))==55 and len(read("version_pairs"))==364
        assert len(read("pack_runs"))==30 and len(read("transfer_checks"))==18
        assert all((OUT/"checks"/(name+".json")).exists() for name in ("vision","rules","language"))
    style()
    for fn in [intro,language,location,maintenance,rollback,versions,rules,controlled,windows,repair,shifts,transfer,closing,methods]:
        fn()
    path=(ROOT/".report"/"extended_preview") if args.preview else (OUT/NAME)
    path.parent.mkdir(exist_ok=True,parents=True)
    DR.save(path.with_suffix(".docx"))
    path.with_suffix(".md").write_text("\n\n".join(MD)+"\n",encoding="utf8")
    print(path,len(DR.tables))
