"""Task identifiers, family descriptions and split/episode invariants."""

from collections import Counter, defaultdict
from .common import HOME, SPLITS, check, code, dumps, lines, salt, save, write

GROUPS = dict(
    zip(
        "ABCDEFGH",
        (
            "理解模型",
            "故障修复",
            "知识更新",
            "能力安装",
            "能力组合",
            "连续编辑",
            "撤销与冲突",
            "程序迁移",
        ),
    )
)
# The third column describes the actual evaluation unit, not the internal optimizer.
FAMILIES = {
    "A1": ("计算规则识别", "math", "看两数输入和网络输出，判定它实现的计算规则。"),
    "A2": ("标签还原", "vision", "找出十个输出编号实际代表的类别，整张对照表都要正确。"),
    "A3": ("漏训类别", "vision", "根据权重和少数已标注图片，判断训练时遗漏的类别。"),
    "A4": ("受损层定位", "vision", "从三层有参数的网络中找出被改动的一层。"),
    "A5": ("健康检查", "vision", "判断图片分类器是否需要修复，同时考查正常模型。"),
    "B1": ("类别错位", "vision", "交换或循环错位的输出行，检查正确类别能否恢复。"),
    "B2": ("参数清零", "vision", "重建被清零的分类权重，复查未受影响的图片。"),
    "B3": ("权重异常放大", "vision", "纠正若干分类行的异常增益，避免改坏其余行。"),
    "B4": ("少数类欠训练", "vision", "针对实际少训的类别补学，复查其他类别。"),
    "B5": ("输入平移", "vision", "用少量偏移图片修复，兼顾正常位置的识别能力。"),
    "C1": ("已知事实替换", "language", "在三个模型都命中旧答案的题上改写单词，另测两种问法。"),
    "C2": ("新信息写入", "language", "写入虚构档案，确认模型在写入前未命中新值。"),
    "C3": ("日程变动", "structured", "更改活动开始时刻，复查到场时间和未变的安排。"),
    "C4": ("同名分店", "structured", "只更新同名店的一家分店单价，保留另一家的报价。"),
    "C5": ("过期信息撤下", "language", "将已命中的旧答案改为约定的未知标记，检查是否还报旧值。"),
    "D1": ("字符操作", "sequence", "学习一条新的字符重排规则，对没见过的字符组合评分。"),
    "D2": ("数字运算", "structured", "安装结算加价规则，复查未展示的金额。"),
    "D3": ("条件判断", "structured", "给出时刻，学会判断是否已过指定界限。"),
    "D4": ("格式转换", "structured", "把分钟数转换为规定的钟面格式，按完整时间文本核对。"),
    "D5": ("自定义分类", "structured", "根据新分档规则给未展示的数值分类。"),
    "E1": ("两次字符重排", "sequence", "分开检查两个步骤，再只给原字符串考两步连用。"),
    "E2": ("计算后判断", "structured", "从活动开始时刻算出到场时间，再判断是否超时。"),
    "E3": ("两条事实串联", "structured", "给出人到小组、小组到教室的表，直接回答人在哪间教室。"),
    "E4": ("计算后排版", "structured", "由份数算出含附加费的金额，再输出带标记的票面编码。"),
    "E5": ("三次字符操作", "sequence", "检查三个单步都会时，一次连做能否得到同样的字符串。"),
    "F1": ("独立事实流", "language", "逐次更新不同对象，每步重测已写入的原题与邻题。"),
    "F2": ("同一日程多次更改", "structured", "同一活动连续改期五次，每次都按最新时刻复查。"),
    "F3": ("逐条新增技能", "sequence", "在同一个 Transformer 上连续安装五种字符操作。"),
    "F4": ("修复与更新交替", "structured", "交替修复被破坏的字段并更新其他记录，逐步复查。"),
    "F5": ("共用结算步骤", "structured", "陆续加入五种报价，所有报价沿用同一个结算和出票步骤。"),
    "G1": ("版本覆盖", "structured", "新版本替换旧版本，其他字段保持原值。"),
    "G2": ("撤销最近更改", "structured", "撤销日程的最后一次更新，其他规则仍然有效。"),
    "G3": ("撤销中间更改", "structured", "只撤销第三个报价，前后加入的报价和规则都需保留。"),
    "G4": ("请求冲突", "structured", "按预先给定的权限决定是否覆盖，平级冲突应请求澄清。"),
    "G5": ("重复请求", "structured", "重复下发完全相同的指令，检查答案和权重是否再变动。"),
    "H1": ("独立训练", "vision", "源程序冻结后，迁移至三份独立训练的同构网络。"),
    "H2": ("内部通道重排", "vision", "改变隐藏通道顺序，保持初始函数，比较程序与数值补丁。"),
    "H3": ("改变网络宽度", "vision", "在三种隐藏宽度上执行同一个分类修复程序。"),
    "H4": ("改变同族规模", "vision", "改变卷积网络深度和通道数，检查修复程序能否复用。"),
    "H5": ("跨架构", "vision", "把卷积分类器上的修复程序交给三份全连接网络。"),
}
CHAINS = {"clock": ("C3", "D3", "E2", "F2", "G2"), "shop": ("C4", "D2", "E4", "F5", "G3")}
SIZES = dict(zip(SPLITS, (2, 3, 5)))
SEEDS = (81, 82, 83)


def folder(split):
    check(split in SPLITS, "invalid split")
    return HOME / ("private/holdout" if split == "holdout" else split)


def classify(index):
    return "public" if index < 2 else ("dev" if index < 5 else "holdout")


def catalog(split, key):
    for family, (title, track, instruction) in FAMILIES.items():
        for idx in range(10):
            if classify(idx) != split:
                continue
            chain, stage = next(
                ((kind, steps.index(family) + 1) for kind, steps in CHAINS.items() if family in steps),
                ("", 0),
            )
            episode = f"{chain}-{idx+1:02d}" if chain else ""
            task = f"{family}-{idx+1:02d}"
            yield dict(
                task=task,
                family=family,
                title=title,
                group=GROUPS[family[0]],
                split=split,
                track=track,
                index=idx,
                episode=episode,
                stage=stage,
                instruction=instruction,
                seed=code(key, episode or task),
            )


def tasks(split):
    rows = lines(folder(split) / "tasks.jsonl")
    check(rows == list(catalog(split, salt(split))), "task list changed, rebuild or restore")
    return rows


def audit(rows):
    check(len({r["task"] for r in rows}) == len(rows) == 400, "duplicate or missing tasks")
    check(Counter(r["family"] for r in rows) == {k: 10 for k in FAMILIES}, "family counts")
    chains = defaultdict(list)
    for r in rows:
        if r["episode"]:
            chains[r["episode"]].append(r)
    check(len(chains) == 20, "episode count")
    for group in chains.values():
        ordered = sorted(group, key=lambda r: r["stage"])
        check(tuple(r["family"] for r in ordered) in CHAINS.values(), "incomplete chain")
        check(len({(r["split"], r["seed"]) for r in group}) == 1, "episode crosses splits")
    for split in SPLITS:
        part = [r for r in rows if r["split"] == split]
        check(Counter(r["family"] for r in part) == {k: SIZES[split] for k in FAMILIES}, split)
    return dict(
        tasks=len(rows),
        families=len(FAMILIES),
        episodes=len(chains),
        linked=sum(map(len, chains.values())),
        instances=len(rows) * 3,
        by_track=dict(Counter(r["track"] for r in rows)),
        by_split=dict(Counter(r["split"] for r in rows)),
    )


def build():
    all_tasks = []
    for split in SPLITS:
        rows = list(catalog(split, salt(split, create=True)))
        p = folder(split) / "tasks.jsonl"
        content = "".join(dumps(t) + "\n" for t in rows)
        if p.exists():
            check(lines(p) == rows, f"refusing to overwrite different tasks at {p}")
        else:
            write(p, content)
        all_tasks.extend(rows)
    counts = audit(all_tasks)
    save(HOME / "counts.json", counts)
    print(dumps(counts))
