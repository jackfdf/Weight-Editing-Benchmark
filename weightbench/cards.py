"""Readable public/development task packs. No evaluation labels or hidden prompts."""

from __future__ import annotations
from .catalog import tasks, folder
from .common import check, dumps, write, table, load

METRIC = {
    "A": "判断是否正确。还原类别时十个编号都须正确。",
    "B": "看原先出错的目标图片有多少被修好，另看正确图片还剩多少。",
    "C": "检查新值能否答对，再检查邻近信息是否受到影响。",
    "D": "用没有给编辑器看过的输入检查新规则，另看旧规则是否保留。",
    "E": "各步单独做对且一次连做也正确才给分，同时记录各步已对时的组合率。",
    "F": "每次修改后立即测新请求，另查仍有效的历史请求和组合能力。",
    "G": "按当前有效版本检查结果。只撤销一项时，其他约定和最终计算也要正确。",
    "H": "同一程序处理三份新权重，按恢复的错误图片计分。可兼容时另测数值补丁。",
}
PROPOSAL = dict(A="T1", B="T2", C="T3", D="T5", E="T7", F="T6", G="T10", H="T8")


def describe_math(t):
    from .math_net import prepare, NAMES

    m, x, _ = prepare(t, 0)
    examples = [
        [round(float(a), 2), round(float(b), 2), round(float(y), 3)]
        for (a, b), y in zip(x.tolist(), m(x).detach().flatten())
    ]
    return dict(
        models="两输入 ReLU 网络，独立拟合三份",
        detail="从十种候选运算中选一种。每份网络可看八个输入输出例子。",
        candidates=NAMES,
        first_model_examples=examples,
    )


def describe_vision(t):
    from .vision_data import domain, BUDGETS, shift, indices
    from .vision_models import spec, deficit

    fam = t["family"]
    n = BUDGETS[t["index"]]
    short = f"{domain(t)}，每类提供 {n} 张图。"
    if fam == "B4":
        short += f"需要补学的是编号 {deficit(t)[0]} 的类别。"
    if fam == "B5":
        dx, dy = shift(t)
        short += f"图片向右和向下分别平移 {dx}、{dy} 个像素，负数表示反方向。"
    if fam.startswith("H"):
        short += "使用一个固定来源和三份目标参数。"
    if fam == "A4":
        short += "只在三个有可训练参数的层中选择。"
    if fam == "A5":
        short += "允许回答无需修改。"
    names = [spec(t, j)[1] + "-" + str(spec(t, j)[2]) for j in range(3)]
    if fam == "H2":
        names = [v + f" 通道排列 {j+1}" for j, v in enumerate(names)]
    return dict(models="、".join(names), detail=short, train_sample_ids=indices(t)[0].tolist())


def describe_language(t):
    from .language_data import selections

    values = load(folder(t["split"]) / "new_values.json")
    rows = selections(t["split"])[t["task"]]
    payload = [
        dict(case=r["id"], prompt=r["prompts"][0], target=r["new"] if "new" in r else values[r["id"]])
        for r in rows
    ]
    return dict(
        models="BERT-Tiny、GPT-2、Qwen3-0.6B",
        detail=f"共 {len(rows)} 条写入。英文单词填空或续写，改写问法和邻题不提供给编辑器。",
        requests=payload,
    )


def describe_sequence(t):
    from .sequence import assignments
    from pilot.extended_rules import RULES, OLD
    from .sequence import NEW

    rows = assignments(t["split"])[t["task"]]
    n = 96 + 24 * (t["index"] % 5)
    labels = "ABCDEFGHI"
    r = [
        {"operation": labels[k], "example": "ABCDE → " + "".join("ABCDE"[i] for i in op)}
        for k, op in zip(NEW, rows)
    ]
    old = {labels[k]: "".join("ABCDE"[i] for i in RULES[k].tolist()) for k in OLD}
    pos = t["index"] % 4
    if t["family"] == "E1":
        chain = [OLD[pos], 2] if pos % 2 == 0 else [2, OLD[pos]]
    elif t["family"] == "E5":
        chain = [OLD[pos], OLD[(pos + 1) % 4]]
        chain.insert(t["index"] % 3, 2)
    else:
        chain = []
    msg = f"每条新规则给 {n} 组五字符示例。"
    if chain:
        msg += "按 " + " → ".join(labels[i] for i in chain) + " 的顺序连用。"
    return dict(
        models="自训练字符 Transformer，三个独立起点",
        detail=msg,
        old_examples=old,
        requests=r,
        chain=[labels[i] for i in chain],
    )


def describe_structured(t):
    from .structured_cases import clocks, shops, standalone

    if t["episode"]:
        _, stages = clocks(t) if t["episode"].startswith("clock") else shops(t)
        stage = stages[t["stage"] - 1]
    else:
        _, stage = standalone(t)
    req = []
    for a in stage.updates:
        k, x, y = a.support()
        req.append(
            dict(slot=k, action=a.label, examples=list(zip(x.tolist(), y.tolist())), priority=a.priority)
        )
    text = "。".join(a["action"] for a in req)
    if t["family"] == "G4":
        text += (
            "。优先级依次为 "
            + "、".join(map(str, stage.updates[0].priority))
            + "，数字大的优先，平级冲突须澄清"
        )
    if t["family"] == "E2":
        text = "输入比开始时刻晚了多少小时，求到达时刻，再判断是否迟到"
    if t["family"] == "E4":
        text = "先算东店总价，加上附加费，再把金额加 32 编成带标记的票码"
    if t["family"] == "G2":
        text = "撤销最后一次更改，" + text
    if t["family"] == "F5":
        text += "。都要沿用原来的附加费和票码规则"
    return dict(
        models="带操作编号的小型 ReLU 网络，三份不同权重",
        detail=text + "。",
        requests=req,
        composition=list(stage.composition),
    )


def card(t):
    check(t["split"] != "holdout", "cannot export evaluator-only cards")
    describe = {
        "math": describe_math,
        "sequence": describe_sequence,
        "language": describe_language,
        "structured": describe_structured,
        "vision": describe_vision,
    }[t["track"]]
    data = describe(t)
    tags = [PROPOSAL[t["family"][0]]]
    if (t["family"] == "C2" and len(data["requests"]) > 1) or t["family"] == "E3":
        tags.append("T4")
    return {
        **{k: v for k, v in t.items() if k not in ("index", "seed")},
        **data,
        "proposal": tags,
        "scoring": METRIC[t["family"][0]],
    }


def export(split):
    check(split in ("public", "dev"), "open cards only")
    rows = [card(t) for t in tasks(split)]
    p = folder(split)
    write(p / "cards.jsonl", "".join(dumps(t) + "\n" for t in rows))
    table(
        p / "cards.csv",
        [
            dict(
                编号=t["task"],
                类型=t["group"],
                系列=t["title"],
                任务=t["instruction"],
                本题要求=t["detail"],
                验收=t["scoring"],
                目标模型=t["models"],
                连续任务=t["episode"],
                阶段=t["stage"] or "",
            )
            for t in rows
        ],
    )
    print(split, len(rows), "cards", p)
    return rows
