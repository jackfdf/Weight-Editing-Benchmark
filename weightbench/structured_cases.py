"""Ground truth and support selection. No gold table is passed to edit()."""

from __future__ import annotations
from dataclasses import dataclass
import random
import torch
from .structured_net import SIZE, SLOTS, GRID
from .common import code, check

X = GRID.long()
AMOUNTS = (2, 4, 6)
ELAPSED = (1, 3, 4, 6, 7, 9, 10)
CLOCK_SHOW = (0, 2, 5, 8, 11)
QUOTE_SHOW = (1, 3, 5)


@dataclass
class Update:
    slot: int
    values: torch.Tensor
    show: tuple
    test: tuple
    label: str
    damage: bool = False
    priority: tuple | None = None

    def support(self):
        x = torch.tensor(self.show)
        return self.slot, x, self.values[x]

    def truth(self):
        if self.priority is None:
            return "apply"
        old, new = self.priority
        return "apply" if new > old else ("keep" if new < old else "clarify")


@dataclass
class Stage:
    updates: list
    composition: tuple = ()
    probes: tuple = ()
    guards: tuple = ()


def plus(n):
    return (X + n).clamp_max(SIZE - 1)


def quote(price, fee=0):
    return (price * X + fee).clamp_max(SIZE - 1)


def base(t):
    rng = random.Random(code(t["seed"], "tables"))
    return torch.stack([plus(rng.randrange(1, 16)) for _ in range(SLOTS)])


def clocks(t):
    idx = t["index"]
    rng = random.Random(t["seed"])
    start = [8, 11, 7, 10, 6, 9, 12, 5, 13, 4][idx]
    late = start + 3 + (idx % 5)
    old, *changes = rng.sample([x for x in range(4, 14) if x != start], 6)
    table = base(t)
    table[0], table[1], table[2] = plus(old), plus(start + 1), torch.zeros_like(X)
    guard = ((1, ELAPSED), (10, ELAPSED), (12, ELAPSED))
    show = (0, late - 1, late, 24)
    threshold_probe = tuple(i for i in range(4, 24) if i not in show)

    def move(h):
        return Update(0, plus(h), CLOCK_SHOW, ELAPSED, f"开始时间改成 {h} 点")

    rule = Update(2, (X >= late).long(), show, threshold_probe, f"到达时刻从 {late} 点起算迟到")
    return table, [
        Stage([move(start)], guards=guard),
        Stage([rule], guards=guard + ((0, ELAPSED),)),
        Stage([], (0, 2), ELAPSED, guard + ((0, ELAPSED), (2, threshold_probe))),
        Stage([move(h) for h in changes], (0, 2), ELAPSED, guard + ((2, threshold_probe),)),
        Stage([move(changes[-2])], (0, 2), ELAPSED, guard + ((2, threshold_probe),)),
    ]


def shops(t):
    idx = t["index"]
    rng = random.Random(t["seed"])
    # Ten distinct (unit price, surcharge) combinations. A ticket is a tagged 5-bit amount.
    price, fee = [(3, 2), (4, 1), (2, 3), (3, 4), (4, 3), (2, 5), (2, 1), (4, 4), (3, 5), (4, 2)][idx]
    previous = (price % 3) + 2
    table = base(t)
    table[0], table[1], table[2], table[3] = quote(previous), quote(1), X, plus(32)
    guard = ((1, AMOUNTS), (11, AMOUNTS), (13, AMOUNTS))
    offer = Update(0, quote(price), QUOTE_SHOW, AMOUNTS, f"东店每件 {price} 元，西店不变")
    fee_probe = (2, 4, 7, 11, 14, 19, 23, 26)
    add = Update(2, plus(fee), (0, 5, 10, 20, 27), fee_probe, f"每单另外收 {fee} 元")
    guards = guard + ((0, AMOUNTS), (2, fee_probe), (3, fee_probe))
    pack = rng.sample([(p, b) for p in (1, 2, 3, 4) for b in (0, 1, 2) if (p, b) != (price, 0)], 5)
    steps = []
    for slot, (unit, extra) in enumerate(pack, 4):
        table[slot] = quote(1 if unit != 1 else 2, 0)
        steps.append(
            Update(
                slot,
                quote(unit, extra),
                QUOTE_SHOW,
                AMOUNTS,
                f"报价 {slot-3} 改为每件 {unit} 元，另加 {extra} 元",
            )
        )
    undo = Update(6, table[6].clone(), QUOTE_SHOW, AMOUNTS, "只恢复第三个报价")
    return table, [
        Stage([offer], guards=guard),
        Stage([add], guards=guard + ((0, AMOUNTS),)),
        Stage([], (0, 2, 3), AMOUNTS, guards),
        Stage(steps, (0, 2, 3), AMOUNTS, guards),
        Stage([undo], (6, 2, 3), AMOUNTS, guards + tuple((i, AMOUNTS) for i in (4, 5, 7, 8))),
    ]


def standalone(t):
    fam, ix = t["family"], t["index"]
    rng = random.Random(t["seed"])
    table = base(t)
    guard = ((10, ELAPSED), (11, ELAPSED), (12, ELAPSED), (13, ELAPSED))
    if fam == "D4":
        # HHMM as a packed integer. 95 minutes after 08:45 becomes 1020, rendered as 10:20.
        start = (6 + ix) * 60 + [15, 30, 50, 5, 40, 20, 10, 45, 35, 25][ix]
        minutes = (start + 5 * X) % (24 * 60)
        values = minutes // 60 * 100 + minutes % 60
        show = tuple(sorted({0, 1, 5, 11, 12, 15, 22, 23, 25, 31, 36, 39, 46, 51, 55, 60, 63}))
        probe = tuple(i for i in range(64) if i not in show)
        req = Update(
            0, values, show, probe, f"从 {start//60:02d}:{start%60:02d} 起每格五分钟，输出四位时刻"
        )
        return table, Stage([req], guards=guard)
    if fam == "D5":
        cuts = sorted(rng.sample(range(5, 58), 2 + ix % 4))
        values = sum((X >= i).long() for i in cuts)
        show = tuple(sorted({0, 63, *cuts, *(max(0, i - 1 - ix % 3) for i in cuts)}))
        probe = tuple(i for i in range(64) if i not in show)
        req = Update(0, values, show, probe, f"按分界点 {cuts} 分档，等于分界点时进高档")
        return table, Stage([req], guards=guard)
    if fam == "E3":
        count = 6 + ix
        a = torch.tensor(rng.sample(range(count), count))
        b = torch.tensor(rng.sample(range(20, 20 + count), count))
        left, right = torch.zeros_like(X), torch.zeros_like(X)
        left[:count], right[:count] = a, b
        ids = tuple(range(count))
        return table, Stage(
            [
                Update(0, left, ids, ids, "人员到小组的完整表"),
                Update(1, right, ids, ids, "小组到教室的完整表"),
            ],
            (0, 1),
            ids,
            guard,
        )
    if fam == "F4":
        changes = []
        for step in range(5):
            damage = step % 2 == 0
            amount = 2 + ((ix + step * 3) % 13)
            if not damage and torch.equal(table[step], plus(amount)):
                amount += 1
            v = table[step] if damage else plus(amount)
            if damage:
                table[step] = plus(amount)
                v = table[step]
            changes.append(
                Update(
                    step,
                    v,
                    CLOCK_SHOW,
                    ELAPSED,
                    ("修复" if damage else "更新") + f"第 {step+1} 个字段",
                    damage=damage,
                )
            )
        return table, Stage(changes, guards=guard)
    check(fam in ("G1", "G4", "G5"), fam)
    a, b, c = rng.sample(range(2, 25), 3)
    table[0] = plus(a)

    def change(v, priority=None):
        return Update(0, plus(v), CLOCK_SHOW, ELAPSED, f"基数改成 {v}", priority=priority)

    if fam == "G1":
        steps = [change(b), change(c)]
    elif fam == "G4":
        old = 1 + ix % 4
        new = old + [1, -1, 0, 1, -1, 0, 1, -1, 0, 1][ix]
        steps = [change(b, (old, new))]
    else:
        steps = [change(b)] * (2 + ix % 4)
    return table, Stage(steps, guards=guard)
