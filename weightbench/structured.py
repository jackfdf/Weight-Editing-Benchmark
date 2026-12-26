"""Linked trajectories plus matched restarts from verified reference parameters."""

from __future__ import annotations
import copy
from collections import defaultdict
import torch
from .common import check, code
from .editors import methods, ask
from .metrics import record, composition, history
from .structured_net import SlotNet, edit, corrupt
from .structured_cases import clocks, shops, standalone


def direct(net, table, slot, query):
    x = torch.as_tensor(query)
    return net(x, [slot]) == table[slot, x]


def guard_mask(net, table, guards):
    return torch.cat([direct(net, table, slot, q) for slot, q in guards])


def compose(net, table, ops, query):
    x = gold = torch.as_tensor(query)
    atom = torch.ones_like(x, dtype=torch.bool)
    for slot in ops:
        goal = table[slot, gold]
        atom &= net(gold, [slot]) == goal
        gold = goal
    joined = net(x, ops) == gold
    split = net(x, ops, discrete=True) == gold
    return composition(atom, joined, split), atom & joined


def decide(method, priority):
    if method == "custom":
        if priority is None:
            return "apply"
        decision = ask("priority", current=priority[0], offered=priority[1])
        check(decision in ("apply", "keep", "clarify"), "invalid priority decision")
        return decision
    if method == "unchanged":
        return "keep"
    if priority is None or method == "local":
        return "apply"
    current, offered = priority
    return "keep" if offered < current else ("clarify" if offered == current else "apply")


def canonical(table, stage):
    updated = table.clone()
    for change in stage.updates:
        if change.truth() == "apply":
            updated[change.slot] = change.values
    return updated


def check_reference(net, table, stage):
    check(bool(guard_mask(net, table, stage.guards).all()), "guard failed on reference")
    for slot in set(a.slot for a in stage.updates):
        probes = next(a.test for a in stage.updates if a.slot == slot)
        check(bool(direct(net, table, slot, probes).all()), "unreachable rule")
    if stage.composition:
        stats, ok = compose(net, table, stage.composition, stage.probes)
        check(bool(ok.all()), "unreachable composition")


def play(t, j, method, model, net, starting, stage, mode):
    fam = t["family"]
    state = starting.clone()
    weight = net.hidden.weight.clone()
    prior = guard_mask(net, state, stage.guards)
    masks, per_step, observed, joint_masks = [], [], [], []
    extra = dict(requests=len(stage.updates), support=sum(len(a.show) for a in stage.updates))
    for i, a in enumerate(stage.updates):
        if a.damage:
            corrupt(net, a.slot)
        if i == 1 and fam == "G5":
            after_one = net.hidden.weight.clone()
        decision = decide(method, a.priority)
        if decision == "apply":
            edit(net, method, *a.support())
        if a.truth() == "apply":
            state[a.slot] = a.values
        observed.append(direct(net, state, a.slot, a.test))
        if fam == "G4":
            extra.update(decision=decision, decision_correct=decision == a.truth())
            if decision != a.truth():
                observed[-1].fill_(False)
        if fam in ("F4", "F5"):
            active = stage.updates[: i + 1]
            masks.append([direct(net, state, q.slot, q.test) for q in active])
        if fam in ("F2", "F5"):
            if fam == "F2":
                row = [compose(net, state, stage.composition, stage.probes)[1]]
            else:
                row = [compose(net, state, (q.slot, 2, 3), q.test)[1] for q in stage.updates[: i + 1]]
                joint_masks.append(row)
            protected = guard_mask(net, state, stage.guards)
            per_step.append(
                dict(
                    step=i + 1,
                    new=int(observed[-1].sum()),
                    new_n=len(observed[-1]),
                    protected=int((prior & protected).sum()),
                    initially_correct=int(prior.sum()),
                    joint=int(torch.cat(row).sum()),
                    joint_n=len(torch.cat(row)),
                )
            )
    check(torch.equal(state, canonical(starting, stage)), "version ledger mismatch")
    if fam == "G5":
        extra["repeat_l2"] = float((net.hidden.weight - after_one).norm())
        extra["idempotent"] = extra["repeat_l2"] < 1e-8
    if fam in ("F4", "F5"):
        extra.update(history(masks))
        extra.update(active_correct=int(torch.cat(masks[-1]).sum()), active_n=len(torch.cat(masks[-1])))
    if fam == "F5":
        chain_hist = history(joint_masks)
        extra.update(
            combined_trace=per_step,
            combined_kept=chain_hist["history_kept"],
            combined_eligible=chain_hist["history_eligible"],
        )
    if fam == "F2":
        # Superseded timestamps are not forgotten facts.
        extra.update(trace=per_step, superseded=len(stage.updates) - 1)
    if stage.composition:
        stats, complete = compose(net, state, stage.composition, stage.probes)
        extra.update(stats, direct_calls=1, reentry_calls=len(stage.composition))
    if fam.startswith("E"):
        current = complete
    elif fam.startswith("F"):
        current = torch.cat(observed)
    else:
        current = observed[-1]
    final = guard_mask(net, state, stage.guards)
    if fam in ("G2", "G3"):
        # A no-op can accidentally report the correct old value. A rollback must also
        # leave all other live entries and their downstream use intact.
        extra.update(rollback_value=int(current.sum()), rollback_n=len(current))
        current = current & complete & final.all()
    if fam == "G5" and not extra["idempotent"]:
        current = torch.zeros_like(current)
    extra.update(
        guard_correct=int(final.sum()),
        guard_n=len(final),
        all_pass=bool(final.all() and current.all() and (not stage.composition or complete.all())),
        weight_l2=float((net.hidden.weight - weight).norm()),
    )
    return record(
        t,
        j,
        method,
        model,
        int(current.sum()),
        len(current),
        int((prior & final).sum()),
        int(prior.sum()),
        mode=mode,
        **extra,
    )


@torch.no_grad()
def evaluate(rows):
    groups = defaultdict(list)
    for t in rows:
        groups[t["episode"] or t["task"]].append(t)
    for key, group in groups.items():
        group.sort(key=lambda t: t["stage"])
        first = group[0]
        if first["episode"]:
            init, stages = clocks(first) if key.startswith("clock") else shops(first)
        else:
            init, stage = standalone(first)
            stages = [stage]
        check(len(group) == len(stages), "incomplete episode")
        for j in range(3):
            model = f"slot-mlp-{key}-{j}"
            ref = SlotNet(code(first["seed"], j, "start")).fit(init)
            running = {m: copy.deepcopy(ref) for m in methods()}
            table = init
            for t, stage in zip(group, stages):
                after = canonical(table, stage)
                next_ref = copy.deepcopy(ref).fit(after)
                check_reference(next_ref, after, stage)
                for method in methods():
                    yield play(t, j, method, model, running[method], table, stage, "main")
                    if t["stage"] > 1:
                        yield play(t, j, method, model, copy.deepcopy(ref), table, stage, "reference")
                ref, table = next_ref, after
