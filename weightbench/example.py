"""Minimal trusted plug-in. Demonstrates call signatures, not a competitive editor."""


def respond(kind, **r):
    import torch

    if kind == "rule":
        from weightbench.math_net import candidates

        return int((candidates(r["x"]) - r["y"]).square().mean(0).argmin())
    if kind == "diagnosis":
        from weightbench.vision import identify

        return identify(r["model"], r["features"], r["labels"], r["family"], "local")
    if kind == "vision":
        from weightbench.vision import solve

        return solve(
            r["family"],
            "local",
            r["weight"],
            r["features"],
            r["labels"],
            old=r["clean_features"],
            minority=r["minority"],
        )
    if kind == "priority":
        return (
            "apply"
            if r["offered"] > r["current"]
            else ("keep" if r["offered"] < r["current"] else "clarify")
        )
    if kind == "structured":
        from weightbench.structured_net import interpolate, coefficients

        e, w = r["encoding"][r["slot"]], r["weight"]
        objective = coefficients(interpolate(r["x"], r["y"]))
        return w + torch.outer(e / e.dot(e), objective - e @ w)
    if kind == "sequence":
        model, x, y = r["model"], r["x"], r["y"]
        ops = torch.full((1, len(x)), r["op"], device=x.device, dtype=torch.long)
        opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.0)
        for _ in range(6):
            opt.zero_grad(set_to_none=True)
            loss = torch.nn.functional.cross_entropy(model(x, ops).transpose(1, 2), y)
            loss.backward()
            opt.step()
        return model.state_dict()
    if kind == "language":
        key = r["key"]
        return key / key.dot(key), r["desired"] - r["residual"]
    raise NotImplementedError(kind)
