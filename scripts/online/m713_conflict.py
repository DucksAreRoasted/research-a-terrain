"""Compare pulse derivatives on identical recorded transitions, train split only."""

import numpy as np
import pandas as pd
import torch
from m711_teacher import ROOT as BANK
from m711_teacher import SOURCES, WINDOWS, H, propose, unit_direction
from m712_teacher import progress

ROOT = BANK.parent / "m713"


def measure(source):
    assert source[0] == "train"
    with np.load(BANK / f"{source[2]}.npz") as b:
        z = {
            k: torch.tensor(b[k], device="cuda")
            for k in ("raw", "nxt", "target", "prev", "cmd", "scan", "bad", "active")
        }
    t, j = (z["bad"] & z["active"]).nonzero(as_tuple=True)
    a = propose(source, z, t, j)
    b = propose(source, z, t, j, stage_utility=lambda s, c, r: progress(s, c, 0.0))
    rows = []
    for offset in WINDOWS:
        i = torch.arange(8, device=t.device)[:, None]
        start = (t - offset) // 5 * 5

        def pulse(g, start=start, i=i):
            return (
                g[start - t + H - 1 + i, torch.arange(len(j), device=t.device)]
                * torch.sin((i + 1) * torch.pi / 9)[:, :, None]
            ).sum(0)

        u, v = pulse(a), pulse(b)

        def cosine(y, u=u):
            return (unit_direction(u) * unit_direction(y)).sum(-1)

        rows.append(
            pd.DataFrame(
                {
                    "seed": source[2],
                    "lane": j.cpu(),
                    "before": offset,
                    "tracking": cosine(v).cpu(),
                    "mixed": cosine(2 * u + v).cpu(),
                    "risk_norm": u.norm(dim=-1).cpu(),
                    "track_norm": v.norm(dim=-1).cpu(),
                }
            )
        )
    return pd.concat(rows)


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True)
    d = pd.concat([measure(s) for s in SOURCES[:2]])
    d.to_csv(ROOT / "conflict.csv", index=False)
    print(d.describe(), (d[["tracking", "mixed"]] < 0).sum())
    print(d.groupby("before")[["tracking", "mixed"]].median())


def parameter_conflict():
    from m711_bank import env

    _, actor, *_ = env(SOURCES[0])
    head = actor.btp_head.requires_grad_(True)
    gradients = []
    for folder, suffix in [(BANK, "examples"), (BANK.parent / "m712", "track")]:
        data = [
            torch.load(
                folder / f"{s[2]}.{suffix}.pt", weights_only=True, map_location="cuda"
            )
            for s in SOURCES[:2]
        ]
        x, y = [torch.cat(v).flatten(0, 1) for v in zip(*data, strict=True)]
        gradients.append(
            torch.autograd.grad(-(head(x) * y).mean(), tuple(head.parameters()))
        )

    def flat(items):
        return torch.cat([v.flatten() for v in items])

    print("update cosine", torch.cosine_similarity(*map(flat, gradients), dim=0).item())
    print(
        "layers",
        [
            torch.cosine_similarity(a.flatten(), b.flatten(), dim=0).item()
            for a, b in zip(*gradients, strict=True)
        ],
    )


if __name__ == "__main__":
    parameter_conflict()
