"""TGI optimizer groups and schedules. Iterations are zero-based, including warm-up."""

import math

import torch


def tgi_optimizers(module, role, lr=2e-4):
    if role == "critic":
        return (torch.optim.Adam(module.parameters(), lr=lr),)
    if role not in ("actor", "world"):
        raise ValueError(role)
    actor = role == "actor"
    matrices, others = [], []
    for p in module.parameters():
        group = (
            matrices
            if p.ndim == 2 and min(p.shape) >= (128 if actor else 1)
            else others
        )
        group.append(p)
    return (
        torch.optim.Muon(
            matrices,
            lr=lr * (4 if actor else 1),
            weight_decay=0.0,
            adjust_lr_fn="match_rms_adamw",
        ),
        torch.optim.Adam(others, lr=lr, betas=(0.9, 0.95 if actor else 0.999)),
    )


def schedule(it, world, policy, base=2e-4):
    lr = base * (0.55 + 0.45 * math.cos(math.pi * min(it / 100_000, 1.0)))
    mult = 4.0 - 3.0 * min(it / 1700, 1.0)
    for opt in (*world, *policy.actor_opts, *policy.critic_opts):
        for group in opt.param_groups:
            group["lr"] = lr * mult if opt is policy.actor_opts[0] else lr
    return {"lr": lr, "actor_muon_lr": lr * mult}
