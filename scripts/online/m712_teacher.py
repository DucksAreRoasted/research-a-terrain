"""Identify sustained commanded-progress deficits. Verify actions with real dynamics."""

import gc

import numpy as np
import torch
from m711_teacher import (
    ROOT as BANK,
)
from m711_teacher import (
    SOURCES,
    env,
    local_gradient,
    new_model,
    verify,
)

from research_a.models.rollout import mv
from research_a.online.replay_adjoint import slow_windows

ROOT = BANK.parent / "m712"
H = 30


def progress(state, cmd, risk):
    v = mv(state[1].mT, state[3])[:, :2]
    return (
        -(v - cmd[:, :2]).square().sum(1)
        - 0.16 * (state[4][:, 2] - cmd[:, 2]).square()
        - 2 * risk
    )


def run(source):
    assert source[0] == "train"
    cp, actor, e, geo, _ = env(source)
    model = new_model(e.device, cp["config"]).eval().requires_grad_(False)
    actor.requires_grad_(False)
    model.load_state_dict(cp["model"])
    with np.load(BANK / f"{source[2]}.npz") as b:
        z = {
            k: torch.tensor(b[k], device=e.device)
            for k in (
                "raw",
                "nxt",
                "target",
                "prev",
                "cmd",
                "scan",
                "route",
                "origins",
                "bad",
                "active",
            )
        }
    t, j = slow_windows(z, H)
    idx = t + torch.arange(H, device=e.device)[:, None]
    prev = z["prev"][t, j]
    b = {k: z[k][idx, j] for k in ("raw", "nxt", "target", "scan", "cmd", "bad")}
    b["bad"] = b["bad"][..., None]
    grad, err = local_gradient(
        actor,
        model,
        geo,
        e.joints,
        e.feedback_reward,
        b,
        prev,
        H - 1,
        torch.zeros_like(prev),
        all_ticks=True,
        stage_utility=progress,
    )
    assert torch.isfinite(grad).all() and err < 0.001
    print(source, len(t), err.item(), flush=True)
    parts = []
    for ids in torch.arange(len(t), device=e.device).chunk((len(t) + 43) // 44):
        gc.collect()
        torch.cuda.empty_cache()
        result = verify(source, z, t[ids], j[ids], grad[:, ids], progress_starts=t[ids])
        parts.append([r.cpu() for r in result])
        print(source, "verified", len(ids), "kept", len(result[0]), flush=True)
    inputs, labels, choice, lane, travel, error, bad = [
        torch.cat(v) for v in zip(*parts, strict=True)
    ]
    print(
        "keep",
        len(lane),
        torch.bincount(lane % 6),
        "choices",
        torch.bincount(choice),
        "mean",
        travel.mean(0),
        error.mean(0),
        bad.sum(0),
        flush=True,
    )
    torch.save((inputs, labels), ROOT / f"{source[2]}.track.pt")
    np.savez(
        ROOT / f"{source[2]}.probe.npz",
        starts=t.cpu().numpy(),
        lanes=j.cpu().numpy(),
        travel=travel.numpy(),
        error=error.numpy(),
        failed=bad.numpy(),
        selected_lane=lane.numpy(),
        choice=choice.numpy(),
    )


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True, parents=True)
    for s in SOURCES[:2]:
        run(s)
        gc.collect()
        torch.cuda.empty_cache()
