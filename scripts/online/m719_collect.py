"""Capture both normal and pre-failure decisions of frozen M7.11 on disjoint maps."""

import gc
from pathlib import Path

import numpy as np
import torch
from m718_data import actors, env, frame, routes, unpack

from research_a.online.recovery_split import History
from research_a.online.recovery_student import features

ROOT = Path("results/btp/m719")
TRAIN = (7221, 7222, 7223)
CAL = 7224


@torch.no_grad()
def collect(source):
    seed = source[2]
    cp, base, e, _, s = env(source)
    actor = actors(cp, base)[1].eval()
    active = torch.ones(144, dtype=torch.bool, device=e.device)
    parked = e.qpos.clone()
    hist = History(144, e.device)
    stop = torch.full_like(e.steps, 1050)
    failed = torch.zeros_like(active)
    passed = torch.zeros_like(active)
    records = []
    for t in range(1050):
        raw = e.state()
        state = unpack(raw)
        cmd = routes.command(state, routes.snapshot(e))
        scan = s.observe(raw, e.steps, e.episode, t, command=cmd)
        obs = frame(state, e.joints.default, e.joints.from_controls(e.ctrl))
        act = actor.transform(actor.mean(obs[:, None], None, cmd, scan))
        if t:
            load = e.loads.mean(1)
            h = hist.push(state[5], load)
            if t % 5 == 0:
                records.append(torch.cat([features(actor, obs, cmd, scan, load), h], 1))
        _, _, bad, end = e.step(act.clamp(-10, 10))
        stop[active & (bad | end)] = t + 1
        failed |= active & bad
        passed |= active & e.passed
        active &= ~(bad | end)
        e.qpos.copy_(torch.where(active[:, None], e.qpos, parked))
        e.qvel.mul_(active[:, None])
        e.ctrl.copy_(
            torch.where(active[:, None], e.ctrl, e.joints.controls(e.joints.default))
        )
    tick, lane = torch.where(torch.arange(5, 1050, 5, device=e.device)[:, None] < stop)
    x = torch.stack(records)[tick, lane]
    assert torch.isfinite(x).all()
    print(seed, len(x), passed.sum().item(), failed.sum().item(), flush=True)
    np.savez(
        ROOT / f"gate_{seed}.npz",
        x=x.cpu().numpy(),
        lane=lane.cpu().numpy(),
        t=((tick + 1) * 5).cpu().numpy(),
        stop=stop.cpu().numpy(),
        failed=failed.cpu().numpy(),
        passed=passed.cpu().numpy(),
    )


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True)
    for seed, level in zip((*TRAIN, CAL), (0.96, 0.98, 0.99, 0.97), strict=True):
        if not (ROOT / f"gate_{seed}.npz").exists():
            collect(("unseen", level, seed))
            gc.collect()
            torch.cuda.empty_cache()
