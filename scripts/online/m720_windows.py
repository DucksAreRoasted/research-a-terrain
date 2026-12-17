"""Rebuild physical forks from M7.16, unseen by the progress networks."""

import gc
import sys

import numpy as np
import pandas as pd
import torch
import warp as wp
from m714_report import transfers
from m718_features import BANK, TRAIN
from m720_routes import ROOT, actors, env, frame, routes, unpack

from research_a.online.progress import Tracker, load_progress


@torch.no_grad()
def fork(source, m):
    seed = source[2]
    d = pd.read_csv(BANK / f"{seed}.csv")
    n = 3 * len(d)
    cp, base, e, _, s = env(source, n)
    actor = actors(cp, base)[1].eval()

    def tensor(v):
        return torch.tensor(v, device=e.device)

    with np.load(BANK / f"{seed}.npz") as z:
        b = {k: tensor(z[k]) for k in z.files}
    j = tensor(d.j.to_numpy()).repeat_interleave(3)
    at = tensor(d.start.to_numpy()).repeat_interleave(3)
    e.origins.copy_(b["origins"][j])
    e.route.copy_(b["route"][j])
    e.tile.copy_(tensor(d.lane.to_numpy()).repeat_interleave(3) % 6)
    e.steps.copy_(at)
    raw = b["raw"][at, j]
    e.qpos.copy_(raw[:, :36])
    e.qvel.copy_(raw[:, 36:])
    e.ctrl.copy_(e.joints.controls(b["prev"][at, j]))
    wp.to_torch(e.sim.wp_data.qacc_warmstart).copy_(b["warm"][at, j])
    for lag in range(-200, 1, 5):
        idx = (at + lag).clamp_min(0)
        scan = s.observe(
            b["raw"][idx, j],
            (at + lag).masked_fill(at + lag < 0, 1),
            e.episode,
            200 + lag,
            command=b["cmd"][idx, j],
        )
    ctl = Tracker(m, n, e.device)
    ctl.age.fill_(5)
    ctl.hist.prev.copy_(b["load"][at - 6, j])
    for lag in range(-4, 0):
        ctl.hist.push(b["raw"][at + lag, j, 42:], b["load"][at + lag - 1, j])
    log = []
    for t in range(100):
        state = unpack(e.state())
        cmd = routes.command(state, routes.snapshot(e))
        if t:
            scan = s.observe(e.state(), e.steps, e.episode, 200 + t, command=cmd)
        obs = frame(state, e.joints.default, e.joints.from_controls(e.ctrl))
        load = e.loads.mean(1) if t else b["load"][at - 1, j]
        ref = ctl.step(t, actor, obs, cmd, scan, state[5], load)
        ref[::3] = cmd[::3]
        ref[1::3] = cmd[1::3]
        act = actor.transform(actor.mean(obs[:, None], None, ref, scan))
        if not t:
            torch.testing.assert_close(
                act[::3], b["act"][at, j][::3], atol=1e-4, rtol=0
            )
        nxt, _, bad, _ = e.step(act.clamp(-10, 10))
        log.append(
            torch.cat(
                [nxt[:, :1], e.loads.mean(1), bad[:, None], (ref - cmd)[:, :1]], 1
            )
        )
    z = torch.stack(log).cpu().numpy()
    assert np.isfinite(z).all()
    ok = (
        (z[:, :, 3].max(0) == 0)
        & (z[-1, :, 0] - z[7, :, 0] >= 0.2)
        & (transfers(z[8:, :, 1:3]) >= 3)
    )
    d["seed"] = seed
    d["base"] = ok[::3]
    d["placebo"] = ok[1::3]
    d["student"] = ok[2::3]
    d["intervene"] = np.abs(z[:, 2::3, 4]).max(0) > 0
    return d


if __name__ == "__main__":
    tag = sys.argv[1]
    m = load_progress(ROOT, "cuda", tag)
    out = []
    for source in TRAIN:
        gc.collect()
        torch.cuda.empty_cache()
        out.append(fork(source, m))
        pd.concat(out).to_csv(ROOT / f"windows_{tag}.csv", index=False)
