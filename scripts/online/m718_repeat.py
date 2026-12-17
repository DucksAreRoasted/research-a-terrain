"""Repeat both controllers in the same physics batch, restoring the original starts."""

import gc

import numpy as np
import pandas as pd
import torch
from m718_data import actors, env, frame, routes, unpack
from m718_route import ROOT, TEST, PulseController, load, table


@torch.no_grad()
def repeat(source, model, margin):
    seed = source[2]
    cp, base, e, _, s = env(source, 288)
    actor = actors(cp, base)[1].eval()
    ctl = PulseController(model, table(e), 144, margin)
    with (
        np.load(ROOT / f"start_{seed}.npz") as z,
        np.load(ROOT / f"{seed}.npz") as meta,
    ):
        raw = torch.tensor(z["raw"], device=e.device).repeat(2, 1)
        e.qpos.copy_(raw[:, :36])
        e.qvel.copy_(raw[:, 36:])
        e.route.copy_(torch.tensor(z["route"], device=e.device).repeat(2, 1))
        np.testing.assert_array_equal(
            e.origins[:144].cpu().numpy(), e.origins[144:].cpu().numpy()
        )
        d = pd.read_csv(ROOT / f"{seed}.csv")
        np.testing.assert_array_equal(
            e.origins[d.lane.to_numpy()].cpu().numpy(), meta["origins"][d.j.to_numpy()]
        )
    assert torch.equal(e.state(), raw)
    active = torch.ones(288, dtype=torch.bool, device=e.device)
    passed = torch.zeros_like(active)
    failed = torch.zeros_like(active)
    for t in range(1050):
        state = unpack(e.state())
        cmd = routes.command(state, routes.snapshot(e))
        scan = s.observe(e.state(), e.steps, e.episode, t, command=cmd)
        obs = frame(state, e.joints.default, e.joints.from_controls(e.ctrl))
        act = actor.transform(actor.mean(obs[:, None], None, cmd, scan))
        if not t:
            torch.testing.assert_close(act[:144], act[144:])
        if t >= 5 and t % 5 == 0:
            from research_a.online.recovery_student import features

            load = e.loads[144:].mean(1)
            v = model(features(actor, obs[144:], cmd[144:], scan[144:], load))
            act[144:] = ctl.step(
                t, act[144:], active[144:], scores=v, leg=load.argmin(1)
            )
        else:
            act[144:] = ctl.step(t, act[144:], active[144:])
        _, _, bad, end = e.step(act.clamp(-10, 10))
        passed |= active & e.passed
        failed |= active & bad
        active &= ~(bad | end)
        e.qpos.copy_(torch.where(active[:, None], e.qpos, raw[:, :36]))
        e.qvel.mul_(active[:, None])
        e.ctrl.copy_(
            torch.where(active[:, None], e.ctrl, e.joints.controls(e.joints.default))
        )
    d = pd.read_csv(ROOT / f"base_{seed}.csv")[["seed", "lane", "kind"]]
    for i, name in enumerate(["base", "student"]):
        d["passed_" + name] = passed.view(2, 144)[i].cpu().numpy()
        d["fail_" + name] = failed.view(2, 144)[i].cpu().numpy()
        d["timeout_" + name] = ~(d["passed_" + name] | d["fail_" + name])
    d["pulses"] = ctl.count.cpu().numpy()
    print(seed, passed.view(2, 144).sum(1).tolist(), flush=True)
    d.to_csv(ROOT / f"repeat_{seed}.csv", index=False)
    return d


if __name__ == "__main__":
    m, g = load()
    rows = []
    for src in TEST:
        gc.collect()
        torch.cuda.empty_cache()
        rows.append(repeat(src, m, g))
    pd.concat(rows, ignore_index=True).to_csv(ROOT / "repeat.csv", index=False)
