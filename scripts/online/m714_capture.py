"""Recreate failure-side prefixes from saved starts, retaining full branch states."""

import gc
from copy import deepcopy

import numpy as np
import pandas as pd
import torch
import warp as wp
from m711_bank import ROOT as BANK
from m711_bank import env, frame, routes, unpack
from m713_blind import BLIND

PAST = BANK.parent / "m713"
ROOT = BANK.parent / "m714"
CASES = pd.read_csv(PAST / "stable_cases.csv")
COPIES = 12


def actors(cp, actor):
    other = deepcopy(actor)
    other.load_state_dict(
        torch.load(BANK / "distill.pt", map_location="cpu", weights_only=True)["ema"]
    )
    assert actor.single_frame and actor.linear_actions
    assert all(
        torch.equal(v, other.state_dict()[k])
        for k, v in actor.state_dict().items()
        if not k.startswith("btp_head.")
    )
    return actor, other


def actions(pair, state, e, prev, cmd, scan):
    obs = frame(state, e.joints.default, prev)
    return torch.stack(
        [p.transform(p.mean(obs[:, None], None, cmd, scan)) for p in pair], 1
    )


@torch.no_grad()
def capture(source):
    seed = source[2]
    cases = CASES.query("seed==@seed").copy()
    n = len(cases) * COPIES
    cp, actor, e, _, s = env(source, n)
    pair = actors(cp, actor)
    lanes = cases.lane.to_numpy()
    reg = (cases.m711 == "fail").to_numpy()
    with np.load(BANK / f"{seed}.npz") as z:

        def get(k):
            return torch.tensor(z[k][lanes], device=e.device).repeat_interleave(
                COPIES, 0
            )

        start = get("start")
        e.qpos.copy_(start[:, :36])
        e.qvel.copy_(start[:, 36:])
        e.route.copy_(get("route"))
        e.origins.copy_(get("origins"))
    e.tile.copy_(torch.tensor(lanes % 6, device=e.device).repeat_interleave(COPIES))
    warm = wp.to_torch(e.sim.wp_data.qacc_warmstart)
    warm.zero_()
    e.steps.zero_()
    idx = torch.tensor(reg, device=e.device).long().repeat_interleave(COPIES)
    rows = torch.arange(n, device=e.device)
    records = {}
    active = torch.ones(n, dtype=torch.bool, device=e.device)
    for t in range(1050):
        raw = e.state()
        if not t:
            torch.testing.assert_close(raw, start, rtol=0, atol=0)
        cmd = routes.command(unpack(raw), routes.snapshot(e))
        scan = s.observe(raw, e.steps, e.episode, t, command=cmd)
        prev = e.joints.from_controls(e.ctrl)
        act = actions(pair, unpack(raw), e, prev, cmd, scan)[rows, idx]
        w = warm.clone()
        _nxt, _, bad, end = e.step(act.clamp(-10, 10))
        for k, val in {
            "raw": raw,
            "cmd": cmd,
            "prev": prev,
            "warm": w,
            "bad": bad,
            "passed": e.passed,
            "active": active,
            "load": e.loads.mean(1),
            "act": act,
        }.items():
            if k not in records:
                records[k] = val.new_empty((1050, *val.shape))
            records[k][t].copy_(val)
        active &= ~(bad | end)
        e.qpos.copy_(torch.where(active[:, None], e.qpos, start[:, :36]))
        e.qvel.mul_(active[:, None])
        e.ctrl.copy_(
            torch.where(active[:, None], e.ctrl, e.joints.controls(e.joints.default))
        )
        warm.mul_(active[:, None])
    b = {k: v.cpu().numpy() for k, v in records.items()}
    stop = b["active"].sum(0)
    failure = (b["bad"] & b["active"]).any(0)
    timeout = ~(failure | (b["passed"] & b["active"]).any(0))
    ids = []
    for j, r in enumerate(cases.itertuples()):
        with np.load(BANK / f"recheck{'711' if reg[j] else '6'}_{seed}.npz") as old:
            ref = old["active"][:, r.lane].sum()
        want = timeout if r.m6 == "timeout" else failure
        group = np.arange(j * COPIES, (j + 1) * COPIES)
        a = group[(np.abs(stop[group] - ref) + 2000 * (~want[group])).argmin()]
        ids.append(a)
        print(seed, r.lane, ref, stop[a], want[group].sum(), flush=True)
        cases.loc[r.Index, ["reference", "stop", "matched", "copies"]] = [
            ref,
            stop[a],
            int(want[a]),
            want[group].sum(),
        ]
    cases.to_csv(ROOT / f"{seed}.csv", index=False)
    np.savez(
        ROOT / f"{seed}.npz",
        **{k: v[:, ids] for k, v in b.items()},
        route=e.route[::COPIES].cpu().numpy(),
        origins=e.origins[::COPIES].cpu().numpy(),
    )


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True)
    for source in BLIND:
        capture(source)
        gc.collect()
        torch.cuda.empty_cache()
