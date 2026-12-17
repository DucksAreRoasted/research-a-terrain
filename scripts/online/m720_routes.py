"""Paired command tracking and full-route outcomes on fixed maps."""

import gc
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from m718_data import ROOT as PRIOR
from m718_data import actors, env, frame, routes, unpack

from research_a.online.recovery_split import History
from research_a.online.recovery_student import features

ROOT = Path("results/btp/m720")
N = 144


@torch.no_grad()
def run(seed, tag, rep):
    source = ("unseen", (0.96, 0.98, 0.99, 0.97)[(seed - 1) % 4], seed)
    dev = tag == "probe"
    file = (PRIOR if 7211 <= seed <= 7214 else ROOT) / f"start_{seed}.npz"
    if not file.exists():
        _, _, e, _, _ = env(source)
        np.savez(file, raw=e.state().cpu().numpy(), route=e.route.cpu().numpy())
        del e
        gc.collect()
        torch.cuda.empty_cache()
    labels = (
        ["base", "low", "high"]
        if dev
        else (["base", "veto", "brake"] if tag == "screen" else ["base", tag])
    )
    k = len(labels)
    n = N * k
    cp, base, e, _, s = env(source, n)
    actor = actors(cp, base)[1].eval()
    with np.load(file) as z:
        raw = torch.tensor(z["raw"], device=e.device).repeat(k, 1)
        e.qpos.copy_(raw[:, :36])
        e.qvel.copy_(raw[:, 36:])
        e.route.copy_(torch.tensor(z["route"], device=e.device).repeat(k, 1))
    assert torch.equal(raw, e.state()) and torch.equal(
        e.origins, e.origins[:N].repeat(k, 1)
    )
    active = torch.ones(n, device=e.device, dtype=torch.bool)
    passed = torch.zeros_like(active)
    failed = torch.zeros_like(active)
    hist = History(n, e.device)
    gains = (
        raw.new_tensor([0.0, 0.1, 0.2] if dev else [0.0] + [1.0] * (k - 1))
        .roll(rep)
        .repeat_interleave(N)
    )
    if not dev:
        from research_a.online.progress import Tracker, load_progress

        controls = [
            (
                slice(((i + rep) % k) * N, ((i + rep) % k + 1) * N),
                Tracker(load_progress(ROOT, e.device, key), N, e.device),
            )
            for i, key in enumerate(labels)
            if i
        ]
    audit = tag in ("veto", "brake", "m722", "m723")
    if audit:
        plain = slice((rep % k) * N, (rep % k + 1) * N)
        nominal = History(N, e.device)
        decisions = []
        contact = []
    log = []
    inputs = []
    start = time.perf_counter()
    for t in range(1050):
        state = unpack(e.state())
        cmd = routes.command(state, routes.snapshot(e))
        scan = s.observe(e.state(), e.steps, e.episode, t, command=cmd)
        obs = frame(state, e.joints.default, e.joints.from_controls(e.ctrl))
        load = e.loads.mean(1)
        if audit and t:
            h0 = nominal.push(state[5][plain], load[plain])
            if t % 5 == 0:
                f = features(actor, obs[plain], cmd[plain], scan[plain], load[plain])
                proposal = controls[0][1].model(torch.cat([f, h0], 1))
                decisions.append(proposal * ((cmd[plain, 0] - 0.2) / 0.2).clamp(0, 1))
        if t and dev:
            h = hist.push(state[5], load)
            if t % 5 == 0:
                x = torch.cat([features(actor, obs, cmd, scan, load), h], 1)
                if dev:
                    inputs.append(x)
        delta = gains * ((cmd[:, 0] - 0.2) / 0.2).clamp(0, 1) if t >= 5 else gains * 0
        if not dev:
            delta = torch.zeros_like(gains)
            for idx, ctl in controls:
                delta[idx] = (
                    ctl.step(
                        t,
                        actor,
                        obs[idx],
                        cmd[idx],
                        scan[idx],
                        state[5][idx],
                        load[idx],
                    )[:, 0]
                    - cmd[idx, 0]
                )
        ref = cmd.clone()
        ref[:, 0] += delta
        act = actor.transform(actor.mean(obs[:, None], None, ref, scan))
        if not t:
            torch.testing.assert_close(act, act[:N].repeat(k, 1))
        p, r, _, v, w, _ = state
        yaw = torch.atan2(r[:, 1, 0], r[:, 0, 0])
        c, b = yaw.cos(), yaw.sin()
        vel = torch.stack(
            [
                c * v[:, 0] + b * v[:, 1],
                c * v[:, 1] - b * v[:, 0],
                (r[:, 2] * w).sum(1),
            ],
            1,
        )
        err = cmd - vel
        outside = routes.path(p, routes.snapshot(e))[1]
        log.append(
            torch.stack(
                [
                    active,
                    delta,
                    *err.unbind(1),
                    outside,
                    cmd[:, 0],
                    p[:, 0] - e.origins[:, 0],
                    p[:, 2],
                ],
                1,
            )
        )
        _, _, bad, end = e.step(act.clamp(-10, 10))
        if audit:
            contact.append(
                torch.cat(
                    [e.qpos[plain, :1], e.loads[plain].mean(1), bad[plain, None]], 1
                )
            )
        passed |= active & e.passed
        failed |= active & bad
        active &= ~(bad | end)
        e.qpos.copy_(torch.where(active[:, None], e.qpos, raw[:, :36]))
        e.qvel.mul_(active[:, None])
        e.ctrl.copy_(
            torch.where(active[:, None], e.ctrl, e.joints.controls(e.joints.default))
        )
    z = torch.stack(log).cpu().numpy()
    assert np.isfinite(z).all()
    a = z[:, :, 0]
    kinds = [cfg.kind for _, cfg in e.atlas.specs]
    d = pd.DataFrame(
        {
            "seed": seed,
            "rep": rep,
            "lane": np.arange(n) % N,
            "kind": np.tile(kinds, n // 6),
            "model": np.repeat(np.roll(labels, rep), N),
            "passed": passed.cpu().numpy(),
            "fail": failed.cpu().numpy(),
            "ticks": a.sum(0),
        }
    )
    for i, name in enumerate(["delta", "forward", "lateral", "yaw", "outside"], 1):
        d[name] = (np.abs(z[:, :, i]) * a).sum(0) / a.sum(0)
    if audit:
        from m714_report import transfers

        tr = torch.stack(contact).cpu().numpy()
        prop = torch.stack(decisions).cpu().numpy()
        rows = []
        for i, t in enumerate(range(5, 951, 5)):
            q = tr[t : t + 100]
            win = z[t : t + 100, plain]
            ok = (
                (win[-1, :, 0] > 0)
                & (q[:, :, 3].max(0) == 0)
                & (q[-1, :, 0] - q[7, :, 0] >= 0.2)
                & (transfers(q[8:, :, 1:3]) >= 3)
            )
            normal = (
                ok
                & (win[:75, :, 6].min(0) > 0.2)
                & (np.abs(win[:75, :, 2].mean(0)) <= 0.055)
            )
            rows.append(
                [
                    ok,
                    ok & (prop[i] != 0),
                    normal,
                    normal & (prop[i] != 0),
                    normal & (abs(prop[i]) > 0.05),
                ]
            )
        counts = np.sum(rows, 0).T
        pd.DataFrame(
            counts, columns=["viable", "proposed", "normal", "unneeded", "large"]
        ).to_csv(ROOT / f"audit_{tag}_{seed}_{rep}.csv", index=False)
    d["bias"] = (z[:, :, 2] * a).sum(0) / a.sum(0)
    print(
        seed,
        time.perf_counter() - start,
        d.groupby("model")[["passed", "fail", "forward", "bias"]].mean(),
        flush=True,
    )
    if dev:
        np.savez(ROOT / f"probe_{seed}.npz", x=torch.stack(inputs).cpu().numpy(), z=z)
    d.to_csv(ROOT / f"{tag}_{seed}_{rep}.csv", index=False)


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True, parents=True)
    for seed in sys.argv[3:]:
        gc.collect()
        torch.cuda.empty_cache()
        run(int(seed), sys.argv[1], int(sys.argv[2]))
