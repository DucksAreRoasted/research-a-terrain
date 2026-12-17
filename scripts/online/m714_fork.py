"""Frozen M7.11 continuation after a common-state policy intervention."""

import gc
import time

import numpy as np
import pandas as pd
import torch
import warp as wp
from m7_forks import perturb
from m714_capture import BLIND, ROOT, actions, actors, env, routes, unpack

from research_a.online.dynamics import dynamics_step, new_model
from research_a.online.terrain_course import HALF_WIDTH
from research_a.online.viability import depth_start

H = 100
K = 10


def starts(d, z):
    rows = []
    for j, r in enumerate(d.itertuples()):
        if r.m6 == "timeout":
            x = z["raw"][:, j, 0] - z["origins"][j, 0]
            ts = [int(np.flatnonzero(x >= p)[0]) for p in (1.6, 2.5, 3.4)]
        else:
            ts = [int(r.stop) - k for k in (75, 50, 25)]
        for w, t in enumerate(ts):
            rows.append(
                [
                    j,
                    r.lane,
                    r.kind,
                    r.m711 == "fail",
                    w,
                    t // 5 * 5,
                    int(r.stop) - t // 5 * 5,
                ]
            )
    return pd.DataFrame(
        rows, columns=["j", "lane", "kind", "reg", "window", "start", "lead"]
    )


@torch.no_grad()
def run(source, *, particles=0, directory=ROOT, preview=0):
    start = time.perf_counter()
    seed = source[2]
    d = pd.read_csv(directory / f"{seed}.csv")
    assert d.matched.all()
    with np.load(directory / f"{seed}.npz") as bank:
        z = {k: bank[k] for k in bank.files}
    roots = d if "start" in d else starts(d, z)
    n = len(roots) * K * 2
    cp, actor, e, geo, s = env(source, n, branch=True)
    pair = actors(cp, actor)
    wm = new_model(e.device, cp["config"]).eval()
    wm.load_state_dict(cp["model"])

    def tensor(x):
        return torch.tensor(x, device=e.device)

    j = tensor(roots.j.to_numpy()).repeat_interleave(2 * K)
    t = tensor(roots.start.to_numpy()).repeat_interleave(2 * K)
    b = {key: tensor(v) for key, v in z.items()}
    e.origins.copy_(b["origins"][j])
    e.route.copy_(b["route"][j])
    e.tile.copy_(tensor(roots.lane.to_numpy()).repeat_interleave(2 * K) % 6)
    e.steps.copy_(t)
    raw = b["raw"][t, j]
    prev = b["prev"][t, j]
    e.qpos.copy_(raw[:, :36])
    e.qvel.copy_(raw[:, 36:])
    e.ctrl.copy_(e.joints.controls(prev))
    warm = wp.to_torch(e.sim.wp_data.qacc_warmstart)
    warm.copy_(b["warm"][t, j])
    route = routes.snapshot(e)
    for lag in range(-200, 1, 5):
        idx = (t + lag).clamp_min(0)
        scan = s.observe(
            b["raw"][idx, j],
            (t + lag).masked_fill(t + lag < 0, 1),
            e.episode,
            200 + lag,
            command=b["cmd"][idx, j],
        )
    recent = s.sequence[:, None] - s.lag
    refs = (s.rows[:, None] * s.capacity + recent % s.capacity).int()
    stamps = s.slot_ticks[refs].masked_fill(recent < 0, -1000)
    depth = depth_start(s, refs.masked_fill(recent < 0, -1), stamps, e.steps.clone(), H)
    ids = torch.arange(n, device=e.device)
    prefix = ids // K % 2
    leg = b["load"][t - 1, j].argmin(1).cpu().numpy()
    pulse = perturb(e, leg, np.arange(n) % K)
    parent = ids // K * K

    def policy(i, state, prior, c, obs):
        act = actions(pair, state, e, prior, c, obs)
        a = act[ids, prefix] if i < 8 else act[:, 1]
        if 8 <= i < 16:
            a = a + pulse * np.sin(np.pi * (i - 7) / 9)
        return a.clamp(-10, 10)

    def record(state, load):
        pos = state[0] - e.origins
        bad = (
            e.feedback_reward.termination(state, soft=False)
            | (pos[:, 0] < 0)
            | ((pos[:, 1] - 4).abs() > HALF_WIDTH)
        )
        risk = e.feedback_reward.termination(state, soft=True)
        return torch.cat(
            [
                pos,
                state[3],
                state[1][:, 2, 2:3],
                load,
                bad[:, None],
                risk[:, None],
                state[5][:, :12],
            ],
            1,
        )

    def imagine(noise=None):
        predicted = []
        state = unpack(raw)
        old = prev
        for i in range(H):
            c = routes.command(state, route, i)
            obs = depth(state, c)
            if not i:
                torch.testing.assert_close(obs, scan, atol=1e-5, rtol=0)
            a = policy(i, state, old, c, obs)
            if not i:
                first = a.clone()
            target = e.joints.targets(a)
            pred, out, force = dynamics_step(
                wm, geo, state, target, old, with_force=True
            )
            state = pred if noise is None else noise(state, out, force)
            predicted.append(record(state, force[..., 2]))
            old = target
        return predicted, first

    if preview:
        if preview % 5 or not 16 <= preview < H or particles:
            raise ValueError("Preview must end on an exposure after the pulse")
        # Independent simulator rollouts only. The labels in traces_*.npy are never loaded.
        log = []
        for i in range(preview):
            curr = unpack(e.state())
            c = routes.command(curr, routes.snapshot(e))
            obs = (
                s.observe(e.state(), e.steps, e.episode, 200 + i, command=c)
                if i
                else scan
            )
            p = e.joints.from_controls(e.ctrl)
            a = policy(i, curr, p, c, obs)
            nxt, target, _, _ = e.step(a)
            if i < 8:
                for v in (e.qpos, e.qvel, e.ctrl, warm, nxt, target):
                    v.copy_(v[parent])
            log.append(record(unpack(nxt), e.loads.mean(1)))
        state = unpack(nxt)
        old = target
        c = routes.command(state, route, preview)
        s.observe(nxt, e.steps, e.episode, 200 + preview, command=c)
        recent = s.sequence[:, None] - s.lag
        refs = (s.rows[:, None] * s.capacity + recent % s.capacity).int()
        stamps = s.slot_ticks[refs].masked_fill(recent < 0, -1000)
        depth = depth_start(
            s,
            refs.masked_fill(recent < 0, -1),
            stamps,
            e.steps.clone(),
            H - preview,
            now=200 + preview,
        )
        for i in range(preview, H):
            c = routes.command(state, route, i)
            a = policy(i, state, old, c, depth(state, c))
            target = e.joints.targets(a)
            state, _, force = dynamics_step(
                wm, geo, state, target, old, with_force=True
            )
            log.append(record(state, force[..., 2]))
            old = target
        result = torch.stack(log).cpu().numpy().reshape(H, len(roots), 2, K, -1)
        assert np.isfinite(result).all()
        np.save(directory / f"preview{preview}_{seed}.npy", result)
        print("preview", preview, seed, time.perf_counter() - start, flush=True)
        return
    if particles:
        from m715_noise import Bootstrap

        outputs = []
        for k in range(particles):
            depth.offset = 0
            depth.refs.copy_(refs.masked_fill(recent < 0, -1))
            depth.stamps.copy_(stamps)
            pred, _ = imagine(Bootstrap(seed * 1000 + k, e.device))
            outputs.append(
                torch.stack(pred)[..., :11]
                .cpu()
                .numpy()
                .reshape(H, len(roots), 2, K, 11)
            )
        result = np.stack(outputs)
        assert np.isfinite(result).all()
        np.save(directory / f"particles_{seed}.npy", result)
        print("ensemble", seed, result.shape, time.perf_counter() - start, flush=True)
        return
    predicted, first = imagine()
    history = []
    free = unpack(raw)
    for i in range(H):
        curr = unpack(e.state())
        c = routes.command(curr, routes.snapshot(e))
        obs = (
            s.observe(e.state(), e.steps, e.episode, 200 + i, command=c) if i else scan
        )
        p = e.joints.from_controls(e.ctrl)
        a = policy(i, curr, p, c, obs)
        if not i:
            torch.testing.assert_close(a, first, atol=1e-5, rtol=0)
            ref = b["act"][t, j].clamp(-10, 10)
            same = prefix == tensor(roots.reg.to_numpy()).long().repeat_interleave(
                2 * K
            )
            print(
                "prefix replay max error",
                (a - ref)[same].abs().max().item(),
                flush=True,
            )
            torch.testing.assert_close(a[same], ref[same], atol=1e-4, rtol=0)
        if i == 8:
            torch.testing.assert_close(e.state(), e.state()[parent], atol=0, rtol=0)
        nxt, target, _bad, _ = e.step(a)
        if i < 8:
            for v in (e.qpos, e.qvel, e.ctrl, warm, nxt, target):
                v.copy_(v[parent])
        free, _, f = dynamics_step(wm, geo, free, target, p, with_force=True)
        one, _, f1 = dynamics_step(wm, geo, curr, target, p, with_force=True)
        mj = record(unpack(nxt), e.loads.mean(1))
        history.append(
            torch.stack(
                [mj, predicted[i], record(free, f[..., 2]), record(one, f1[..., 2])]
            )
        )
    data = torch.stack(history).cpu().numpy().reshape(H, 4, len(roots), 2, K, -1)
    assert np.isfinite(data).all()
    roots["seed"] = seed
    roots.to_csv(directory / f"roots_{seed}.csv", index=False)
    np.save(directory / f"traces_{seed}.npy", data)
    print(seed, data.shape, time.perf_counter() - start, flush=True)


if __name__ == "__main__":
    for source in BLIND:
        run(source)
        gc.collect()
        torch.cuda.empty_cache()
