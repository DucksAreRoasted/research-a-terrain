"""Same initialized batch, three policies; shadow score both triggers on untouched M7.11."""

import gc
import time

import numpy as np
import pandas as pd
import torch
from m714_report import transfers
from m718_data import actors, env, frame, routes, unpack
from m718_route import load as old_model
from m718_route import table
from m719_train import PRIOR, ROOT, TEST, load

from research_a.online.recovery_split import History, SplitController
from research_a.online.recovery_student import PulseController, features

N = 144


@torch.no_grad()
def evaluate(source, models, repeat=0):
    seed = source[2]
    old, margin, new = models
    cp, base, e, _, s = env(source, 3 * N)
    actor = actors(cp, base)[1].eval()
    order = np.roll(np.arange(3), repeat)
    plain, legacy, split = [slice(int(i) * N, (int(i) + 1) * N) for i in order]
    p = table(e)
    c18 = PulseController(old, p, N, margin)
    c19 = SplitController(new, p, N)
    history = History(N, e.device)
    with np.load(PRIOR / f"start_{seed}.npz") as z:
        raw = torch.tensor(z["raw"], device=e.device).repeat(3, 1)
        e.qpos.copy_(raw[:, :36])
        e.qvel.copy_(raw[:, 36:])
        e.route.copy_(torch.tensor(z["route"], device=e.device).repeat(3, 1))
    assert torch.equal(raw, e.state()) and torch.equal(
        e.origins, e.origins[:N].repeat(3, 1)
    )
    active = torch.ones(3 * N, dtype=torch.bool, device=e.device)
    passed = torch.zeros_like(active)
    failed = torch.zeros_like(active)
    log = []
    shadow = []
    start = time.perf_counter()
    for t in range(1050):
        state = unpack(e.state())
        cmd = routes.command(state, routes.snapshot(e))
        scan = s.observe(e.state(), e.steps, e.episode, t, command=cmd)
        obs = frame(state, e.joints.default, e.joints.from_controls(e.ctrl))
        act = actor.transform(actor.mean(obs[:, None], None, cmd, scan))
        if t == 0:
            torch.testing.assert_close(act, act[:N].repeat(3, 1))
        loads = e.loads.mean(1)
        if t:
            h = history.push(state[5][plain], loads[plain])
        if t and t % 5 == 0:
            x = features(actor, obs, cmd, scan, loads)
            v = old(x)
            gain = v.max(1).values - v[:, 0]
            w = new.gate(torch.cat([x[plain], h], 1)).flatten()
            shadow.append(torch.stack([gain[plain] > margin, w > new.threshold]))
            act[legacy] = c18.step(
                t,
                act[legacy],
                active[legacy],
                scores=v[legacy],
                leg=loads[legacy].argmin(1),
            )
            xx = x[split]
        else:
            act[legacy] = c18.step(t, act[legacy], active[legacy])
            xx = None
        act[split] = c19.control(
            t, act[split], active[split], state[5][split], loads[split], xx
        )
        nxt, _, bad, end = e.step(act.clamp(-10, 10))
        log.append(
            torch.cat(
                [
                    nxt[plain, :1],
                    e.loads[plain].mean(1),
                    bad[plain, None],
                    active[plain, None],
                ],
                1,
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
    trace = torch.stack(log).cpu().numpy()
    gates = torch.stack(shadow).cpu().numpy()
    assert np.isfinite(trace).all()
    d = pd.read_csv(PRIOR / f"base_{seed}.csv")[["seed", "lane", "kind"]]
    for k, idx in zip(("m711", "m718", "m719"), (plain, legacy, split), strict=True):
        d[k] = passed[idx].cpu().numpy()
        d[k + "_fail"] = failed[idx].cpu().numpy()
    d["p18"] = c18.count.cpu().numpy()
    d["p19"] = c19.count.cpu().numpy()
    # Score conditional false triggers on identical, active, uninterrupted 2 s trajectories.
    valid = []
    for t in range(5, 951, 5):
        z = trace[t : t + 100]
        valid.append(
            (z[-1, :, 4] > 0)
            & (z[:, :, 3].max(0) == 0)
            & (z[-1, :, 0] - z[7, :, 0] >= 0.2)
            & (transfers(z[8:, :, 1:3]) >= 3)
        )
    ok = np.stack(valid)
    d["normal"] = ok.sum(0)
    for i, k in enumerate(("false18", "false19")):
        d[k] = (gates[: len(ok), i] & ok).sum(0)
    d["repeat"] = repeat
    print(
        seed,
        repeat,
        d[["m711", "m718", "m719", "p18", "p19", "normal", "false18", "false19"]]
        .sum()
        .to_list(),
        time.perf_counter() - start,
        flush=True,
    )
    d.to_csv(ROOT / f"route_{seed}_{repeat}.csv", index=False)


if __name__ == "__main__":
    models = (*old_model(), load())
    for rep in (0, 1):
        for source in TEST:
            if not (ROOT / f"route_{source[2]}_{rep}.csv").exists():
                gc.collect()
                torch.cuda.empty_cache()
                evaluate(source, models, rep)
