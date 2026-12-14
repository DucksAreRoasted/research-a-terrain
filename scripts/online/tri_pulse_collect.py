"""P12 paired one-frame perturbations. Only use the current unperturbed imagination as a reference."""

import argparse
from pathlib import Path

import numpy as np
import torch

from research_a.models.rollout import expmap, heading, mv, unpack
from research_a.online.dynamics import dynamics_step, new_model
from research_a.online.policy import frame
from scripts.online.tri_factor import load
from scripts.online.tri_prefix_collect import depth_branch, setup_fork
from scripts.online.tri_probe import act

CORE = ("normal", "no_previous", "fixed_cells", "both")
EXTRA = ("only_previous", "fixed_query", "fixed_scan")
CASES = ((5, 121), (1, 121), (20, 121), (5, 122))


def baseline(x):
    if len(x) % 6:
        raise ValueError("Six branches required")
    return x[: len(x) // 6].repeat(6, *([1] * (x.ndim - 1)))


def direct(first, sign, lower, upper):
    # Preserve per-joint displacement magnitudes, invert a random subset of signs.
    y = first.reshape(6, -1, 29).clone()
    offset = y[1:3] - y[0]
    flip = y[0] + offset * sign
    feasible = ((flip >= lower) & (flip <= upper)).all(0)
    y[3:5] = torch.where(feasible, flip, y[1:3])
    return y.flatten(0, 1)


def at_cells(sensor, state, refs, cells):
    # Same discrete raster address, independent world transform, camera slots and vertical origin.
    p, r, q = state[:3]
    waist = expmap(q[:, 12:15, None] * sensor.waist_axes)
    link = r @ waist[:, 0]
    torso = p + mv(link, sensor.waist_offset)
    rot = link @ waist[:, 1] @ waist[:, 2]
    grid = cells.clamp(min=0).minimum(sensor.scan_limit) * 0.05 - sensor.half_scan
    xy = torso[:, None, :2] + grid.flatten(1, 2) @ heading(rot)[:, :2, :2].mT
    z, _ = sensor.surfaces.read(refs, xy.contiguous())
    return (
        (torso[:, 2:3] - z - 0.5)
        .clamp(-1, 1)
        .masked_fill(~z.isfinite(), 2.0)
        .reshape(-1, 2, 49)
    )


def run_arm(actor, wm, setup, arm, amp, noise, sign):
    z, geo, joints, reward, sensor, hist, mask, _, start, prev = setup
    m = len(start)
    n = m // 6
    st = unpack(start)
    a = hist[:, -1]
    depth = depth_branch(sensor, m)
    logs = []
    sensor.center_policy = (
        (lambda s, c, centers, nominal: (centers, baseline(centers)))
        if arm == "fixed_query"
        else None
    )
    for j in range(32):
        cmd = geo.command(st)
        info = {}
        scan = depth(st, cmd, details=info)
        cells = info["cells"]
        if arm in ("fixed_cells", "both"):
            h = at_cells(sensor, st, depth.refs, baseline(cells))
            raw = scan.view(m, 2, 51)
            torch.testing.assert_close(h[:n], raw[:n, :, 2:], rtol=0, atol=2e-6)
            scan = torch.cat([raw[:, :, :2], h], -1).flatten(1)
        if arm in ("fixed_scan", "only_previous"):
            scan = baseline(scan)
        inputs = a.clone()
        if j == 0:
            inputs[n : 2 * n, -29:] += amp * noise
            inputs[2 * n : 3 * n, -29:] -= amp * noise
        elif arm in ("no_previous", "both"):
            inputs[:, -29:] = baseline(a[:, -29:])
        if arm == "only_previous":
            inputs[:, :67] = baseline(a[:, :67])
        command = baseline(cmd) if arm == "only_previous" else cmd
        target = joints.targets(act(actor, inputs[:, None], mask[:, :1], command, scan))
        if j == 0:
            target = direct(target, sign, joints.lower, joints.upper)
        st, pred, force = dynamics_step(wm, geo, st, target, prev, with_force=True)
        prob = pred[:, 70:72].sigmoid()
        val, _ = reward.score(st, cmd, prob, target, prev, force)
        feet = geo.feet(st)[0]
        logs.append(
            {
                "target": target,
                "reward": val,
                "feet": feet,
                "failed": reward.termination(st, soft=False),
                "cell": (cells != baseline(cells)).flatten(1).any(1),
                "contact": prob,
            }
        )
        a = frame(st, joints.default, target)
        prev = target
    sensor.center_policy = None
    out = {k: torch.stack([r[k] for r in logs]).cpu().numpy() for k in logs[0]}
    if not all(np.isfinite(v).all() for v in out.values()):
        raise ValueError("Nonfinite pulse")
    for k in ("target", "reward", "feet", "failed"):
        np.testing.assert_allclose(
            out[k][:, :n], z["wm_" + k][:, :n], atol=2e-5, rtol=0, err_msg=arm + " " + k
        )
    return out


@torch.no_grad()
def run(cp, actor, wm, root, out, level, cases=CASES):
    setup = setup_fork(cp, root, level)
    n = len(setup[0]["keep"])
    for milli, seed in cases:
        rng = np.random.default_rng(seed * 100 + level)
        noise = rng.normal(size=(n, 29))
        noise /= np.sqrt((noise**2).mean(1, keepdims=True))
        signs = rng.choice([-1.0, 1.0], size=noise.shape)
        noise, signs = (
            torch.as_tensor(a, device="cuda", dtype=torch.float32)
            for a in [noise, signs]
        )
        arms = CORE + EXTRA if (milli, seed) == CASES[0] else CORE
        for arm in arms:
            x = run_arm(actor, wm, setup, arm, milli / 1000, noise, signs)
            np.savez(out / f"{level}_{milli}_{seed}_{arm}.npz", **x)
            print(level, milli, seed, arm, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("path", "root", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--rows", type=int, nargs="+", default=[1, 3, 5, 7, 9])
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    cp, actor = load(args.path)
    assert actor.single_frame and actor.linear_actions
    wm = new_model("cuda:0", cp["config"]).eval()
    wm.load_state_dict(cp["model"])
    for level in args.rows:
        run(cp, actor, wm, args.root, args.out, level)
