"""Recover pre-action proprioception and rendered observations from frozen P1 forks."""

import argparse
from pathlib import Path

import numpy as np
import torch
import warp as wp

from research_a.models.rollout import unpack
from research_a.online.collector import proprioception
from research_a.online.replay import HISTORY
from scripts.online.tri_factor import environment, load
from scripts.online.tri_probe import act, offsets


@torch.no_grad()
def replay(cp, actor, root, out, level, *, first=None):
    with np.load(root / "branches" / f"row{level}_150.npz") as f:
        z = dict(f)
    n = len(z["keep"])
    m = 6 * n
    e, geo, sensor = environment(cp, level, m, 111, True)
    t = np.where(z["keep"], z["ticks"], 100)
    with np.load(root / "factor" / f"row{level}.npz") as f:
        source = {k: f[k] for k in ("state", "prev", "warm", "scan")}

    def grab(key, j=0):
        return torch.as_tensor(source[key][t + j, z["lanes"]], device=e.device).repeat(
            6, 1
        )

    start, prev = grab("state"), grab("prev")
    e.qpos.copy_(start[:, :36])
    e.qvel.copy_(start[:, 36:])
    e.ctrl.copy_(e.joints.controls(prev))
    wp.to_torch(e.sim.wp_data.qacc_warmstart).copy_(grab("warm"))
    hist = torch.stack(
        [
            proprioception(grab("state", j), e.joints.default, grab("prev", j))
            for j in range(1 - HISTORY, 1)
        ],
        1,
    )
    mask = torch.ones((m, HISTORY), device=e.device, dtype=torch.bool)
    info = {} if first is not None else None
    for j in range(-70, 1, 5):
        e.steps.fill_(75 + j)
        scan = sensor.observe(
            grab("state", j), e.steps, e.episode, 75 + j, details=info
        )
    torch.testing.assert_close(scan, grab("scan"), atol=2e-6, rtol=0)
    pulse = offsets(e.joints, n, e.device) if first is None else None
    rows = []
    for j in range(32):
        raw = e.state()
        before = e.joints.from_controls(e.ctrl)
        if j:
            hist = torch.cat(
                [hist[:, 1:], proprioception(raw, e.joints.default, before)[:, None]], 1
            )
            scan = sensor.observe(raw, e.steps, e.episode, 75 + j, details=info)
        cmd = geo.command(unpack(raw))
        u = act(actor, hist, mask, cmd, scan)
        if first is None:
            u = (u + pulse[j]).clamp(-10, 10)
        elif j == 0:
            desired = torch.as_tensor(first, device=e.device)
            torch.testing.assert_close(
                e.joints.targets(u)[:n], desired[:n], atol=2e-6, rtol=0
            )
            u = (desired - e.joints.default) * 4

        nxt, target, failed, _ = e.step(u)
        state = unpack(nxt)
        contact = e.foot_forces[:, -1].norm(dim=-1) > 1
        r, _ = e.feedback_reward.score(
            state, cmd, contact.float(), target, before, e.foot_forces.mean(1)
        )
        rows.append(
            {
                "raw": raw,
                "frame": hist[:, -1],
                "scan": scan,
                "cmd": cmd,
                "target": target,
                "feet": geo.feet(state)[0],
                "failed": failed,
                "reward": r,
                "contact": contact,
            }
        )
        if first is not None:
            cells = info["cells"].reshape(6, n, -1)
            rows[-1]["cell"] = (cells != cells[:1]).any(-1).flatten()
    data = {k: torch.stack([r[k] for r in rows]).cpu().numpy() for k in rows[0]}
    if not all(np.isfinite(v).all() for v in data.values()):
        raise ValueError("Nonfinite physical branch")
    if first is not None:
        np.testing.assert_allclose(data["target"][0], first, atol=2e-7, rtol=0)
        return {
            k: data[k]
            for k in ("target", "cell", "feet", "reward", "failed", "contact")
        }
    keep = np.tile(z["keep"], 6)
    for key in ("target", "feet", "reward", "contact", "failed"):
        err = np.abs(data[key][:, keep].astype(float) - z[key][:, keep])
        print(level, key, err.mean(), err.max(), flush=True)
    np.savez(out / f"physical_{level}.npz", **data)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("path", "root", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--rows", nargs="+", type=int, default=[1, 3, 5, 7, 9])
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    cp, actor = load(args.path)
    assert actor.single_frame
    for level in args.rows:
        replay(cp, actor, args.root, args.out, level)
