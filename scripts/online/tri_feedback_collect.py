"""P11 counterfactual Actor inputs evaluated at a shared frame and during recurrent imagination."""

import argparse
from pathlib import Path

import numpy as np
import torch

from research_a.models.rollout import unpack
from research_a.online.dynamics import dynamics_step, new_model
from research_a.online.policy import frame
from scripts.online.tri_factor import load
from scripts.online.tri_prefix_collect import depth_branch, setup_fork
from scripts.online.tri_probe import act

FACTORS = ("body", "previous", "command", "coordinates", "window", "pose", "memory")
ARMS = (0, 1, 2, 3, 4, 7, 8, 16, 24, 32, 64, 96, 112, 120, 126, 127)


PULSES = (1001, 1016, 1127, 2001, 2016, 2127, 3002, 3016)


def intervention(arm, j):
    schedule, bits = divmod(arm, 1000)
    if not 0 <= bits < 128:
        raise ValueError("Unknown input combination")
    use = {0: True, 1: j == 1, 2: j < 8, 3: j >= 24}[schedule]
    return bits if use else 0


def merge(k, a, b):
    return torch.cat(
        [b[:, :67] if k & 1 else a[:, :67], b[:, 67:] if k & 2 else a[:, 67:]], 1
    )


def patch(sensor, states, refs, centers, k):
    sample = centers[int(bool(k & 16))]
    sensor.center_policy = lambda *_: (sample, sample)
    try:
        raw = sensor.features(states[int(bool(k & 32))], refs[int(bool(k & 64))], None)[
            0
        ]
    finally:
        sensor.center_policy = None
    return raw.reshape(-1, 2, 51)[..., 2:]


def terrain(k, centers, h):
    return torch.cat([centers[int(bool(k & 8))].clamp(-1, 1), h], -1).flatten(1)


def proposals(actor, joints, obs, commands, centers, patches, impulse, mask):
    # 128 combinations at exactly the same decision. Batch only across interventions.
    a, b = obs
    idx = torch.arange(128, device=a.device)

    def choose(bit, x, y):
        return torch.where((idx & bit).bool()[:, None, None], y[None], x[None])

    body = choose(1, a[:, :67], b[:, :67])
    prev = choose(2, a[:, 67:], b[:, 67:])
    cmd = choose(4, *commands)
    coord = choose(8, *(c.flatten(1) for c in centers)).reshape(128, len(a), 2, 2)
    h = torch.stack(patches)[idx >> 4]
    scan = torch.cat([coord.clamp(-1, 1), h], -1).reshape(-1, 102)
    history = torch.cat([body, prev], -1).reshape(-1, 1, 96)
    value = act(
        actor, history, mask[:, :1].repeat(128, 1), cmd.flatten(0, 1), scan
    ).reshape(128, len(a), 29)
    return joints.targets((value + impulse).clamp(-10, 10))


@torch.no_grad()
def run(cp, actor, wm, root, out, level, arms):
    z, geo, joints, reward, sensor, hist, mask, pulse, start, previous = setup_fork(
        cp, root, level
    )
    assert actor.single_frame and sensor.branch_shape[1] >= 14
    m = len(start)
    with np.load(out / f"physical_{level}.npz") as f:
        real = {
            k: torch.as_tensor(f[k], device=start.device)
            for k in ("raw", "scan", "frame", "cmd", "target")
        }
    physical = depth_branch(sensor, m)
    physical.scratch += 7 * m
    truth = []
    for j in range(32):
        s = unpack(real["raw"][j])
        details = {}
        scan = physical(s, real["cmd"][j], details=details)
        torch.testing.assert_close(scan, real["scan"][j], atol=2e-6, rtol=0)
        truth.append((s, physical.refs.clone(), details["centers"]))
    for arm in arms:
        depth = depth_branch(sensor, m)
        st = unpack(start)
        prev = previous
        a = hist[:, -1]
        logs = []
        for j in range(32):
            k = intervention(arm, j)
            rs, rr, rc = truth[j]
            cmd = geo.command(st)
            meta = {}
            imagined = depth(st, cmd, details=meta)
            centers = (meta["centers"], rc)
            states = (st, rs)
            refs = (depth.refs, rr)
            b = real["frame"][j]
            actual = real["target"][j]
            phys = real["scan"][j]
            own = imagined.view(m, 2, 51)[..., 2:]
            other = phys.view(m, 2, 51)[..., 2:]
            h = (
                own
                if k < 16
                else (other if k >= 112 else patch(sensor, states, refs, centers, k))
            )
            scan = terrain(k, centers, h)
            choice = real["cmd"][j] if k & 4 else cmd
            obs = merge(k, a, b)
            action = act(actor, obs[:, None], mask[:, :1], choice, scan)
            target = joints.targets((action + pulse[j]).clamp(-10, 10))
            entry = {}
            if arm == 0:
                maps = [patch(sensor, states, refs, centers, l * 16) for l in range(8)]
                torch.testing.assert_close(maps[0], own, rtol=0, atol=2e-6)
                torch.testing.assert_close(maps[7], other, rtol=0, atol=2e-6)
                targets = proposals(
                    actor,
                    joints,
                    (a, b),
                    (cmd, real["cmd"][j]),
                    centers,
                    maps,
                    pulse[j],
                    mask,
                )
                torch.testing.assert_close(targets[0], target, atol=2e-5, rtol=0)
                torch.testing.assert_close(targets[-1], actual, atol=2e-5, rtol=0)
                entry["local"] = (
                    (targets - actual[None]).square().mean(-1).T.contiguous()
                )
                entry["center_error"] = (centers[0] - centers[1]).norm(dim=-1).mean(1)
                entry["unknown"] = ((own == 2) != (other == 2)).float().mean((1, 2))
                entry["query_changed"] = (own != maps[1]).any(2).float().mean(1)
            if k == 127:
                torch.testing.assert_close(target, actual, atol=2e-6, rtol=0)
            st, pred, force = dynamics_step(wm, geo, st, target, prev, with_force=True)
            terms = {}
            score, _ = reward.score(
                st, cmd, pred[:, 70:72].sigmoid(), target, prev, force, terms=terms
            )
            entry.update(
                reward=score,
                feet=geo.feet(st)[0],
                target=target,
                failed=reward.termination(st, soft=False),
                support=terms["support"],
                edge=terms["hiking_edge"],
            )
            logs.append(entry)
            a = frame(st, joints.default, target)
            prev = target
        data = {
            field: torch.stack([r[field] for r in logs]).cpu().numpy()
            for field in logs[0]
        }
        if not all(np.isfinite(v).all() for v in data.values()):
            raise ValueError("Nonfinite feedback")
        if arm == 0:
            for key in ["target", "reward", "feet", "failed"]:
                np.testing.assert_allclose(data[key], z["wm_" + key], atol=2e-5, rtol=0)
        np.savez(out / f"{level}_{arm}.npz", **data)
        print(level, arm, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("path", "root", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--rows", type=int, nargs="+", default=[1, 3, 5, 7, 9])
    p.add_argument("--arms", type=int, nargs="+", default=ARMS)
    args = p.parse_args()
    cp, actor = load(args.path)
    wm = new_model("cuda:0", cp["config"]).eval()
    wm.load_state_dict(cp["model"])
    for level in args.rows:
        run(cp, actor, wm, args.root, args.out, level, args.arms)
