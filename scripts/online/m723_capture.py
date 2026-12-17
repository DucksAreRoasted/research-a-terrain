"""Capture fresh M7.23 trajectories for the local demo."""

import gc

import mujoco as mj
import numpy as np
import torch
from m71_data import setup, stage_specs
from m720_routes import ROOT, env, frame, routes, unpack

from research_a.online.continuous_course import scaled_spec
from research_a.online.progress import Locomotion

OUT = ROOT / "demo"
OUT.mkdir(exist_ok=True)


@torch.no_grad()
def capture(flat):
    tag = "flat" if flat else "course"
    if flat:
        name, spec = next(stage_specs("D", "validation", [5]))
        n = 8
        _, _, e, _, s = setup(
            16000, "test", n, seed=7251, specs=[(name, scaled_spec(spec, 0))]
        )
        e.qpos[:, :2] = 4
        e.qpos[:, 3:7] = e.qpos.new_tensor([1, 0, 0, 0])
        e.qvel.zero_()
    else:
        n = 288
        _, _, e, _, s = env(("unseen", 0.96, 7251), n)
        start = np.load(ROOT / "start_7251.npz")
        raw = torch.tensor(start["raw"], device=e.device).repeat(2, 1)
        e.qpos.copy_(raw[:, :36])
        e.qvel.copy_(raw[:, 36:])
        e.route.copy_(torch.tensor(start["route"], device=e.device).repeat(2, 1))
    policy = Locomotion(
        torch.load(ROOT / "m723_inference.pt", weights_only=True, map_location="cpu"),
        n,
        e.device,
    )
    mj.mj_saveModel(e.model, str(OUT / f"{tag}.mjb"), None)
    active = torch.ones(n, device=e.device, dtype=torch.bool)
    parked = e.qpos.clone()
    records = []
    for t in range(600 if flat else 1050):
        raw = e.state()
        state = unpack(raw)
        if flat:
            moves = [
                (0.38, 0, 0),
                (0, 0.36, 0),
                (-0.34, 0, 0),
                (0, -0.36, 0),
                (0.28, 0.25, 0.4),
                (0.32, -0.2, -0.4),
            ]
            i = t // 100
            cmd = torch.lerp(
                raw.new_tensor(moves[i - 1] if i else (0, 0, 0)),
                raw.new_tensor(moves[i]),
                min(1, (t % 100 + 1) / 15),
            ).expand(n, 3)
        else:
            cmd = routes.command(state, routes.snapshot(e))
        scan = s.observe(raw, e.steps, e.episode, t, command=cmd)
        obs = frame(state, e.joints.default, e.joints.from_controls(e.ctrl))
        ref = policy.tracker.step(
            t, policy.actor, obs, cmd, scan, state[5], e.loads.mean(1)
        )
        if not flat:
            ref[:144] = cmd[:144]
        actor = policy.actor
        act = actor.transform(actor.mean(obs[:, None], None, ref, scan)).clamp(-10, 10)
        nxt, _, bad, end = e.step(act)
        records.append(
            torch.cat(
                (
                    raw[:, :36],
                    cmd,
                    ref[:, :1] - cmd[:, :1],
                    active[:, None],
                    bad[:, None],
                    e.passed[:, None],
                    nxt[:, :3],
                ),
                1,
            )
        )
        active &= ~(bad | end)
        e.qpos.copy_(torch.where(active[:, None], e.qpos, parked))
        e.qvel.mul_(active[:, None])
        e.ctrl.copy_(
            torch.where(active[:, None], e.ctrl, e.joints.controls(e.joints.default))
        )
    z = torch.stack(records).cpu().numpy()
    np.savez(OUT / f"{tag}.npz", z=z, origins=e.origins.cpu().numpy())
    print(tag, z.shape, z[:, 0, 40].sum(), flush=True)


if __name__ == "__main__":
    for flat in (False, True):
        capture(flat)
        gc.collect()
        torch.cuda.empty_cache()
