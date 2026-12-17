"""Collect high-difficulty M6 trajectories for training-only adjoint labels."""

import gc
import time
from pathlib import Path

import numpy as np
import torch
from m71_data import routes, setup, unpack

from research_a.online.policy import frame

ROOT = Path("results/btp/m711")
N = 144
# A single six-tile row per batch keeps four different commands per terrain.
SOURCES = [
    ("train", 11, 7111),
    ("train", 10, 7112),
    ("test", 17, 7113),
    ("test", 19, 7114),
]
STEP = 16000


def env(source, n=N, *, branch=False):
    split, row, seed = source
    if split == "unseen":
        from dataclasses import replace

        from m71_data import stage_specs

        specs = [
            (name, replace(cfg, difficulty=row, seed=seed * 100 + i))
            for i, (name, cfg) in enumerate(stage_specs("D", "test", [19], m6=True))
        ]
        return setup(STEP, "test", n, branch=branch, seed=seed, specs=specs)
    return setup(STEP, split, n, branch=branch, rows=[row], seed=seed)


@torch.no_grad()
def collect(source, *, weights=None, tag=None, adapter=None, capture_dir=None):
    start = time.perf_counter()
    _, actor, e, _, s = env(source)
    if weights is not None:
        assert tag
        actor.load_state_dict(weights)
    if adapter is not None:
        if not tag or tag == "baseline":
            raise ValueError("Adapters require a separate evaluation tag")
        actor = adapter(actor)
    active = torch.ones(N, dtype=torch.bool, device=e.device)
    parked = e.qpos.clone()
    result = {}
    for t in range(1050):
        raw = e.state()
        prev = e.joints.from_controls(e.ctrl)
        cmd = routes.command(unpack(raw), routes.snapshot(e))
        scan = s.observe(raw, e.steps, e.episode, t, command=cmd)
        obs = frame(unpack(raw), e.joints.default, prev)
        act = actor.transform(actor.mean(obs[:, None], None, cmd, scan)).clamp(-10, 10)
        nxt, target, bad, end = e.step(act)
        for k, v in {
            "raw": raw,
            "prev": prev,
            "cmd": cmd,
            "scan": scan,
            "target": target,
            "nxt": nxt,
            "bad": bad,
            "passed": e.passed,
            "active": active,
            "load": e.loads.mean(1),
        }.items():
            if tag and k not in ("active", "passed", "bad", "load", "raw"):
                continue
            if k not in result:
                result[k] = torch.empty(
                    (1050, *v.shape), device=e.device, dtype=v.dtype
                )
            result[k][t].copy_(v)
        active &= ~(bad | end)
        e.qpos.copy_(torch.where(active[:, None], e.qpos, parked))
        e.qvel.mul_(active[:, None])
        e.ctrl.copy_(
            torch.where(active[:, None], e.ctrl, e.joints.controls(e.joints.default))
        )
        if not active.any():
            break
    b = {k: v[: t + 1].cpu().numpy() for k, v in result.items()}
    b["route"] = e.route.cpu().numpy()
    b["origins"] = e.origins.cpu().numpy()
    b["kinds"] = np.array([cfg.kind for _, cfg in e.atlas.specs])
    if tag:
        if tag != "baseline":
            with np.load(ROOT / f"{source[2]}.npz") as base:
                np.testing.assert_array_equal(
                    base["raw"][0] if "raw" in base else base["start"], b["raw"][0]
                )
                np.testing.assert_array_equal(base["route"], b["route"])
        if capture_dir is not None:
            import mujoco as mj

            capture_dir.mkdir(parents=True, exist_ok=True)
            if tag == "baseline":
                mj.mj_saveModel(e.model, str(capture_dir / f"{source[2]}.mjb"), None)
            np.save(capture_dir / f"{tag}_{source[2]}.npy", b["raw"][:, :, :36])
        b["start"] = b["raw"][0]
        b["position"] = b.pop("raw")[:, :, :3]
        file = f"{source[2]}.npz" if tag == "baseline" else f"{tag}_{source[2]}.npz"
        np.savez(ROOT / file, **b)
    else:
        np.savez(ROOT / f"{source[2]}.npz", **b)
    print(
        source,
        "passed",
        np.sum((b["passed"] & b["active"]).any(0)),
        "failed",
        np.sum((b["bad"] & b["active"]).any(0)),
        "seconds",
        time.perf_counter() - start,
        flush=True,
    )


if __name__ == "__main__":
    ROOT.mkdir(parents=True, exist_ok=True)
    for source in SOURCES:
        gc.collect()
        torch.cuda.empty_cache()
        collect(source)
