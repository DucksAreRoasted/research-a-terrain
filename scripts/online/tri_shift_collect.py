"""Translate a single obstacle while replaying identical D8500 joint targets."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import warp as wp

from research_a.models.rollout import unpack
from research_a.online.dynamics import new_model
from scripts.online.tri_bias import replay
from scripts.online.tri_factor import SHA, course_environment, load
from scripts.online.tri_neighborhood import FORK, parameters, scene, validate


@torch.no_grad()
def collect(cp, wm, root, out, split, cm, repeat):
    folder = root / split
    meta = json.loads((folder / "protocol.json").read_text())
    if meta["sha256"] != SHA or meta["fork"] != FORK or meta["split"] != split:
        raise ValueError("Wrong source protocol")
    templates = meta.get("templates", split)
    with np.load(folder / "prefix.npz") as f:
        n = len(f["keep"])
        if not f["keep"].all() or f["clearance"].min() <= 0.01:
            raise ValueError("Invalid prefix")
        order = np.roll(np.arange(n).reshape(-1, 6), repeat, axis=0).ravel()
        start, prev, warm = (
            torch.as_tensor(a[order], device="cuda").repeat(6, 1)
            for a in [f["photos"][-1], f["prev"], f["warm"]]
        )
    edit = (cm / 100, 0, 0, 0)
    e, geo, _ = course_environment(
        cp, scene(templates, edit), 6 * n, meta["seed"], True
    )
    validate(e, geo, parameters(templates, edit))
    e.qpos.copy_(start[:, :36])
    e.qvel.copy_(start[:, 36:])
    e.ctrl.copy_(e.joints.controls(prev))
    e.steps.fill_(FORK)
    wp.to_torch(e.sim.wp_data.qacc_warmstart).copy_(warm)
    ids = (order[None, :] + n * np.arange(6)[:, None]).ravel()
    with np.load(folder / "center.npz") as f:
        target = torch.as_tensor(f["wm_target"][:, ids], device=e.device)
        torch.testing.assert_close(target[:, :n], target[:, -n:], atol=0, rtol=0)
        w = replay(
            e,
            geo,
            wm,
            start,
            prev,
            target,
            torch.zeros_like(torch.as_tensor(f["wm_contact"], device=e.device)),
        )
        if cm == 0:
            np.testing.assert_allclose(
                w["reward"], f["wm_reward"][:, ids], atol=2e-5, rtol=0
            )
            np.testing.assert_array_equal(w["failed"], f["wm_failed"][:, ids])
    logs = []
    for t in target:
        cmd = geo.command(unpack(e.state()))
        nxt, actual, failed, _ = e.step(4 * (t - e.joints.default))
        torch.testing.assert_close(actual, t, atol=2e-7, rtol=0)
        contact = e.foot_forces[:, -1].norm(dim=-1) > 1
        terms = {}
        val, _ = e.feedback_reward.score(
            unpack(nxt),
            cmd,
            contact.float(),
            actual,
            prev,
            e.foot_forces.mean(1),
            terms=terms,
        )
        logs.append({"reward": val, "failed": failed, "contact": contact, **terms})
        prev = actual
    data = {k: torch.stack([x[k] for x in logs]).cpu().numpy() for k in logs[0]}
    data.update({"wm_" + k: v for k, v in w.items() if k not in ("corrected", "feet")})
    if not all(np.isfinite(x).all() for x in data.values()):
        raise ValueError("Nonfinite data")
    np.savez_compressed(
        out / f"{split}_{cm}_{repeat}.npz",
        **{k: v[:, np.argsort(ids)] for k, v in data.items()},
    )
    print(split, cm, repeat, data["failed"].any(0).sum(), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("path", "root", "out"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    cp, _ = load(args.path)
    wm = new_model("cuda", cp["config"]).eval()
    wm.load_state_dict(cp["model"])
    for repeat in [0, 1]:
        for split in ["dev", "test"]:
            for cm in [0, -2, 2, -1, 1]:
                collect(cp, wm, args.root, args.out, split, cm, repeat)
