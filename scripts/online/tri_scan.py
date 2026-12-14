"""Decompose actor responses to rerendered edits along fixed camera paths, on CPU."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from research_a.models.rollout import unpack
from research_a.online.actions import JointTargets
from research_a.online.env import flat_model
from research_a.online.low_step import StepActor
from research_a.online.policy import frame
from research_a.online.replay import HISTORY
from research_a.online.terrain_course import CourseGeometry
from scripts.online.tri_analyze import save
from scripts.online.tri_probe import act, scene


def split_scans(original, edited):
    a, b = [x.reshape(-1, 2, 51) for x in (original, edited)]
    torch.testing.assert_close(a[..., :2], b[..., :2], rtol=0, atol=1e-6)
    b = b.clone()
    b[..., :2] = a[..., :2]
    change = (a == 2) ^ (b == 2)
    return [
        x.flatten(1)
        for x in (a, torch.where(change, b, a), torch.where(change, a, b), b)
    ]


def analyze(folder, actor, joints, geo, digest):
    meta = json.loads((folder / "protocol.json").read_text())
    if meta["sha256"] != digest:
        raise ValueError("Wrong checkpoint")
    n = meta["n"]

    def load(name):
        with np.load(folder / f"{name}.npz") as z:
            keys = ["b_scan", "b_target", "first", "failed"]
            if name == "base":
                keys += ["state"]
            return {k: torch.from_numpy(z[k]) for k in keys}

    base = load("base")
    for case in meta["cases"]:
        if case == "base":
            continue
        edit = load(case)
        end = torch.minimum(base["first"][:n], edit["first"][:n]) // 10
        end = end.clamp_max(len(base["state"]))
        steps = end[:, None] - torch.arange(32, 0, -1)
        trials = torch.arange(n)[:, None].expand_as(steps)
        if steps.min() < HISTORY or any(
            d["failed"][steps, trials].any() for d in (base, edit)
        ):
            raise ValueError("Expected live pre-contact history")
        i, j = steps.flatten(), trials.flatten()
        ticks = (i[:, None] - torch.arange(HISTORY - 1, -1, -1)).flatten()
        ids = j.repeat_interleave(HISTORY)
        state = unpack(base["state"][ticks, ids])
        hist = frame(state, joints.default, base["b_target"][ticks - 1, ids]).view(
            len(i), HISTORY, -1
        )
        cmd = geo.command(unpack(base["state"][i, j]))
        mask = torch.ones(hist.shape[:2], dtype=torch.bool)
        scans = split_scans(base["b_scan"][i, j], edit["b_scan"][i, j])
        a, m, h, b = [joints.targets(act(actor, hist, mask, cmd, x)) for x in scans]
        for result, d in [(a, base), (b, edit)]:
            torch.testing.assert_close(result, d["b_target"][i, j], atol=2e-5, rtol=0)

        def rms(x):
            return x.reshape(n, -1).square().mean(1).sqrt()

        for k in range(n):
            yield {
                "batch": folder.name,
                "case": case,
                "trial": k,
                "mask_rad": float(rms(m - a)[k]),
                "height_rad": float(rms(h - a)[k]),
                "both_rad": float(rms(b - a)[k]),
                "mask_frames": int(
                    ((scans[1] != scans[0]).any(-1).view(n, -1))[k].sum()
                ),
                "height_frames": int(
                    ((scans[2] - scans[0]).abs().amax(-1) > 0.001).view(n, -1)[k].sum()
                ),
            }


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    cp = torch.load(args.checkpoint, map_location="cpu", weights_only=True, mmap=True)
    with args.checkpoint.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    cfg = cp["config"]
    actor = StepActor(cfg).eval()
    actor.load_state_dict(cp["ema"])
    atlas = scene("stairs", 1.95, 0.12)
    model = flat_model(foot_sensors=True, terrain=atlas, ground_plane=False)
    device = torch.device("cpu")
    joints = JointTargets(model, device, tgi_pose=cfg.get("tgi_pose", False))
    joints.linear_actions = cfg.get("linear_actions", False)
    geo = CourseGeometry(model, device, atlas.lookup(device))
    save(
        args.out,
        [
            r
            for name in ("pilot", "guided", "event")
            for r in analyze(args.root / name, actor, joints, geo, digest)
        ],
    )


if __name__ == "__main__":
    main()
