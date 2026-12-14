"""Offline B world-model comparison using two snapshots of its own physical replay."""

import argparse
import copy
import hashlib
import json
from functools import partial
from pathlib import Path

import torch
from summarize_transfer import checkpoint_sha256

from research_a.online.continuous_course import expand_specs
from research_a.online.dynamics import new_model, training_losses, update
from research_a.online.env import flat_model
from research_a.online.optimization import tgi_optimizers
from research_a.online.replay import HISTORY, HORIZON, OnlineReplay
from research_a.online.terrain_course import (
    CourseGeometry,
    TerrainCourse,
    stage_specs,
)

FIELDS = ("state", "previous", "target", "next_contact", "foot_force")


class WindowPool:
    def __init__(self, checkpoint, moving):
        snapshot = checkpoint["restart"]["replay"]
        self.replay = OnlineReplay(
            snapshot["data"]["state"].shape[1], "cpu", snapshot["capacity"]
        )
        self.replay.count = snapshot["count"]
        self.replay.generation = snapshot["generation"]
        data = snapshot["data"]
        # read() reconstructs each prefix and checks episode identity and slot generation.
        self.replay.data = {
            key: data[key]
            for key in (*FIELDS, "frame", "episode", "step", "next_state")
        }
        ticks = torch.arange(
            self.replay.oldest + HISTORY - 1, self.replay.count - HORIZON + 1
        )
        worlds = torch.arange(self.replay.num_envs)
        positions = ticks[:, None] % self.replay.capacity
        valid = self.replay._eligible(ticks[:, None], worlds[None], HORIZON)
        if moving:
            valid &= data["contact"][positions[:, 0]].sum(-1) == 1
            valid &= data["state"][positions[:, 0], :, 36] > 0.10
        self.pools = {}
        for split, select in (("fit", worlds % 8 != 0), ("check", worlds % 8 == 0)):
            t, e = (valid & select).nonzero(as_tuple=True)
            if not len(t):
                raise ValueError(f"No {split} windows")
            self.pools[split] = torch.stack((ticks[t], e), 1)

    def draw(self, split, n, rng, digest=None):
        pool = self.pools[split]
        pairs = pool[torch.randint(len(pool), (n,), generator=rng)]
        if digest is not None:
            digest.update(pairs.numpy().tobytes())
        t, e = pairs.unbind(1)
        b = self.replay.read(t, e)
        return {k: b[k].cuda() for k in FIELDS}


@torch.no_grad()
def validate(model, geo, checks):
    return {
        key: [float(x) for x in training_losses(model, geo, batch)]
        for key, batch in checks.items()
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("recent", type=Path)
    p.add_argument("early", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--updates", type=int, default=256)
    p.add_argument("--seed", type=int, default=734)
    p.add_argument(
        "--compare-objectives",
        action="store_true",
        help="Compare three state-error objectives on identical uniform early/late training windows",
    )
    args = p.parse_args()
    if args.batch < 2 or args.batch % 2 or args.updates < 1:
        p.error("Expected a positive update count and even batch size")
    args.output.mkdir(parents=True, exist_ok=False)
    ref, early = (
        torch.load(x, map_location="cpu", mmap=True, weights_only=True)
        for x in (args.recent, args.early)
    )
    cfg, run = ref["config"], ref["run"]
    if (
        cfg != early["config"]
        or run["replay_geometry"] != early["run"]["replay_geometry"]
        or run["seed"] != early["run"]["seed"]
        or early["round"] >= ref["round"]
    ):
        raise ValueError("Expected two ordered replay snapshots of the same run")
    recent, moving = (
        WindowPool(ref, False),
        WindowPool(early, not args.compare_objectives),
    )
    atlas = TerrainCourse(
        expand_specs(
            stage_specs(
                run["transfer_stage"], "train", run["train_rows"], run["variants"],
                box_layout=run.get("box_layout", "v1"),
            ),
            center_first=run.get("box_center_first", False),
        ),
        pit_floor=run["pit_floor"],
    )
    if atlas.replay_geometry() != run["replay_geometry"]:
        raise ValueError("Mismatch with the training scene")
    device = torch.device("cuda")
    mj_model = flat_model(foot_sensors=True, terrain=atlas, ground_plane=False)
    geo = CourseGeometry(mj_model, device, atlas.lookup(device))
    geo.configure_world(cfg, atlas)
    summary = {
        "sources": {
            name: checkpoint_sha256(path)
            for name, path in (("recent", args.recent), ("early", args.early))
        },
        "environment_holdout": "world % 8 == 0 excluded from offline refitting",
        "updates": args.updates,
        "batch": args.batch,
        "seed": args.seed,
        "early_filter": "all eligible windows"
        if args.compare_objectives
        else "one foot in pre-action contact, world vx > 0.10 m/s",
        "windows": {
            name: {k: len(v) for k, v in pool.pools.items()}
            for name, pool in (("recent", recent), ("early", moving))
        },
        "results": {},
    }
    check_rng = torch.Generator().manual_seed(args.seed + 1)
    checks = {
        name: pool.draw("check", 512, check_rng)
        for name, pool in (("recent", recent), ("early", moving))
    }
    arms = (("recent_only", recent, "delta"), ("mixed_early", moving, "delta"))
    if args.compare_objectives:
        arms = [(name, moving, name) for name in ("delta", "delta_floor", "successor")]
    for name, other, target in arms:
        digest = hashlib.sha256()
        loss_fn = partial(training_losses, error_target=target)
        model = new_model(device, cfg)
        model.load_state_dict(ref["model"])
        opts = tgi_optimizers(model, "world", run["wm_lr"])
        for opt, state in zip(opts, ref["wm_optimizers"], strict=True):
            opt.load_state_dict(copy.deepcopy(state))
        left_rng = torch.Generator().manual_seed(args.seed)
        right_rng = torch.Generator().manual_seed(args.seed + 2)

        before = validate(model, geo, checks)
        for _ in range(args.updates):
            left, right = (
                recent.draw("fit", args.batch // 2, left_rng, digest),
                other.draw("fit", args.batch // 2, right_rng, digest),
            )
            update(
                model,
                geo,
                opts,
                {k: torch.cat((left[k], right[k])) for k in FIELDS},
                loss_fn=loss_fn,
            )
        after = validate(model, geo, checks)
        torch.save(model.state_dict(), args.output / f"{name}.pt")
        summary["results"][name] = {
            "before": before,
            "after": after,
            "readout_objective": "delta",
            "training_objective": target,
            "sample_indices_sha256": digest.hexdigest(),
        }
        print(name, summary["results"][name], flush=True)
    if (
        args.compare_objectives
        and len({arm["sample_indices_sha256"] for arm in summary["results"].values()})
        != 1
    ):
        raise RuntimeError("Paired objectives received different samples")
    (args.output / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
