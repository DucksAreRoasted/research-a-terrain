"""Lock visibility heuristics on training courses and report untouched validation confusion."""

import argparse
import itertools
import json
from pathlib import Path

import torch
from audit_paired_returns import setup

from research_a.models.rollout import unpack
from research_a.online.start_sampling import describe


@torch.no_grad()
def collect(cp, split, rows, seed):
    env, geo, c = setup(cp, split, rows, 72, seed)
    c.collect(120, update_norm=False)
    g = torch.Generator(device=env.device).manual_seed(seed)
    all_info = []
    for _ in range(24):
        batch = c.replay.sample(72, generator=g, starts_only=True)
        branch = c.depth.branch(c.replay, batch)
        info = dict(stamps=branch.stamps)
        c.depth.features(
            unpack(batch["state"][:, 0]),
            branch.refs,
            batch["command"][:, 0],
            details=info,
        )
        height, hit = geo.terrain.query(info["xy"])
        # A six-centimetre true relief somewhere in the queried footprint is
        # the independent geometric target. Invisible relief stays in recall.
        h = height.reshape(-1, 2, 49)
        valid = hit.reshape_as(h)
        relief = (
            h.masked_fill(~valid, -torch.inf).amax(-1)
            - h.masked_fill(~valid, torch.inf).amin(-1)
        ) >= 0.06
        info.update(
            now=batch["start"],
            contact=batch["contact"][:, 0],
            relief=relief,
            env=batch["env"],
            age=c.replay.data["step"][batch["start"] % c.replay.capacity, batch["env"]],
        )
        all_info.append(info)
    return {k: torch.cat([i[k] for i in all_info]) for k in all_info[0]}


def score(data, thresholds, examples=False):
    stats = describe(data, data["now"], data["contact"], **thresholds)
    confusion = (
        (2 * stats["foot"] + data["relief"].long())
        .flatten()
        .bincount(minlength=8)
        .reshape(4, 2)
    )
    tp = confusion[3, 1]
    result = dict(
        thresholds=thresholds,
        per_foot_no_relief_relief=confusion.tolist(),
        d_f1=float(2 * tp / (confusion[3].sum() + confusion[:, 1].sum()).clamp_min(1)),
        start_counts=stats["group"].bincount(minlength=4).tolist(),
    )
    if examples:
        result["examples"] = []
        for group in range(4):
            for label in (False, True):
                indices = (
                    (stats["foot"] == group) & (data["relief"] == label)
                ).nonzero()
                if not len(indices):
                    continue
                i, j = indices[0]
                result["examples"].append(
                    dict(
                        env=int(data["env"][i]),
                        tick=int(data["now"][i]),
                        foot=int(j),
                        group=group,
                        relief=label,
                        **{
                            k: float(stats[k][i, j])
                            for k in (
                                "core",
                                "coverage",
                                "known",
                                "outside",
                                "spread",
                                "jump",
                                "youngest",
                                "oldest",
                            )
                        },
                    )
                )
        result["by_episode_age"] = (
            (
                4
                * torch.bucketize(
                    data["age"], data["age"].new_tensor([0, 5, 10, 20, 32, 50, 74])
                )
                + stats["group"]
            )
            .bincount(minlength=32)
            .reshape(8, 4)
            .tolist()
        )
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    cp = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    torch.manual_seed(108)
    train = collect(cp, "train", [0, 4, 8], 108)
    grid = [
        score(train, dict(span=s, edge=e, minimum=n))
        for s, e, n in itertools.product(
            (0.05, 0.04, 0.06, 0.08), (0.04, 0.03, 0.05, 0.06), (6, 4, 9)
        )
    ]
    locked = max(grid, key=lambda x: x["d_f1"])["thresholds"]
    validation = collect(cp, "validation", [2, 6], 109)
    report = dict(
        seed=108,
        checkpoint=args.checkpoint.name,
        train_rows=[0, 4, 8],
        validation_rows=[2, 6],
        target=">=6 cm true relief within each full footprint, including hidden regions",
        grid=grid,
        train=score(train, locked, True),
        validation=score(validation, locked, True),
    )
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(locked, report["train"]["d_f1"], report["validation"]["d_f1"])


if __name__ == "__main__":
    main()
