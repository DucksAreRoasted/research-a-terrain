"""Frozen-state, one-update counterfactual with exact saved Muon and Adam moments."""

import argparse
import copy
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn.utils import parameters_to_vector

from research_a.online.actions import JointTargets
from research_a.online.collector import proprioception
from research_a.online.env import flat_model
from research_a.online.low_step import StepActor
from research_a.online.optimization import tgi_optimizers
from scripts.online.tri_factor import SHA

FULL = "adbcdbceb8856490f9765949824081facf144799a3969f932229b6d621e07420"


def inputs(path, joints):
    with np.load(path) as z:
        assert str(z["sha"]) == SHA and int(z["seed"]) == 1111
        families = z["families"][z["tile"]]
        rng = np.random.default_rng(8500)
        ids = np.concatenate(
            [
                rng.choice(np.flatnonzero(families == k), 512, replace=False)
                for k in np.unique(families)
            ]
        )

        def take(k):
            return torch.from_numpy(z[k].reshape(families.size, -1)[ids])

        frame = proprioception(take("state"), joints.default, take("previous"))
        obs = (
            frame[:, None],
            torch.ones(len(frame), 1, dtype=torch.bool),
            take("command"),
            take("terrain_observation"),
        )
    return obs, families.ravel()[ids]


@torch.no_grad()
def targets(actor, obs, joints):
    return joints.targets(actor.transform(actor.mean(*obs)).clamp(-10, 10))


def update(cp, g):
    actor = StepActor(cp["config"]).eval()
    actor.load_state_dict(cp["actor"])
    assert actor.single_frame
    opts = tgi_optimizers(actor, "actor", cp["run"]["actor_lr"])
    params = list(actor.parameters())
    offset = 0
    for p in params:
        p.grad = g[offset : offset + p.numel()].view_as(p).clone()
        offset += p.numel()
    assert offset == len(g)
    torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
    for opt, state in zip(opts, cp["actor_optimizers"], strict=True):
        opt.load_state_dict(copy.deepcopy(state))
        opt.step()
    return actor


def compare(a, b):
    a, b = a.double().flatten(), b.double().flatten()
    return [
        float(a.square().mean().sqrt()),
        float(b.square().mean().sqrt()),
        float((a - b).square().mean().sqrt()),
        float((a - b).norm() / a.norm()),
        float(a @ b / (a.norm() * b.norm())),
    ]


def consistency(pairs):
    # Each tensor is seed x snapshot x flattened observable. Match snapshot times.
    records = []
    for unit, values in pairs.items():
        (a, b), (c, d) = (
            torch.stack(values).double().reshape(2, 20, 2, -1).transpose(1, 2)
        )
        for j in range(21):
            old, first, other, second = [
                v[j] if j < 20 else v.mean(0) for v in (a, b, c, d)
            ]
            u = first - old
            v = second - other
            baseline = compare(old, other)
            effects = compare(u, v)
            records.append(
                [
                    unit,
                    350 + 50 * j if j < 20 else "mean_vector",
                    baseline[2],
                    baseline[4],
                    effects[0],
                    effects[1],
                    effects[4],
                    (effects[0] + effects[1]) / (2 * baseline[2]),
                ]
            )
    return pd.DataFrame(
        records,
        columns=[
            "unit",
            "stop",
            "between_old_rms",
            "old_cosine",
            "first_change_rms",
            "second_change_rms",
            "change_cosine",
            "relative_to_between",
        ],
    )


def run(checkpoint, holdout, raw, out, seeds):
    with checkpoint.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == FULL
    cp = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=True)
    actor = StepActor(cp["config"]).eval()
    actor.load_state_dict(cp["actor"])
    joints = JointTargets(flat_model(), "cpu", tgi_pose=cp["config"]["tgi_pose"])
    joints.linear_actions = cp["config"]["linear_actions"]
    obs, family = inputs(holdout, joints)
    base = targets(actor, obs, joints)
    params = parameters_to_vector(actor.parameters()).detach()
    pairs = {"gradient": [], "parameters": [], "rad": []}
    rows = []
    for seed in seeds:
        for stop in range(350, 1301, 50):
            with np.load(raw / str(seed) / f"shadow_{stop}.npz") as f:
                g = torch.tensor(f["grad"])
                delta = torch.tensor(f["delta"])
            a, b = update(cp, g), update(cp, g + delta)
            if stop == 350:
                repeat = update(cp, g)
                torch.testing.assert_close(
                    parameters_to_vector(repeat.parameters()),
                    parameters_to_vector(a.parameters()),
                    atol=0,
                    rtol=0,
                )
            pa, pb = [
                parameters_to_vector(m.parameters()).detach() - params for m in (a, b)
            ]
            ta, tb = [targets(m, obs, joints) - base for m in (a, b)]
            for unit, left, right in [
                ("gradient", g, g + delta),
                ("parameters", pa, pb),
                ("rad", ta, tb),
            ]:
                pairs[unit].append(torch.stack([left, right]))
            rows.append([seed, stop, "parameters", "all", *compare(pa, pb)])
            rows.append([seed, stop, "rad", "all", *compare(ta, tb)])
            for k in np.unique(family):
                rows.append(
                    [seed, stop, "rad", k, *compare(ta[family == k], tb[family == k])]
                )
    df = pd.DataFrame(
        rows,
        columns=[
            "seed",
            "stop",
            "unit",
            "family",
            "old_rms",
            "new_rms",
            "difference_rms",
            "relative",
            "cosine",
        ],
    )
    if not np.isfinite(df.select_dtypes(include="number")).all().all():
        raise ValueError("Invalid one-step comparison")
    out.mkdir(exist_ok=True, parents=True)
    if len(seeds) == 2:
        consistency(pairs).to_csv(
            out / "consistency.csv", index=False, float_format="%.10g"
        )
    df.to_csv(out / "update.csv", index=False, float_format="%.10g")
    print(
        df[df.family == "all"]
        .groupby(["seed", "unit"])
        .median(numeric_only=True)
        .to_string()
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ["checkpoint", "holdout", "raw", "out"]:
        p.add_argument(name, type=Path)
    p.add_argument("--seeds", nargs="+", type=int, default=[1212, 1313])
    args = p.parse_args()
    run(args.checkpoint, args.holdout, args.raw, args.out, args.seeds)
