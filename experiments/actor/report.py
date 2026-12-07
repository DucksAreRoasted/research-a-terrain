"""Paired full-course validation. Bootstrap entire tiles within terrain kinds."""

import argparse
import json

import numpy as np

from experiments.actor.prepare import OUT
from research_a.terrains.geometry import KINDS
from scripts.collect_world_model import digest

MODES = ("base", "actor", "masked")
FIELDS = ("pass_rate", "fall_rate", "x", "duration", "speed", "score", "mean_reward")


def summarize(rows):
    result = {}
    by_tile = {mode: {r["tid"]: r for r in rows if r["mode"] == mode} for mode in MODES}
    assert all(set(run) == set(by_tile["base"]) for run in by_tile.values())
    assert len(rows) == 180 and len(by_tile["base"]) == 60
    for label in ["all", *KINDS]:
        keys = sorted(
            k
            for k, r in by_tile["base"].items()
            if label == "all" or r["kind"] == label
        )
        a = np.array(
            [
                [
                    [
                        float(r["status"] == "passed"),
                        float(r["status"] == "lost"),
                        *[r[k] for k in FIELDS[2:]],
                    ]
                    for r in [by_tile[mode][key] for key in keys]
                ]
                for mode in MODES
            ]
        )
        assert np.isfinite(a).all()
        rng = np.random.default_rng(108)
        groups = np.array([by_tile["base"][key]["kind"] for key in keys])
        idx = np.column_stack(
            [
                rng.choice(
                    np.flatnonzero(groups == k), size=(5000, int((groups == k).sum()))
                )
                for k in np.unique(groups)
            ]
        )
        stats = {
            m: dict(
                zip(FIELDS, v.mean(0).tolist()),
                passed=int(v[:, 0].sum()),
                lost=int(v[:, 1].sum()),
            )
            for m, v in zip(MODES, a)
        }
        for name, other in (("vs_base", 0), ("vs_masked", 2)):
            delta = a[1] - a[other]
            ci = np.percentile(delta[idx].mean(1), [2.5, 97.5], axis=0)
            stats[name] = {
                "mean": dict(zip(FIELDS, delta.mean(0).tolist())),
                "ci95": dict(zip(FIELDS, ci.T.tolist())),
                "gained": [k for k, x in zip(keys, delta[:, 0]) if x > 0],
                "lost": [k for k, x in zip(keys, delta[:, 0]) if x < 0],
            }
        result[label] = stats
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--v2", action="store_true")
    parser.add_argument("--proprio", action="store_true")
    args = parser.parse_args()
    v2 = args.v2 or args.proprio
    out = OUT.parent / "actor_reward_v2" if v2 else OUT
    training = json.loads((out / "training.json").read_text())
    assert training["sha256"] == digest(out / "best.pt")
    r = summarize(json.loads((out / "closed_loop.json").read_text()))
    if v2:
        old = json.loads((OUT / "closed_loop.json").read_text())
        rows = json.loads((out / "closed_loop.json").read_text())
        assert [v for v in old if v["mode"] == "base"] == [
            v for v in rows if v["mode"] == "base"
        ]
        paired = summarize(
            [v for v in rows if v["mode"] != "base"]
            + [dict(v, mode="base") for v in old if v["mode"] == "actor"]
        )
        for key, stats in r.items():
            stats["vs_v1"] = paired[key]["vs_base"]
    if args.proprio:
        directory = OUT.parent / "actor_proprio_v2"
        meta = json.loads((directory / "training.json").read_text())
        assert meta["sha256"] == digest(directory / "best.pt")
        assert meta["task_reward"]["proprio"]
        for key in ("seed", "policy", "world", "train", "validation", "steps"):
            assert meta[key] == training[key]
        control = json.loads((directory / "closed_loop.json").read_text())
        assert all(v["mode"] == "proprio" for v in control)
        matched = summarize(
            [v for v in rows if v["mode"] != "base"]
            + [dict(v, mode="base") for v in control]
        )
        for key, stats in r.items():
            stats["proprio"] = matched[key]["base"]
            stats["vs_proprio"] = matched[key]["vs_base"]
    d = dict(np.load(out / "validation.npz"))
    delta = d["actor"] - d["base"]
    r["imagination"] = {
        "starts": len(delta),
        "gain": float(delta.mean()),
        "better": float((delta > 0).mean()),
        "episode_mean_gain": float(
            np.mean([delta[d["ids"] == i].mean() for i in np.unique(d["ids"])])
        ),
    }
    (out / "report.json").write_text(json.dumps(r, indent=2, allow_nan=False) + "\n")
    print(r["all"])
    for k in KINDS:
        print(k, [r[k][m]["passed"] for m in MODES])


if __name__ == "__main__":
    main()
