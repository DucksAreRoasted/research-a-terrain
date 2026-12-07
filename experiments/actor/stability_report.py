"""Crossed bootstrap: resample training seeds and terrain tiles, preserving pairs."""

import json

import numpy as np

from experiments.actor.stability import OUT, SEEDS, SHA
from research_a.terrains.library import config_from_id
from scripts.collect_world_model import ROOT, digest

METRICS = ("distance_m", "pass_rate", "speed_m_s", "fall_rate", "support", "edge_risk")
MODES = ("actor", "masked", "base")


def summary(delta, groups, plan):
    """One common draw of tiles for every selected seed within a replicate."""
    groups = np.asarray(groups)
    n, t, m = delta.shape
    assert t == len(groups) and m == len(METRICS) and np.isfinite(delta).all()
    rng = np.random.default_rng(plan["seed"])
    samples = []
    strata = [np.flatnonzero(groups == v) for v in np.unique(groups)]
    count = plan["resamples"]
    for start in range(0, count, 250):
        b = min(250, count - start)
        seeds = rng.integers(0, n, (b, n))
        tiles = np.column_stack([rng.choice(g, (b, len(g))) for g in strata])
        samples.append(delta[seeds[:, :, None], tiles[:, None, :]].mean((1, 2)))
    ci = np.percentile(np.vstack(samples), [2.5, 97.5], axis=0)
    seed_means = delta.mean(1)
    return {
        key: dict(
            mean=float(seed_means[:, j].mean()),
            ci95=ci[:, j].tolist(),
            positive_seeds=int((seed_means[:, j] > 0).sum()),
            by_seed=seed_means[:, j].tolist(),
        )
        for j, key in enumerate(METRICS)
    }


def compare(delta, groups, plan):
    full = summary(delta, groups, plan)
    fresh = summary(delta[1:], groups, plan)
    for k in METRICS[:2]:
        full[k]["stable"] = bool(
            full[k]["positive_seeds"] >= 4
            and full[k]["ci95"][0] > 0
            and fresh[k]["ci95"][0] > 0
        )
    return dict(all=full, new_seeds=fresh, frozen=summary(delta[:1], groups, plan))


def load(plan):
    keys = list(plan["tiles"])
    base = {}
    logs = {}
    data = []
    for seed in SEEDS:
        folder = OUT / str(seed)
        meta = json.loads((folder / "training.json").read_text())
        sha = digest(folder / "best.pt")
        assert sha == meta["sha256"] and meta["seed"] == seed
        assert meta["policy"] == plan["policy"] and meta["world"] == plan["world"]
        assert (
            len(meta["history"]) == 8
            and meta["best"] == max(meta["history"], key=lambda x: x["gain"])["epoch"]
        )
        logs[seed] = dict(sha=sha, epoch=meta["best"])
        rows = json.loads((folder / "closed_loop.json").read_text())
        contacts = json.loads((folder / "contacts.json").read_text())
        assert len(contacts) == len(rows)
        by_key = {(v["mode"], v["tid"]): v for v in contacts}
        runs = {}
        for r in rows:
            tid, mode = r["tid"], r["mode"]
            assert (
                tid in keys and mode in MODES and r["seed"] == seed and r["sha"] == sha
            )
            assert (mode, tid) not in runs and config_from_id(tid).kind == r["kind"]
            assert r["status"] in ("passed", "lost", "timeout")
            assert (r["x"] > 6.95) == (r["status"] == "passed")
            assert digest(folder / "runs" / f"{mode}_{tid}.npz") == r["trace"]
            contact = by_key[mode, tid]
            assert contact["seed"] == seed and contact["trace"] == r["trace"]
            runs[mode, tid] = [
                r["x"],
                float(r["status"] == "passed"),
                r["speed"],
                float(r["status"] == "lost"),
                contact["support"],
                contact["edge_risk"],
            ]
        if seed == 108:
            assert sha == SHA
            base = {key: v for key, v in runs.items() if key[0] == "base"}
        else:
            assert not any(k[0] == "base" for k in runs)
            runs.update(base)
        assert len(runs) == 3 * len(keys)
        data.append([[runs[m, k] for k in keys] for m in MODES])
    assert len({r["sha"] for r in logs.values()}) == len(SEEDS)
    return np.array(data), logs


def main():
    plan = json.loads((OUT / "protocol.json").read_text())
    assert (
        plan["seeds"] == list(SEEDS)
        and digest(ROOT / "actor_h8_selective/best.pt") == SHA
    )
    groups = np.array([config_from_id(k).kind for k in plan["tiles"]])
    a, logs = load(plan)
    report = dict(
        protocol=digest(OUT / "protocol.json"),
        seeds=logs,
        tiles=len(groups),
        runs=len(groups) * (2 * len(SEEDS) + 1),
        results={},
    )
    for name in ["all", *np.unique(groups)]:
        mask = np.ones(len(groups), bool) if name == "all" else groups == name
        b = a[:, :, mask]
        stats = {"tiles": int(mask.sum())}
        for j, mode in enumerate(MODES):
            stats[mode] = dict(
                zip(METRICS, b[:, j].mean((0, 1)).tolist()),
                passed=b[:, j, :, 1].sum(1).astype(int).tolist(),
                distances=b[:, j, :, 0].mean(1).tolist(),
            )
        for j, mode in enumerate(MODES[1:], 1):
            d = b[:, 0] - b[:, j]
            comp = compare(d, groups[mask], plan)
            comp["gained"] = (d[:, :, 1] > 0).sum(1).tolist()
            comp["lost"] = (d[:, :, 1] < 0).sum(1).tolist()
            stats["vs_" + mode] = comp
        report["results"][name] = stats
    (OUT / "report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print(report["results"]["all"]["vs_masked"]["all"])


if __name__ == "__main__":
    main()
