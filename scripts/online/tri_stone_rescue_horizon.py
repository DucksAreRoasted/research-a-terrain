"""P40. Compare causal prefixes and retrospective target replay on paired rescue trials."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.online.tri_analyze import returns
from scripts.online.tri_stone_rank_report import concordance
from scripts.online.tri_stone_rescue_report import KEY, extract, matrices, projection

H = (32, 48, 64)


def covered(onset, h):
    return ((onset >= 0) & (onset + 20 <= h * 10)).any(-1)


def scores(z, h):
    stop = np.arange(1, h + 1)[:, None] >= z["length"]
    out = {"physics": returns(z["reward"][:h], stop)}
    for mode in ("wm", "forced"):
        a = {
            f"wm_{k}": z[f"{mode}_{k}"][:h]
            for k in ("failed", "contact", "feet", "reward")
        }
        if mode == "forced":
            a["wm_failed"] = a["wm_failed"] | stop
        out[mode] = returns(a["wm_reward"], a["wm_failed"])
        out[mode + "_cover"] = projection(dict(a, top=z["top"], start=z["start"]))
    return out


def read(path):
    d = extract(path)
    with np.load(path) as f:
        z = dict(f)
    assert (
        z["refresh"]
        and len(z["reward"]) == 64
        and all(np.isfinite(v).all() for v in z.values())
    )
    keep = d.eligible.to_numpy() & (z["rep"] == 0)
    for h in H:
        d[f"in{h}"] = covered(z["steady"][:, 1, 1:3], h)
        d[f"wm_alive{h}"] = ~z["wm_failed"][:h].any(0)
        for k, v in scores(z, h).items():
            d[f"{k}{h}"] = v
    np.testing.assert_allclose(d.wm64, d.wm)
    np.testing.assert_allclose(d.wm_cover64, d.cover)
    drift = []
    for h in range(8, 65, 8):
        alive = keep & (z["length"] > h)
        common = alive.copy()
        for m in ("wm", "forced"):
            common &= ~z[m + "_failed"][:h].any(0)
        row = {
            "seed": int(z["seed"]),
            "side": int(z["side"]),
            "h": h,
            "n": keep.sum(),
            "alive": alive.sum(),
            "common": common.sum(),
            "target": z["action_rmse"][h - 1, common].sum(dtype=float),
        }
        for mode in ("wm", "forced"):
            dead = z[mode + "_failed"][:h].any(0)
            row[mode + "_early"] = (alive & dead).sum()
            row[mode + "_miss"] = (keep & ~alive & ~dead).sum()
            for key, delta in [
                (
                    "foot",
                    z[mode + "_feet"][h - 1, :, 1] - z["actual_feet"][h - 1, :, 1],
                ),
                ("root", z[mode + "_pos"][h - 1] - z["pose"][h - 1, :, :3]),
            ]:
                row[mode + "_" + key] = (
                    np.linalg.norm(delta[common], axis=1).sum(dtype=float) * 100
                )
        drift.append(row)
    return d, pd.DataFrame(drift)


def report(d):
    first, _ = matrices(d)
    a = d[d.eligible].sort_values(KEY + ["rep", "action"])

    def get(k):
        return a[k].to_numpy().reshape(-1, 2, 7)

    n = len(first)
    i = np.arange(n)
    y = get("joint").all(1).astype(int)
    rows = []
    for h in H:
        for name in (
            "0",
            "2",
            "wm",
            "wm_cover",
            "forced",
            "forced_cover",
            "physics",
            "safe_wm",
            "safe_physics",
        ):
            if name.isdigit():
                pick = np.full(n, int(name))
                count, pairs, acc = 0, 0, np.nan
            else:
                s = get(name.removeprefix("safe_") + str(h))
                if name.startswith("safe_"):
                    alive = (
                        get(f"wm_alive{h}") if name == "safe_wm" else get("length") > h
                    )
                    s = s + alive * (1 + np.ptp(s, axis=2, keepdims=True))
                if name.startswith("wm"):
                    np.testing.assert_allclose(s[:, 0], s[:, 1], atol=2e-5, rtol=0)
                pick = s[:, 0].argmax(1)
                count, pairs, acc = concordance(s[:, 0], y)
            row = {
                "h": h,
                "rule": name,
                "n": n,
                "possible": y.max(1).sum(),
                "ended_among_possible": (
                    (get("length")[i, 0, pick] <= h) & y.any(1)
                ).sum(),
                "informative": count,
                "pairs": pairs,
                "acc": acc,
                "pick2": (pick == 2).sum(),
                "rep1": get("joint")[i, 1, pick].sum(),
            }
            for key in ("joint", "right", "third", "fourth", "passed", f"in{h}"):
                row["within" if key.startswith("in") else key] = (
                    get(key).all(1)[i, pick].sum()
                )
            rows.append(row)
    return pd.DataFrame(rows)


def main(root):
    ds, ts = zip(*(read(p) for p in sorted(root.glob("*/side*.npz"))))
    d = pd.concat(ds, ignore_index=True)
    drift = pd.concat(ts).groupby("h").sum().drop(columns=["seed", "side"])
    for k in ["target", "wm_foot", "wm_root", "forced_foot", "forced_root"]:
        drift[k] /= drift.common
    drift.to_csv(root / "drift.csv")
    d.to_csv(
        root / "trials.csv.gz", index=False, compression={"method": "gzip", "mtime": 0}
    )
    summary = report(d)
    summary.to_csv(root / "selection.csv", index=False)
    pd.concat(
        [report(g).assign(seed=s, side=b) for (s, b), g in d.groupby(["seed", "side"])]
    ).to_csv(root / "strata.csv", index=False)
    print(summary.round(3).to_string(index=False))
    print(drift.round(3).to_string())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    main(**vars(p.parse_args()))
