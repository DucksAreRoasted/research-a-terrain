"""P38. Paired timing and pulse contrasts for symmetric stepping stones."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ID = ["seed", "side", "start"]
ARM = ["release", "stop"]
OUTCOMES = [
    "left32",
    "right",
    "chain",
    "alive80",
    "third",
    "stable3",
    "fourth",
    "passed",
]
EXPECTED = {
    (0, 0),
    (0, 28),
    (12, 0),
    (12, 12),
    (12, 28),
    (20, 0),
    (20, 20),
    (20, 28),
    (32, 0),
    (32, 12),
    (32, 20),
    (32, 28),
}


def audit(z):
    start = z["start"]
    assert np.array_equal(start, np.arange(len(start)) % 64)
    for key in ("state", "prev", "warm"):
        np.testing.assert_array_equal(z[key], z[key][:64][start])
    tick = np.arange(32)[:, None]
    joint = z["joints"]
    residual = (
        np.maximum(0, np.sin(np.pi * np.minimum(tick + 1, 28) / 28))
        * 0.12
        * int(z["side"])
        * (tick < z["stop"])
    )
    expected = z["base"][:, start].copy()
    expected[:, :, joint[0]] += residual
    expected[:, :, joint[1]] -= residual
    expected = np.clip(expected, *z["limits"])
    prefix = tick < z["release"]
    np.testing.assert_allclose(z["target"][prefix], expected[prefix], rtol=0, atol=3e-7)
    for r in (0, 12, 20):
        # Causal handoff: feedback differs from the archived open-loop targets.
        rows = (z["release"] == r) & (z["length"] > r)
        if np.max(abs(z["target"][r, rows] - expected[r, rows])) < 1e-5:
            raise ValueError("No live-action change")
    assert (z["local"][z["local"] >= 0] + 20 <= 320).all()


def read(path):
    with np.load(path) as f:
        z = dict(f)
    audit(z)
    reach = z["reach"]
    held = z["steady"]
    left = z["local"][:, 0, 1]
    # Right-foot support must begin after the left-foot support onset.
    right = held[:, 1, 1:3]
    chain = (left >= 0) & (right > left[:, None]).any(1)
    d = pd.DataFrame({k: z[k] for k in (*ID, *ARM, "rep", "length", "passed")})
    d["left32"] = left >= 0
    d["right"] = (right >= 0).any(1)
    d["chain"] = chain
    d["alive80"] = z["length"] > 80
    d["third"] = (reach[:, :, 2] >= 0).any(1)
    d["stable3"] = (held[:, :, 2] >= 0).any(1)
    d["fourth"] = (reach[:, :, 3] >= 0).any(1)
    d["left_ms"] = np.where(left >= 0, left * 2, np.nan)
    d["right_ms"] = np.where(right >= 0, right * 2, np.inf).min(1)
    d["right_ms"] = d.right_ms.replace(np.inf, np.nan)
    d["first2"] = np.where(reach[:, :, 1] >= 0, reach[:, :, 1] * 2, np.inf).min(1)
    d["first2"] = d.first2.replace(np.inf, np.nan)
    for t in (12, 16, 20, 28, 32):
        ok = z["length"] >= t
        for foot, name in enumerate(("left", "right")):
            d[f"{name}_y{t}"] = np.where(ok, z["feet"][t - 1, :, foot, 1], np.nan)
        d[f"body_y{t}"] = np.where(ok, z["body"][t - 1, :, 1], np.nan)
    for r in (12, 20):
        jump = np.max(abs(z["target"][r] - z["target"][r - 1]), axis=1)
        d[f"jump{r}"] = np.where(z["length"] > r, jump, np.nan)
    hip, ankle = z["joints"]
    active = np.arange(28)[:, None] < z["length"]
    d["active28"] = active.sum(0)
    for joint, name in ((hip, "hip"), (ankle, "ankle")):
        tgt = z["target"][:28, :, joint]
        at_bound = (np.abs(tgt - z["limits"][0, joint]) < 1e-6) | (
            np.abs(tgt - z["limits"][1, joint]) < 1e-6
        )
        d[f"bound_{name}"] = (at_bound & active).sum(0)
    for lo, hi in ((0, 12), (12, 20), (20, 28)):
        roll = (z["target"][lo:hi, :, hip] - z["target"][lo:hi, :, ankle]) / 2
        d[f"roll{hi}"] = np.where(z["length"] >= hi, roll.mean(0), np.nan)
    return d, {k: z[k] for k in ("state", "warm", "prev", "base")}


def stable(d):
    if d.duplicated(ID + ARM + ["rep"]).any() or set(d.rep) != {0, 1}:
        raise ValueError("Duplicate or invalid repeat")
    if (
        set(d[ARM].itertuples(index=False, name=None)) != EXPECTED
        or not d.groupby(ID).size().eq(len(EXPECTED) * 2).all()
    ):
        raise ValueError("Incomplete factorial")
    g = d.groupby(ID + ARM)[OUTCOMES]
    a = g.min().astype(int)
    a["repeats_disagree_third"] = (g.max().third != g.min().third).astype(int)
    return a.reset_index()


def contrasts(s):
    arms = {
        (r, p): g.set_index(ID)[OUTCOMES].sort_index() for (r, p), g in s.groupby(ARM)
    }
    pairs = []

    def add(kind, left, right):
        a, b = arms[left], arms[right]
        if not a.index.equals(b.index):
            raise ValueError("Unmatched starts")
        for outcome in OUTCOMES:
            gain = (b[outcome] > a[outcome]).sum()
            loss = (b[outcome] < a[outcome]).sum()
            pairs.append(
                {
                    "kind": kind,
                    "r0": left[0],
                    "p0": left[1],
                    "r1": right[0],
                    "p1": right[1],
                    "outcome": outcome,
                    "n": len(a),
                    "before": a[outcome].sum(),
                    "after": b[outcome].sum(),
                    "gain": gain,
                    "loss": loss,
                    "net": gain - loss,
                }
            )

    for r in (0, 12, 20, 32):
        add("pulse", (r, 0), (r, 28))
        if r != 32:
            for p in (0, 28):
                add("feedback", (32, p), (r, p))
        if r in (12, 20):
            add("feedback", (32, r), (r, r))
            for stop in (r, 32):
                add("truncate", (stop, 28), (stop, r))
    return pd.DataFrame(pairs)


def support_transitions(s):
    """Stratify by both observed potential outcomes. Diagnostic, never used as policy input."""
    a = s[s.stop == 0].set_index(ID + ["release"]).sort_index()
    b = s[s.stop == 28].set_index(ID + ["release"]).sort_index()
    if not a.index.equals(b.index):
        raise ValueError("Unmatched starts")
    key = (a.left32 * 2 + b.left32).map(
        {0: "neither", 1: "rescued", 2: "lost", 3: "both"}
    )
    result = pd.DataFrame({"support": key, "n": 1})
    for metric in ("right", "chain", "third", "stable3", "fourth"):
        result["no_" + metric] = a[metric]
        result["full_" + metric] = b[metric]
        result["won_" + metric] = (b[metric] > a[metric]).astype(int)
        result["lost_" + metric] = (b[metric] < a[metric]).astype(int)
    return (
        result.reset_index()
        .groupby(["release", "side", "support"])
        .sum()
        .drop(columns=["seed", "start"])
    )


def response(d):
    # Subtract matched no-pulse execution at the same handoff. Positive means
    # the foot moved toward the chosen stone. Require valid observations.
    a = d[d.stop == 28].set_index(ID + ["release", "rep"]).sort_index()
    b = d[d.stop == 0].set_index(ID + ["release", "rep"]).sort_index()
    if not a.index.equals(b.index):
        raise ValueError("Response controls missing")
    keys = [k for k in a if k.startswith(("roll", "left_y", "right_y", "body_y"))]
    delta = (a[keys] - b[keys]).mul(a.index.get_level_values("side").to_numpy(), axis=0)
    delta = delta.groupby(level=ID + ["release"]).mean().reset_index()
    return delta


def report(src, out):
    trials = []
    for seed in (4011, 4111):
        for side in (-1, 1):
            d, info = read(src / str(seed) / f"side{side}.npz")
            assert d.seed.eq(seed).all() and d.side.eq(side).all() and len(d) == 1536
            if side == -1:
                ref = info
            else:
                for k in ref:
                    np.testing.assert_array_equal(ref[k], info[k])
            trials.append(d)
    d = pd.concat(trials, ignore_index=True)
    s = stable(d)
    out.mkdir(exist_ok=True, parents=True)
    d.to_csv(
        out / "trials.csv.gz", index=False, compression={"method": "gzip", "mtime": 0}
    )
    support_transitions(s).to_csv(out / "transitions.csv")
    response(d).to_csv(out / "response.csv", index=False)
    limits = d.groupby(["side", *ARM])[["bound_hip", "bound_ankle", "active28"]].sum()
    for joint in ("hip", "ankle"):
        limits[f"rate_{joint}"] = limits[f"bound_{joint}"] / limits.active28
    limits.to_csv(out / "limits.csv")
    s.groupby(["seed", "side", *ARM]).sum().drop(columns="start").to_csv(
        out / "strata.csv"
    )
    g = s.groupby(ARM).sum()[OUTCOMES + ["repeats_disagree_third"]]
    g.to_csv(out / "summary.csv")
    contrasts(s).to_csv(out / "contrasts.csv", index=False)
    print(g.to_string())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("src", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    report(args.src, args.out)
