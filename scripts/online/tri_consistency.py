"""P3 common-state action ranking. Decisions never use hidden geometries or simulator labels."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.online.tri_analyze import returns
from scripts.online.tri_neighborhood import EDITS, FORK, PULSES, SHA, H, parameters

VISIBLE = ("center", "near", "far", "up", "down", "left", "right", "narrow")
HIDDEN = ("hidden_a", "hidden_b")
EPS = 0.005


def read(folder):
    meta = json.loads((folder / "protocol.json").read_text())
    if meta["sha256"] != SHA or meta["fork"] != FORK or tuple(meta["modes"]) != PULSES:
        raise ValueError("Wrong protocol")
    n = 6 * meta["repeats"]
    with np.load(folder / "prefix.npz") as z:
        ids = np.flatnonzero(z["keep"])
        ref = z["scan"][ids]
        if (z["clearance"][ids] <= 0.01).any():
            raise ValueError("Unsafe prefix")
    frames = []
    for edit in EDITS:
        params = parameters(meta["split"], edit)
        np.testing.assert_allclose(meta["geometries"][edit], params)
        with np.load(folder / f"{edit}.npz") as z:

            def matrix(a, n=n, ids=ids):
                return a.reshape(6, n).T[ids]

            w = matrix(returns(z["wm_reward"], z["wm_failed"]))
            real = matrix(returns(z["reward"][:H], z["failed"][:H]))
            delta = np.abs(z["scan"][ids] - ref)
            assert np.isfinite(delta).all()
            np.testing.assert_allclose(delta.reshape(-1, 2, 51)[:, :, :2], 0, atol=2e-6)
            np.testing.assert_allclose(w[:, 0], w[:, 5], atol=2e-5)
            data = {
                "wm": w,
                "physics": real,
                "end32": matrix(z["failed"][:H].any(0)).astype(int),
            }
            if edit in ("center", *HIDDEN):
                if len(z["failed"]) != 96:
                    raise ValueError("Missing follow-up")
                live = ~matrix(z["failed"].any(0))
                edge = np.array([params[k % 6][0] for k in ids])
                data.update(
                    survived=live.astype(int),
                    passed=(live & (matrix(z["x"][-1]) >= edge[:, None] + 0.5)).astype(
                        int
                    ),
                    long_return=matrix(returns(z["reward"], z["failed"])),
                )
            frame = pd.DataFrame({key: val.ravel() for key, val in data.items()})
            frames.append(
                frame.assign(
                    edit=edit,
                    anchor=np.repeat(ids % 6, 6),
                    trial=np.repeat(ids // 6, 6),
                    pulse=np.tile(np.arange(6), len(ids)),
                    scan_changed=np.repeat(delta.max(1) > 0.001, 6),
                )
            )
    return pd.concat(frames, ignore_index=True)


def rank(w):
    # [visible geometries, matched starts, candidates including baseline]
    gains = w - w[:, :, :1]
    avg = gains.mean(0)
    dev = gains.std(0)
    wins = gains.argmax(2)
    agreement = (wins[:, :, None] == np.arange(5)).mean(0)
    positive = (gains > EPS).mean(0)
    return (
        {
            "raw": gains[0],
            "mean": avg,
            "lcb": avg - 0.5 * dev,
            "worst": gains.min(0),
            "positive": np.where(
                (positive >= 0.75) | (np.arange(5) == 0), gains[0], -np.inf
            ),
        },
        agreement,
        positive,
    )


def choose(data):
    results = []
    # Steps have no lateral boundaries. Do not count identical replicas as independent votes.
    for anchor, d in data.groupby("anchor"):
        names = VISIBLE[:5] if anchor < 2 else VISIBLE
        a = (
            d[d.edit.isin(names) & (d.pulse != 5)]
            .pivot(index=["trial", "pulse"], columns="edit", values="wm")
            .sort_index()
        )
        w = a[list(names)].to_numpy().T.reshape(len(names), -1, 5)
        if not np.isfinite(w).all():
            raise ValueError("Incomplete candidate group")
        scores, agree, pos = rank(w)
        trials = a.index.get_level_values("trial")[::5]
        for rule, s in scores.items():
            for budget in ("natural", "half"):
                if rule == "positive" and budget == "half":
                    continue
                pick = 1 + s[:, 1:].argmax(1)
                idx = np.arange(len(pick))
                top = s[idx, pick]
                if budget == "natural":
                    on = top > 0
                else:
                    on = np.zeros_like(top, bool)
                    on[np.argsort(-top, kind="stable")[: len(pick) // 2]] = True
                j = np.where(on, pick, 0)
                results.append(
                    pd.DataFrame(
                        {
                            "anchor": anchor,
                            "trial": trials,
                            "rule": rule,
                            "budget": budget,
                            "pulse": j,
                            "best_nonzero": pick,
                            "agreement": agree[idx, j],
                            "positive_frac": pos[idx, j],
                            "forecast": scores["raw"][idx, j],
                        }
                    )
                )
    return pd.concat(results, ignore_index=True)


def measure(data, selection):
    key = ["anchor", "trial"]
    evidence = []
    for edit in ("center", *HIDDEN):
        real = data[data.edit == edit]
        paired = selection.merge(real, on=key + ["pulse"], validate="m:1")
        base = real[real.pulse == 0].set_index(key)
        for col in ("physics", "long_return", "passed", "survived"):
            paired[col + "_gain"] = (
                paired[col]
                - base.loc[pd.MultiIndex.from_frame(paired[key]), col].to_numpy()
            )
        if len(paired) != len(selection):
            raise ValueError("Missing evaluation labels")
        evidence.append(paired)
    return pd.concat(evidence, ignore_index=True)


def aggregate(d):
    # Statistics are per evaluated terrain and fork. Hidden variants share starts.
    y = d.physics_gain
    acted = d.pulse != 0
    return {
        "n": len(d),
        "acted": int(acted.sum()),
        "help": int((y > EPS).sum()),
        "harm": int((y < -EPS).sum()),
        "gain": y.mean(),
        "tail10": y[acted].nsmallest(max(1, int(np.ceil(acted.sum() * 0.1)))).mean(),
        "long_gain": d.long_return_gain.mean(),
        "passed": int(d.passed.sum()),
        "pass_delta": int(d.passed_gain.sum()),
        "survival_delta": int(d.survived_gain.sum()),
    }


def report(data):
    sel = choose(data)
    outcome = measure(data, sel)
    stats = []
    consistency = []
    for domain, d in [
        ("center", outcome[outcome.edit == "center"]),
        ("unseen", outcome[outcome.edit != "center"]),
    ]:
        for (rule, budget), g in d.groupby(["rule", "budget"]):
            stats.append(
                {"domain": domain, "rule": rule, "budget": budget, **aggregate(g)}
            )
        winners = d[(d.rule == "raw") & (d.budget == "natural") & (d.pulse != 0)]
        for label, g in [
            ("agree", winners[winners.agreement >= 0.75]),
            ("disagree", winners[winners.agreement < 0.75]),
            ("positive", winners[winners.positive_frac >= 0.75]),
            ("unstable", winners[winners.positive_frac < 0.75]),
        ]:
            if len(g):
                consistency.append(
                    {
                        "domain": domain,
                        "set": label,
                        "predicted_center": g.forecast.mean(),
                        **aggregate(g),
                    }
                )
    return sel, pd.DataFrame(stats), pd.DataFrame(consistency)


def diagnostics(data, sel):
    rows = []
    d = measure(data, sel)
    for (rule, budget), part in d.groupby(["rule", "budget"]):
        for (anchor, edit), subset in part.groupby(["anchor", "edit"]):
            rows.append(
                {
                    "rule": rule,
                    "budget": budget,
                    "anchor": anchor,
                    "edit": edit,
                    **aggregate(subset),
                }
            )
    checks = []
    for (anchor, edit), part in data.groupby(["anchor", "edit"]):
        table = part.pivot(index="trial", columns="pulse", values="physics")
        sham = (table[5] - table[0]).abs()
        row = {
            "anchor": anchor,
            "edit": edit,
            "sham95": sham.quantile(0.95),
            "scan_changed": part.scan_changed.mean(),
            "ends32": int(part.end32.sum()),
        }
        if edit == "center" or edit in HIDDEN:
            for key in ("passed", "survived"):
                a = part.pivot(index="trial", columns="pulse", values=key)
                row[key + "_flip"] = int((a[5] != a[0]).sum())
                row[key + "_base"] = int(a[0].sum())
                row[key + "_sham"] = int(a[5].sum())
        checks.append(row)
    return pd.DataFrame(rows), pd.DataFrame(checks)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    data = read(args.folder)
    sel, stats, cons = report(data)
    per_case, checks = diagnostics(data, sel)
    args.out.mkdir(exist_ok=True, parents=True)
    for name, df in [
        ("per_case", per_case),
        ("controls", checks),
        ("scores", data),
        ("decisions", sel),
        ("summary", stats),
        ("consistency", cons),
    ]:
        df.to_csv(args.out / f"{name}.csv", index=False, float_format="%.10f")
    (args.out / "protocol.json").write_text((args.folder / "protocol.json").read_text())
    print(stats.round(4).to_string(index=False))
    print(cons.round(4).to_string(index=False))
