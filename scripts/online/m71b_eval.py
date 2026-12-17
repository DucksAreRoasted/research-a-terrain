"""Predeclare selection on dev. Test once, without using regression to select."""

import json

import numpy as np
import pandas as pd
import torch
from m71_eval import KEYS, evaluate, heldout, physical_velocity, scores, weights
from m71b_data import OUT, PRIOR, SPLITS, STEPS
from m71b_train import CANDIDATES

MODES = ("original", "control", "joint", *CANDIDATES)


def load(step, cp, mode):
    if mode not in CANDIDATES:
        return weights(step, cp, mode)
    return torch.load(OUT / f"{mode}_{step}.pt", map_location="cpu", weights_only=True)


def summary(d, modes):
    records = []
    for mode in modes:
        safe = d[mode + "Safe"]
        err = (safe != d.mjSafe).sum()
        fp = (safe > d.mjSafe).sum()
        records.append(
            {
                "mode": mode,
                "n": len(d),
                "error": err,
                "false_safe": fp,
                "score": err + fp,
                "miss_terminal": ((d.mjFall == 1) & (d[mode + "Fall"] == 0)).sum(),
                "terminal_safe": ((d.mjFall == 1) & (safe == 1)).sum(),
                "fixed": ((d.originalErr == 1) & (safe == d.mjSafe)).sum(),
                "added": ((d.originalErr == 0) & (safe != d.mjSafe)).sum(),
            }
        )
    return pd.DataFrame(records).set_index("mode")


def audit_previous(step):
    z = dict(np.load(PRIOR / f"test_{step}.npz"))
    z["vel"] = physical_velocity(z)
    d = pd.read_csv(PRIOR / f"eval_{step}_test.csv")
    idx = {(r.j, r.t): i for i, r in d.iterrows()}
    for x in heldout(z):
        j, t = x["j"], x["t"]
        seq = {
            k: z[k][x["at"] - 25 : min(t + 90, int(z["active"][:, j].sum())), j]
            for k in KEYS
        }
        stable, _, c3, safe, *_ = scores(seq, 35, x["f"])
        assert stable
        i = idx[j, t]
        d.loc[i, "alignedSafe"] = safe
        d.loc[i, "alignedC3"] = c3
    assert d.alignedSafe.notna().all()
    return d


def block(name, modes):
    split, rows, seed = SPLITS[name]
    frames = []
    for step in STEPS:
        output = OUT / f"eval_{step}_{name}.csv"
        d = (
            pd.read_csv(output)
            if output.exists()
            else evaluate(
                step,
                modes=modes,
                load=load,
                directory=OUT,
                name=name,
                split=split,
                rows=rows,
                seed=seed,
            )
        )
        assert d.mjK.all() and not d.duplicated(["j", "t"]).any()
        frames.append(d)
    return pd.concat(frames, ignore_index=True)


def tables(frame, name, modes):
    totals = summary(frame, modes)
    totals.to_csv(OUT / f"{name}_summary.csv")
    for by in ["kind", "step"]:
        pd.concat(
            {k: summary(d, modes) for k, d in frame.groupby(by)}, names=[by]
        ).to_csv(OUT / f"{name}_{by}.csv")
    print(name, totals.to_string(), flush=True)
    return totals


def verify_seeds():
    for step in STEPS:
        seen = set()
        for name in ["train", "test", "dev", "holdout"]:
            with np.load(
                (PRIOR if name in ["train", "test"] else OUT) / f"{name}_{step}.npz"
            ) as z:
                ids = set(z["seeds"])
                assert not seen & ids and len(ids) == 18
                seen.update(ids)


def main():
    verify_seeds()
    dev = block("dev", MODES)
    s = tables(dev, "dev", MODES)
    winner = (
        s.loc[list(CANDIDATES)].sort_values(["score", "error"], kind="stable").index[0]
    )
    selected = ("original", "control", winner)
    lock = OUT / "selection.json"
    choice = {
        "winner": winner,
        "score": int(s.loc[winner, "score"]),
        "criterion": "error + false_safe, then error",
        "compare": list(selected),
    }
    if lock.exists():
        assert json.loads(lock.read_text()) == choice
    else:
        lock.write_text(json.dumps(choice, indent=2))
    print(choice, flush=True)
    reg = []
    for step, row in [(13000, 3), (13000, 7), (16000, 9), (17000, 9)]:
        output = OUT / f"eval_{step}_{row}.csv"
        reg.append(
            pd.read_csv(output)
            if output.exists()
            else evaluate(step, row, modes=MODES, load=load, directory=OUT)
        )
    r = pd.concat(reg, ignore_index=True)
    old = pd.concat(
        [pd.read_csv(p) for p in PRIOR.glob("eval_*.csv") if "test" not in p.name]
    )
    check = r.merge(old, on=["case", "arm", "trial"], validate="1:1")
    assert len(check) == len(r) == 288
    for key in ["mj", "original", "control", "joint"]:
        assert (check[key + "Safe_x"] == check[key + "Safe_y"]).all()
    r = r.query("arm!=2")
    tables(r, "regression", MODES)
    r.groupby(["case", "arm"])[[k + "Safe" for k in ("mj", *MODES)]].sum().to_csv(
        OUT / "cases.csv"
    )
    test = block("holdout", selected)
    tables(test, "holdout", selected)
    print(
        "held-out failures",
        len(test) - test.mjSafe.sum(),
        "terminations",
        test.mjFall.sum(),
        flush=True,
    )


if __name__ == "__main__":
    main()
