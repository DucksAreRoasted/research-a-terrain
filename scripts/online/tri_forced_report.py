"""Evaluate paired transition flags and touchdown-aligned slip proxies without rewarding missed landings."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

from scripts.online.tri_phase_report import fit, prepare, select
from scripts.online.tri_phase_transfer import load_forecasts, stratified


def valid_prefix(episode, fallen, push):
    # Never compare with a post-reset state. The current impulse is already in the initial state.
    clean = ~push.copy()
    clean[:, 0] = True
    ok = (episode == episode[:, :1]) & (~fallen) & clean
    return np.logical_and.accumulate(ok, axis=1)


def flags(before, after, missing):
    return (after * (1 - before.astype(np.float32)) * missing > 0.3).any(-1)


def first(mask):
    return np.where(mask.any(1), mask.argmax(1) + 1, -1)


def compare_events(before, real, one, roll, closed, valid):
    # This uses the physical observable suffix for every arm, including the closed-loop branch.
    observed = valid[:, 5:]
    prev = np.concatenate([before[:, :1], roll[:, :-1, :, 0]], axis=1)
    hit = {
        "physical": flags(before, real[..., 0], real[..., 1]),
        "one": flags(before, one[..., 0], one[..., 1]),
        "forced": flags(prev, roll[..., 0], roll[..., 1]),
        "true_before": flags(before, roll[..., 0], roll[..., 1]),
        "true_after": flags(prev, real[..., 0], roll[..., 1]),
        "binary": flags(prev >= 0.5, roll[..., 0] >= 0.5, roll[..., 1]),
        "separate": (((1 - prev) * roll[..., 0] > 0.3) & (roll[..., 1] > 0.3)).any(-1),
        "true_contact": flags(before, real[..., 0], roll[..., 1]),
        "true_map_score": flags(prev, roll[..., 0], real[..., 1]),
        "closed": closed[:, :32],
    }
    return pd.DataFrame({name: first(v[:, :-5] & observed) for name, v in hit.items()})


def landing_rows(d, real, one, roll, t, e, valid):
    lag = t[:, None] + np.arange(32)
    world = e[:, None]
    air = ~d["contact"].astype(bool)
    active = (
        air
        & np.roll(air, 1, axis=0)
        & np.roll(air, 2, axis=0)
        & (d["step"][..., None] >= 3)
    )
    actual = active & d["next_contact"].astype(bool) & (d["load"].mean(2) >= 20)
    landed = actual[lag, world][:, :-5] & valid[:, 5:, None]
    i, j, foot = np.nonzero(landed)
    ev = t[i] + j
    # Integrate five full controls after touchdown, excluding the transition itself.
    window = j[:, None] + np.arange(1, 6)
    sub = d["solver"][t[i, None] + window, e[i, None], :, foot[:, None]]
    loaded = sub[..., 0] >= 20
    slip = np.where(loaded, sub[..., 1], 0).sum((1, 2), dtype=float) * 2
    frame = pd.DataFrame(
        {
            "draw": i,
            "world": e[i],
            "tick": ev,
            "foot": foot,
            "lead": j + 1,
            "loaded_ms": loaded.sum((1, 2)) * 2,
            "slip_mm": slip,
            "risk": real[i, j, foot, 1] > 0.3,
        }
    )
    for name, data in [("real", real), ("one", one), ("forced", roll)]:
        at = data[i, j, foot]
        seq = data[i[:, None], window, foot[:, None]]
        c = seq[..., 0]
        speed = seq[..., 2]
        frame[name + "_contact"] = at[:, 0]
        frame[name + "_missing"] = at[:, 1]
        frame[name + "_pos_mm"] = 1000 * np.linalg.norm(
            at[:, 3:] - real[i, j, foot, 3:], axis=1
        )
        frame[name + "_cost"] = (c * speed**2).sum(1)
        frame[name + "_travel"] = (c * speed).sum(1) * 20
        if name == "forced":
            truth = real[i[:, None], window, foot[:, None]]
            frame["true_contact_cost"] = (truth[..., 0] * speed**2).sum(1)
            frame["true_speed_cost"] = (c * truth[..., 2] ** 2).sum(1)
            frame["speed_mae"] = abs(speed - truth[..., 2]).mean(1)
            frame["contact_mae"] = abs(c - truth[..., 0]).mean(1)
        # Same-foot onset within two ticks, without treating existing stance as a landing.
        after = data[..., 0] >= 0.5
        previous = np.concatenate([d["contact"][t, e][:, None], after[:, :-1]], 1)
        change = after & ~previous
        offset = j[:, None] + np.arange(-2, 3)
        frame[name + "_near"] = (
            (offset >= 0) & change[i[:, None], offset.clip(min=0), foot[:, None]]
        ).any(1)
    return frame


def auc(y, score):
    n = y.sum()
    if n == 0 or n == len(y):
        return np.nan
    return (rankdata(score)[y].sum() - n * (n + 1) / 2) / (n * (len(y) - n))


def metrics(a):
    out = {
        "n": len(a),
        "risk": a.risk.sum(),
        "loaded": a.loaded_ms.mean(),
        "slip_mm": a.slip_mm.mean(),
        "gt10": (a.slip_mm > 10).sum(),
        "speed_mae": a.speed_mae.mean(),
        "contact_mae": a.contact_mae.mean(),
    }
    for name in ["one", "forced"]:
        out[name + "_near"] = a[name + "_near"].mean()
        out[name + "_pos_mm"] = a[name + "_pos_mm"].mean()
        out[name + "_edge_recall"] = (a.loc[a.risk, name + "_missing"] > 0.3).mean()
        out[name + "_edge_fp"] = ((a[name + "_missing"] > 0.3) & ~a.risk).sum()
        out[name + "_edge_auc"] = auc(
            a.risk.to_numpy(), a[name + "_missing"].to_numpy()
        )
    for name in ["real", "one", "forced", "true_contact", "true_speed"]:
        s = a[name + "_cost"].to_numpy()
        out[name + "_rho"] = spearmanr(a.slip_mm, s).statistic
        out[name + "_auc10"] = auc((a.slip_mm > 10).to_numpy(), s)
        out[name + "_auc20"] = auc((a.slip_mm > 20).to_numpy(), s)
    out["cost_rho"] = spearmanr(a.forced_cost, a.real_cost).statistic
    return out


def event_stats(log, ids, name):
    g = log.iloc[ids]
    ref = g.physical > 0
    rows = []
    for arm in [
        "closed",
        "forced",
        "one",
        "true_contact",
        "true_map_score",
        "true_before",
        "true_after",
        "binary",
        "separate",
    ]:
        hit = g[arm] > 0
        both = hit & ref
        near = both & ((g[arm] - g.physical).abs() <= 2)
        event = g.tick + g.physical

        def unique(mask, event=event):
            return len(set(zip(g.world[mask], event[mask], strict=True)))

        rows.append(
            {
                "rule": name,
                "arm": arm,
                "n": len(g),
                "physical": ref.sum(),
                "predicted": hit.sum(),
                "both": both.sum(),
                "near": near.sum(),
                "unique": unique(ref),
                "unique_near": unique(near),
                "fp": (hit & ~ref).sum(),
                "fn": (~hit & ref).sum(),
            }
        )
    return rows


def run(p6, root, out):
    _, train, labels, _ = prepare(p6 / "707.npz")
    meta, x, _, _ = prepare(root / "1010.npz")
    score = fit(train["all"], labels[32].risk_complete.to_numpy(), x["all"], 109)
    closed, stand = load_forecasts(root, meta)
    with np.load(root / "1010.npz") as z:
        d = {
            k: z[k]
            for k in (
                "episode",
                "step",
                "fallen",
                "impulse_velocity",
                "solver",
                "load",
                "contact",
                "next_contact",
                "draws",
            )
        }
    t = meta.tick.to_numpy()
    e = meta.world.to_numpy()
    ticks = t[:, None] + np.arange(32)
    world = e[:, None]
    with np.load(root / "forced.npz") as z:
        np.testing.assert_array_equal(z["draws"], d["draws"].reshape(-1, 3))
        real = z["real"][ticks, world]
        one = z["one"][ticks, world]
        roll = z["recursive"]
    valid = valid_prefix(
        d["episode"][ticks, world],
        d["fallen"][ticks, world],
        d["impulse_velocity"][ticks, world].any(-1),
    )
    log = meta.join(
        compare_events(d["contact"][ticks, world], real, one, roll, closed, valid)
    )
    log["stand"] = stand
    log["clean"] = valid.all(1)
    selections = {
        "all": meta.index.to_numpy(),
        "uniform": select(meta, np.zeros(len(meta)), 512),
        "target": select(meta, score, 512),
        "balanced": stratified(meta, score, 512),
    }
    land = landing_rows(d, real, one, roll, t, e, valid)
    land["family"] = log.family.to_numpy()[land.draw]
    land["center"] = (land.lead - 16).abs()
    land = land.sort_values(["center", "draw"], kind="stable")
    events = []
    summary = []
    for name, ids in selections.items():
        log["pick_" + name] = False
        log.loc[ids, "pick_" + name] = True
        events += event_stats(log, ids, name)
        clean = ids[(~stand[ids]) & valid[ids].all(1)]
        events += event_stats(log, clean, name + "_moving_full")
        subset = land[land.draw.isin(ids)].drop_duplicates(["world", "tick", "foot"])
        for label, frame in [
            ("all", subset),
            ("risk", subset[subset.risk]),
            ("loaded80", subset[subset.loaded_ms >= 80]),
            ("early", subset[subset.lead <= 8]),
            ("late", subset[subset.lead >= 20]),
        ]:
            summary.append({"rule": name, "subset": label, **metrics(frame)})
        if name == "all":
            for label, frame in subset.groupby("family"):
                summary.append({"rule": name, "subset": label, **metrics(frame)})
    # Match the exact same physical footfall observed from two different start times.
    keys = ["world", "tick", "foot"]
    early = land[land.lead <= 8].drop_duplicates(keys).set_index(keys)
    late = land[land.lead >= 20].drop_duplicates(keys).set_index(keys)
    common = early.index.intersection(late.index)
    np.testing.assert_allclose(
        early.loc[common, "slip_mm"], late.loc[common, "slip_mm"]
    )
    for name, group in [("paired_early", early), ("paired_late", late)]:
        frame = group.loc[common]
        for label, batch in [("all", frame), ("risk", frame[frame.risk])]:
            summary.append({"rule": name, "subset": label, **metrics(batch)})
    out.mkdir(parents=True, exist_ok=True)
    log.to_csv(
        out / "windows.csv.gz", index=False, compression={"method": "gzip", "mtime": 0}
    )
    land.to_csv(
        out / "landings.csv.gz",
        index=False,
        float_format="%.7f",
        compression={"method": "gzip", "mtime": 0},
    )
    pd.DataFrame(events).to_csv(out / "events.csv", index=False)
    pd.DataFrame(summary).to_csv(out / "metrics.csv", index=False, float_format="%.8f")
    print(pd.DataFrame(events).head(10).to_string(index=False))
    print(pd.DataFrame(summary).iloc[:5].T.round(4))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("p6", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    run(args.p6, args.root, args.out)
