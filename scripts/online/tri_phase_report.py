"""Score replay starts by future physical events. Selection only sees pre-action features."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from research_a.online.course_reward import touchdown_event
from scripts.online.tri_factor import SHA


def events(d):
    before = d["contact"].astype(bool)
    after = d["next_contact"].astype(bool)
    trigger = touchdown_event(
        torch.tensor(before), torch.tensor(after).float(), torch.tensor(d["missing"])
    ).numpy()
    # Three previous unloaded control frames, followed by a loaded landing.
    # Step >= 3 prevents treating a reset foot as already in flight.
    air = ~before
    for lag in (1, 2):
        air = air & ~np.roll(before, lag, axis=0)
    valid = (d["step"] >= 3)[..., None]
    valid[:2] = False
    landed = valid & air & after & (d["load"].mean(axis=2) >= 20)
    risky = landed & (d["missing"] > 0.3)
    return {"trigger": trigger, "landing": landed.any(-1), "risk": risky.any(-1)}


def outcomes(d, t, e, h, ev):
    # Same episode for all counted steps, including five steps after touchdown.
    ticks = t[:, None] + np.arange(h)
    same = d["episode"][ticks, e[:, None]] == d["episode"][t, e][:, None]
    alive = same & ~d["fallen"][ticks, e[:, None]]
    result = {
        "full": alive[:, -1],
        "push": (np.any(d["impulse_velocity"][ticks, e[:, None]] != 0, axis=-1) & same)[
            :, 1:
        ].any(1),
    }
    for key, mask in ev.items():
        hit = mask[ticks, e[:, None]] & same
        complete = hit[:, :-5] & alive[:, 5:]
        result[key] = hit.any(1)
        result[key + "_complete"] = complete.any(1)
        result[key + "_count"] = complete.sum(1)
        result[key + "_first"] = np.where(complete.any(1), complete.argmax(1) + 1, -1)
    return pd.DataFrame(result)


def features(contact, step, scan, t, e):
    # Oldest visible history cannot precede reset or the replay prefix.
    lag = np.arange(5)[None, :]
    seen = step[t, e][:, None] >= lag
    hist = contact[t[:, None] - lag, e[:, None]].astype(float)
    gait = np.concatenate([(hist * seen[..., None]).reshape(len(t), -1), seen], 1)
    patch = scan[t, e].reshape(-1, 2, 51)
    fpm = patch[:, :, :2].reshape(len(t), 4)
    z = patch[:, :, 2:]
    valid = z != 2
    terrain = np.concatenate([np.where(valid, z, 0), valid], -1).reshape(len(t), -1)
    return {
        "phase": gait,
        "phase_fpm": np.hstack([gait, fpm]),
        "map": terrain,
        "phase_map": np.hstack([gait, terrain]),
        "all": np.hstack([gait, fpm, terrain]),
    }


def prepare(path):
    with np.load(path) as f:
        d = dict(f)
    if str(d["sha"]) != SHA:
        raise ValueError("Wrong D8500")
    stop, t, e = d["draws"].reshape(-1, 3).T
    step = d["step"][t, e]
    assert np.all((t - np.minimum(step, 4) >= stop - 200) & (t < stop))
    meta = pd.DataFrame(
        {
            "stop": stop,
            "tick": t,
            "world": e,
            "family": d["families"][d["tile"][t, e]],
            "episode": d["episode"][t, e],
            "age": step,
        }
    )
    ev = events(d)
    states = features(d["contact"], d["step"], d["terrain_observation"], t, e)
    labels = {h: outcomes(d, t, e, h, ev) for h in (32, 64)}
    return meta, states, labels, ev


def fit(x, y, test, seed):
    torch.manual_seed(seed)
    center = x.mean(axis=0)
    scale = x.std(axis=0).clip(min=0.01)

    def tensor(a):
        return torch.tensor(((a - center) / scale).clip(-6, 6), dtype=torch.float32)

    xx = tensor(x)
    yy = torch.tensor(y, dtype=torch.float32)
    model = nn.Sequential(nn.Linear(x.shape[1], 32), nn.SiLU(), nn.Linear(32, 1))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    loss = nn.BCEWithLogitsLoss()
    for _ in range(12):
        for idx in torch.randperm(len(xx)).split(512):
            optimizer.zero_grad()
            loss(model(xx[idx]).flatten(), yy[idx]).backward()
            optimizer.step()
    with torch.no_grad():
        return model(tensor(test)).flatten().sigmoid().numpy()


def select(meta, scores, size, spread=False):
    rows = []
    for _, g in meta.groupby("stop"):
        ids = g.index.to_numpy()
        ranked = ids[np.argsort(-scores[ids], kind="stable")]
        if spread:
            # Keep at most one start per world per 20-tick time bin first.
            a = meta.loc[ranked, ["world", "tick"]].copy()
            a["tick"] //= 20
            dup = a.duplicated().to_numpy()
            ranked = np.r_[ranked[~dup], ranked[dup]]
        rows.append(ranked[:size])
    return np.concatenate(rows)


def count_unique(meta, indices, h, ev):
    rows = meta.iloc[indices]
    t = rows.tick.to_numpy()
    e = rows.world.to_numpy()
    ticks = t[:, None] + np.arange(h - 5)
    ok = (
        ev["risk"][ticks, e[:, None]]
        & ev["observable"][ticks, e[:, None]]
        & (ev["episode"][ticks, e[:, None]] == rows.episode.to_numpy()[:, None])
    )
    return len(np.unique((ticks * ev["risk"].shape[1] + e[:, None])[ok]))


def report(root, out):
    out.mkdir(exist_ok=True, parents=True)
    sets = []
    for seed in [707, 808]:
        path = root / f"{seed}.npz"
        meta, x, y, ev = prepare(path)
        with np.load(path) as f:
            ep = f["episode"]
            ev["episode"] = ep
            ev["observable"] = (ep == np.roll(ep, -5, axis=0)) & ~np.roll(
                f["fallen"], -5, axis=0
            )
        sets.append((meta, x, y, ev))
        for h, table in y.items():
            frame = pd.concat([meta, table], axis=1)
            cols = [
                "full",
                "push",
                "landing",
                "landing_complete",
                "trigger",
                "trigger_complete",
                "risk",
                "risk_complete",
            ]
            a = frame.groupby("family")[cols].sum()
            a["n"] = frame.groupby("family").size()
            a.loc["total"] = a.sum()
            a.to_csv(out / f"coverage_{seed}_{h}.csv")
            print(seed, h, a.loc["total"].to_dict(), flush=True)
    _, train, target, _ = sets[0]
    meta, test, labels, ev = sets[1]
    scores = {"uniform": np.zeros(len(meta))}
    for name in train:
        scores[name] = fit(
            train[name], target[32].risk_complete.to_numpy(), test[name], 109
        )
    scores["all_spread"] = scores["all"]
    scores["uniform64"] = scores["uniform"]
    scores["all64"] = fit(
        train["all"], target[64].risk_complete.to_numpy(), test["all"], 109
    )
    stats = []
    log = meta.copy()
    for h, table in labels.items():
        log = log.join(table.add_suffix(str(h)))
    for rule, s in scores.items():
        h = 64 if rule.endswith("64") else 32
        ids = select(meta, s, 16384 // h, rule == "all_spread")
        picked = labels[h].iloc[ids]
        log[rule] = False
        log.loc[ids, rule] = True
        row = {
            "rule": rule,
            "h": h,
            "n": len(ids),
            "steps": h * len(ids),
            "distinct": len(meta.iloc[ids].drop_duplicates(["tick", "world"])),
            "hit": picked.risk_complete.sum(),
            "trigger": picked.trigger_complete.sum(),
            "landed": picked.landing_complete.sum(),
            "events": picked.risk_count.sum(),
            "unique": count_unique(meta, ids, h, ev),
            "age": meta.iloc[ids].age.mean(),
        }
        stats.append(row)
    frame = pd.DataFrame(stats)
    frame.to_csv(out / "budget.csv", index=False, float_format="%.5f")
    log.to_csv(
        out / "draws.csv.gz", index=False, compression={"method": "gzip", "mtime": 0}
    )
    print(frame.to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    report(args.root, args.out)
