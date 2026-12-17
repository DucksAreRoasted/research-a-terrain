"""Score paired rollouts with identical post-landing definitions."""

import numpy as np
import pandas as pd
from m7_events import OUT, continuity, events, projection


def scores(d, expected, f):
    end = np.flatnonzero(d["bad"])
    limit = end[0] + 1 if len(end) else len(d["bad"])
    d = {k: v[:limit] for k, v in d.items()}
    ev = events(d)
    valid = [
        i
        for i, (t, leg, u, strong) in enumerate(ev)
        if leg == f and strong and abs(t - expected) <= 6 and not d["bad"][u]
    ]
    if not valid:
        return [0, 0, 0, 0, np.nan, np.nan, np.nan]
    i = min(valid, key=lambda i: abs(ev[i][0] - expected))
    n, _why = continuity(ev, i, d)
    _, _, u, _ = ev[i]
    x, y = d["foot"][u, f, :2]
    return [
        1,
        int(n >= 1),
        int(n >= 3),
        int(n >= 3 and not len(end)),
        x,
        y,
        u - expected,
    ]


def process(file):
    _, step, row, _part = file.stem.split("_")
    with np.load(file) as z:
        data = dict(z)
    with np.load(OUT / f"{step}_{row}.npz") as z:
        src = {
            k: z[k]
            for k in ("pos", "foot", "sole", "cmd", "load", "raw", "bad", "kinds")
        }
    src["vel"] = np.stack(
        [projection(src["cmd"][:, i], src["raw"][:, i]) for i in range(24)], 1
    )
    records = []
    for b, item in enumerate(data["cases"]):
        lane, at, leg, t, f, u, mode, fail, n = item
        j, at, leg, t, f, u, fail, n = map(int, [lane, at, leg, t, f, u, fail, n])
        cut = max(0, at - 25)
        for k in range(50):
            ix = b * 50 + k
            r = {
                "step": int(step),
                "row": int(row),
                "lane": j,
                "kind": src["kinds"][j % 6],
                "mode": mode,
                "at": at,
                "t": t,
                "u": u,
                "f": f,
                "fail": fail,
                "trial": k // 10,
                "p": k % 10,
                "remaining": n - at,
            }
            for sim in ["mj", "wm"]:

                def get(name, sim=sim, ix=ix):
                    return data[sim + "_" + name][:, ix]

                r[sim + "Scan"] = data[sim + "_scanerr"][ix]
                r[sim + "Act"] = data[sim + "_acterr"][ix]
                bad = get("bad")
                r[sim + "End"] = int(bad.argmax() + 1) if bad.any() else 101
                d = {
                    name: np.concatenate((src[name][cut:at, j], get(name)))
                    for name in ["cmd", "vel", "load", "sole", "foot", "bad"]
                }
                vals = scores(d, t - cut, f)
                for key, val in zip(
                    ["Stable", "C1", "C3", "Safe3", "X", "Y", "lag"], vals
                ):
                    r[sim + key] = val
                r[sim + "Progress"] = (
                    get("pos")[min(99, r[sim + "End"] - 1), 0]
                    - src["pos"][at - 1, j, 0]
                )
            for h in [8, 16, 32, 64, 100]:
                if min(r["mjEnd"], r["wmEnd"]) >= h:
                    r[f"feet{h}"] = np.linalg.norm(
                        data["wm_foot"][h - 1, ix] - data["mj_foot"][h - 1, ix], axis=1
                    ).mean()
                    a = data["wm_load"][h - 1, ix]
                    bload = data["mj_load"][h - 1, ix]
                    r[f"load{h}"] = np.mean((a >= 100) == (bload >= 100))
                    r[f"force{h}"] = abs(a - bload).mean()
            if k == 0:
                m = min(8, n - at)
                r["replay8"] = np.linalg.norm(
                    data["mj_pos"][:m, ix] - src["pos"][at : at + m, j], axis=1
                ).max()
            records.append(r)
    return pd.DataFrame(records)


def main():
    dfs = []
    for file in sorted(OUT.glob("fork_*.npz")):
        target = file.with_suffix(".csv")
        if not target.exists() or file.stat().st_mtime > target.stat().st_mtime:
            process(file).to_csv(target, index=False)
        dfs.append(pd.read_csv(target))
    df = pd.concat(dfs, ignore_index=True)
    df.to_csv(OUT / "paired.csv", index=False)
    z = df.query("trial==0 and p==0")
    print(len(z), z[["mjScan", "mjAct", "wmScan", "wmAct", "replay8"]].max())
    print(
        z.groupby(["fail", "mode"])[
            [
                "mjStable",
                "wmStable",
                "mjC1",
                "wmC1",
                "mjC3",
                "wmC3",
                "mjSafe3",
                "wmSafe3",
            ]
        ]
        .mean()
        .round(3)
        .to_string()
    )
    print(
        z.query('fail==1 and mode=="current"')[
            [
                "step",
                "row",
                "lane",
                "remaining",
                "mjEnd",
                "wmEnd",
                "mjStable",
                "mjC3",
                "wmC3",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
