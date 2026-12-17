"""Separate established support from the ability to transfer load, 50 Hz."""

import csv
from pathlib import Path

import numpy as np

OUT = Path("results/btp/m7_0")


def events(d):
    # A new swing must unload the foot before registering a new stance.
    out = []
    for f in range(2):
        load = d["load"][:, f]
        air = (
            np.flatnonzero(
                np.convolve((load < 10).astype(int), np.ones(3), "valid") == 3
            )
            + 2
        )
        last = -1
        for t in np.flatnonzero((load >= 35) & (np.r_[0, load[:-1]] < 35)):
            if not (np.any((air > last) & (air < t))):
                continue
            last = t
            stop = min(len(load), t + 11)
            gaps = air[(air > t) & (air < stop)]
            if len(gaps):
                stop = gaps[0] - 2
            foot = d["foot"][:, f, :2]
            for width in [5, 3]:
                ok = False
                for u in range(t, stop - width + 1):
                    w = slice(u, u + width)
                    if load[w].min() < 100:
                        continue
                    if width == 5 and (
                        d["sole"][w, f].min() < 0.8
                        or np.linalg.norm(foot[w] - foot[u], axis=1).max() > 0.025
                    ):
                        continue
                    out.append((int(t), f, int(u + width - 1), width == 5))
                    ok = True
                    break
                if ok:
                    break
    return sorted(out)


def projection(cmd, raw):
    w, x, y, z = raw[:, 3:7].T
    angle = np.arctan2(2 * (x * y + w * z), 1 - 2 * (y * y + z * z))
    c, s = np.cos(angle), np.sin(angle)
    vx, vy = raw[:, 36:38].T
    return np.stack((vx * c + vy * s, -vx * s + vy * c, raw[:, 41]), 1)


def continuity(ev, i, d, horizon=5, strict=False, tracking=0.2):
    # Matching the command integrates linear and turning progress. Angular rates use 0.4 m lever.
    _, foot, start, _ = ev[i]
    seen = 0
    for t, f, end, strong in ev[i + 1 :]:
        if t <= start:
            continue
        if end - start > 40 or f == foot or (strict and not strong):
            return seen, "break"
        if d["bad"][end]:
            return seen, "terminal"
        seg = slice(start + 1, end + 1)
        cmd = d["cmd"][seg] * [1, 1, 0.4]
        vel = d["vel"][seg] * [1, 1, 0.4]
        if tracking is not None and (vel * cmd).sum() < tracking * (cmd * cmd).sum():
            return seen, "stall"
        seen += 1
        if seen == horizon:
            return seen, "ok"
        start = end
        foot = f
    if len(d["bad"]) - 1 - start > 40:
        return seen, "break"
    if d["bad"][-1]:
        return seen, "terminal"
    return seen, "censored"


def lanes(z):
    for j, n in enumerate(z["active"].sum(0)):
        d = {
            k: z[k][:n, j]
            for k in (
                "pos",
                "foot",
                "sole",
                "load",
                "bad",
                "passed",
                "exit",
                "reason",
                "raw",
                "cmd",
            )
        }
        d["vel"] = projection(d["cmd"], d["raw"])
        yield j, d


def save(name, records):
    if records:
        with open(OUT / (name + ".csv"), "w") as h:
            w = csv.DictWriter(h, fieldnames=list(records[0]))
            w.writeheader()
            w.writerows(records)


def summarize():
    episodes = []
    anchors = []
    for path in sorted(OUT.glob("1????_?.npz")):
        step, row = map(int, path.stem.split("_"))
        with np.load(path) as a:
            z = {k: a[k] for k in a.files if k not in ("warm", "prev", "act", "scan")}
        for j, d in lanes(z):
            n = len(d["bad"])
            ep = {
                "step": step,
                "row": row,
                "lane": j,
                "kind": z["kinds"][j % 6],
                "task": ["curve", "reverse", "strafe", "pivot"][j // 6],
            }
            ev = events(d)
            selected = []
            for i, (t, f, u, strong) in enumerate(ev):
                if not strong or not 1.6 <= d["foot"][u, f, 0] < 6.4 or d["bad"][u]:
                    continue
                selected.append((t, f, u))
                count, stop = continuity(ev, i, d)
                rec = dict(
                    **ep,
                    t=t,
                    f=f,
                    u=u,
                    left_ticks=n - 1 - u,
                    x=d["pos"][u, 0],
                    count=count,
                    stop=stop,
                )
                for k in (1, 2, 3, 5):
                    rec["C" + str(k)] = (
                        int(count >= k) if count >= k or stop != "censored" else ""
                    )
                for field, threshold in [("load_only", None), ("track40", 0.4)]:
                    value, reason = continuity(ev, i, d, horizon=3, tracking=threshold)
                    rec[field] = int(value >= 3) if reason != "censored" else ""
                anchors.append(rec)
            verdict = (
                "exit"
                if d["exit"][-1]
                else "fall"
                if d["bad"][-1]
                else "pass"
                if d["passed"][-1]
                else "timeout"
            )
            t, f, u = selected[-1] if selected else (-1, -1, -1)
            episodes.append(
                dict(
                    **ep,
                    n=n,
                    result=verdict,
                    reason="+".join(
                        np.array(["tilt", "low", "near_high", "pit"])[d["reason"][-1]]
                    ),
                    x=d["pos"][-1, 0],
                    anchors=len(selected),
                    t=t,
                    f=f,
                    u=u,
                    delay=n - 1 - u if selected else -1,
                )
            )
    save("episodes", episodes)
    save("anchors", anchors)
    if not anchors:
        return
    import pandas as pd

    a = pd.read_csv(OUT / "anchors.csv")
    b = pd.read_csv(OUT / "episodes.csv")
    print(a.groupby(["step", "kind"])[["C1", "C2", "C3", "C5"]].mean().round(3))
    print(
        b[b.result != "pass"][
            ["step", "row", "lane", "kind", "result", "n", "x", "t", "delay"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    summarize()
