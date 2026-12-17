"""Compare selected actions against two controls, ending 90 ticks after reference touchdown."""

import mujoco as mj
import numpy as np
import pandas as pd
from m7_events import OUT, projection
from m7_score import scores

from research_a.online.env import flat_model


def main():
    m = flat_model()
    md = mj.MjData(m)
    data = []
    for file in sorted(OUT.glob("check_*.npz")):
        _, step, row = file.stem.split("_")
        z = dict(np.load(file))
        with np.load(OUT / f"{step}_{row}.npz") as a:
            src = {
                k: a[k]
                for k in (
                    "bad",
                    "sole",
                    "load",
                    "cmd",
                    "foot",
                    "raw",
                    "kinds",
                    "origins",
                )
            }
        src["vel"] = np.stack(
            [projection(src["cmd"][:, i], src["raw"][:, i]) for i in range(24)], 1
        )
        for b, item in enumerate(z["cases"]):
            j, at, _leg, t, f, u = map(int, item[:6])
            mode = item[6]
            cut = max(0, at - 25)
            limit = t + 90 - at
            for i in range(48):
                ix = b * 48 + i
                r = {
                    "step": step,
                    "row": row,
                    "lane": j,
                    "kind": src["kinds"][j % 6],
                    "mode": mode,
                    "p": int(z["action_id"][ix]),
                    "trial": i // 3,
                    "arm": i % 3,
                    "t": t,
                    "f": f,
                }
                for sim in ["wm", "mj"]:
                    d = {
                        k: np.concatenate(
                            (src[k][cut:at, j], z[sim + "_" + k][:limit, ix])
                        )
                        for k in ["cmd", "vel", "load", "sole", "foot", "bad"]
                    }
                    vals = scores(d, t - cut, f)
                    for key, val in zip(
                        ["Stable", "C1", "C3", "Safe3", "X", "Y", "lag"], vals
                    ):
                        r[sim + key] = val
                    r[sim + "Survive"] = int(not d["bad"].any())
                if r["mjStable"]:
                    dt = int(t + r["mjlag"] - at)
                    raw = z["mj_raw"][dt, ix] if dt >= 0 else src["raw"][u + 1, j]
                    md.qpos[:] = raw[:36]
                    md.qvel[:] = raw[36:]
                    mj.mj_kinematics(m, md)
                    mj.mj_comPos(m, md)
                    mj.mj_comVel(m, md)
                    mj.mj_subtreeVel(m, md)
                    r["vx"], r["vy"], r["vz"] = md.subtree_linvel[1]
                    r["comx"], r["comy"] = (
                        md.subtree_com[1, :2]
                        - src["origins"][j, :2]
                        - [r["mjX"], r["mjY"]]
                    )
                data.append(r)
    d = pd.DataFrame(data)
    d.to_csv(OUT / "confirm.csv", index=False)
    group = ["step", "row", "lane", "kind", "mode"]
    a = d.groupby(group + ["arm"]).sum(numeric_only=True)
    table = a[["mjSafe3", "wmSafe3", "mjStable", "mjSurvive"]].unstack()
    print(table.to_string())
    table.to_csv(OUT / "confirm_counts.csv")


if __name__ == "__main__":
    main()
