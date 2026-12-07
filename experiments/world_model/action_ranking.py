"""Paired within-start rankings. Bootstrap whole trajectories, not individual actions."""

import json

import numpy as np
from scipy.stats import rankdata

from experiments.world_model.action_branches import CFG, OUT, SEED, H, K
from scripts.collect_world_model import digest


def rewards(states, initial):
    """World-frame straight walking. Stop on the first failed control boundary."""
    q = states[..., 3:7]
    w, x, y, z = np.moveaxis(q, -1, 0)
    up = 1 - 2 * (x * x + y * y)
    tilt = np.arccos(np.clip(up, -1, 1))
    vx, vy = states[..., 7], states[..., 8]
    # MuJoCo free-joint angular velocity is in body coordinates.
    omega = states[..., 10:13]
    omega_z = (
        2 * (x * z - w * y) * omega[..., 0]
        + 2 * (y * z + w * x) * omega[..., 1]
        + up * omega[..., 2]
    )
    dx = np.diff(
        states[..., 0],
        axis=-1,
        prepend=np.broadcast_to(initial[:, None, None, 0], (*states.shape[:2], 1)),
    )
    track = np.exp(-((vx - 0.55) ** 2 + vy**2) / CFG["velocity_scale"] ** 2)
    yaw = np.exp(-((omega_z / CFG["yaw_scale"]) ** 2))
    balance = np.exp(-((tilt / CFG["tilt_scale"]) ** 2))
    progress = np.clip(dx / (0.55 * CFG["control_dt"]), -1.0, 1.0)
    components = np.stack([track, yaw, balance, progress], axis=-1)
    failed = np.logical_or.accumulate((states[..., 2] < 0.5) | (up < 0.65), axis=-1)
    penalty = np.where(
        failed, CFG["failure_penalty"], components @ np.array(CFG["weights"])
    )
    return penalty.cumsum(2), failed, dx.cumsum(2), components


def metrics(pred, truth):
    """Rows are initial states. Column zero is the unperturbed sequence."""
    rp, rt = [rankdata(a, axis=1) for a in (pred, truth)]
    rp -= rp.mean(1, keepdims=True)
    rt -= rt.mean(1, keepdims=True)
    den = np.linalg.norm(rp, axis=1) * np.linalg.norm(rt, axis=1)
    rho = np.divide((rp * rt).sum(1), den, out=np.zeros(len(pred)), where=den > 0)
    i, j = np.triu_indices(pred.shape[1], 1)
    pair = np.sign(pred[:, i] - pred[:, j]) * np.sign(truth[:, i] - truth[:, j])
    chosen = pred.argmax(1)
    achieved = truth[np.arange(len(pred)), chosen]
    best = truth.max(1)
    span = best - truth.min(1)
    regret = best - achieved
    oracle = best - truth[:, 0]
    gain = achieved - truth[:, 0]
    return {
        "rho": rho,
        "flat": den == 0,
        "concordance": 0.5 + 0.5 * pair.mean(1),
        "top1": regret <= 1e-12,
        "top3": (truth > achieved[:, None]).sum(1) < 3,
        "regret": regret,
        "normalized_regret": np.divide(
            regret, span, out=np.zeros(len(pred)), where=span > 1e-12
        ),
        "nominal_best": oracle <= 1e-12,
        "select_nominal": chosen == 0,
        "oracle_gain": oracle,
        "gain": gain,
        "random_gain": truth.mean(1) - truth[:, 0],
        "better": gain > 1e-12,
        "worse": gain < -1e-12,
        "predicted_gain": pred.max(1) - pred[:, 0],
        "spread": span,
    }


def summarize(values, episode, mask, bootstrap):
    ids, idx, count = np.unique(episode[mask], return_inverse=True, return_counts=True)
    if not len(ids):
        return None
    keys = list(values)
    means = np.stack(
        [np.bincount(idx, weights=values[k][mask]) / count for k in keys], 1
    )
    out = dict(
        starts=int(mask.sum()),
        episodes=len(ids),
        **dict(zip(keys, means.mean(0).tolist())),
    )
    if bootstrap:
        weights = np.random.default_rng(SEED).multinomial(
            len(ids), np.ones(len(ids)) / len(ids), size=2000
        )
        ci = np.percentile((weights @ means) / len(ids), [2.5, 97.5], axis=0)
        out["ci95"] = {
            key: ci[:, keys.index(key)].tolist()
            for key in (
                "rho",
                "concordance",
                "top1",
                "gain",
                "normalized_regret",
                "better",
                "worse",
            )
        }
    return out


def load():
    meta = json.loads((OUT / "config.json").read_text())
    assert meta["config"] == json.loads(json.dumps(CFG))
    rows = []
    for tid in meta["episodes"]:
        path = OUT / "episodes" / f"{tid}.npz"
        with np.load(path) as d, np.load(OUT / "forecasts" / path.name) as f:
            assert (
                str(f["source"]) == digest(path)
                and str(f["checkpoint"]) == meta["checkpoint_sha256"]
            )
            row = {
                k: d[k]
                for k in ("terrain", "kind", "zone", "step", "switch", "replay_error")
            }
            for name, state in (("sim", d["sim"]), ("model", f["pred"])):
                ret, fail, progress, terms = rewards(state, d["initial"])
                row[name] = ret
                row[name + "_fail"] = fail
                row[name + "_progress"] = progress
                row[name + "_terms"] = terms
            rows.append(row)
    return {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}


def main():
    d = load()
    zone = d["zone"]
    episode = d["terrain"]
    report = {
        "starts": len(zone),
        "obstacle": int(zone.sum()),
        "max_replay_error": float(d["replay_error"].max()),
        "checkpoint": digest(OUT / "frozen_h8.pt"),
        "modes": {},
    }
    for mode, cols in (("pulse", np.arange(K)), ("sustained", np.r_[0, K : 2 * K - 1])):
        curve = {}
        sensitivity = {}
        for label, weights in [
            ("tracking", [0.75, 0.05, 0.1, 0.1]),
            ("balance", [0.2, 0.1, 0.6, 0.1]),
            ("progress", [0.25, 0.1, 0.15, 0.5]),
        ]:
            returns = [
                np.where(
                    d[key + "_fail"],
                    CFG["failure_penalty"],
                    d[key + "_terms"] @ np.array(weights),
                ).cumsum(2)
                for key in ("model", "sim")
            ]
            sensitivity[label] = {
                "weights": weights,
                "h4": summarize(
                    metrics(*[a[:, cols, 3] for a in returns]), episode, zone, True
                ),
            }
        report.setdefault("sensitivity", {})[mode] = sensitivity
        for h in range(1, H + 1):
            switch = d["switch"][:, :h].any(1)
            groups = {
                "all": np.ones(len(zone), bool),
                "obstacle": zone,
                "other": ~zone,
                "switch": zone & switch,
                "steady": zone & ~switch,
            }
            groups.update({k: zone & (d["kind"] == k) for k in np.unique(d["kind"])})
            p, t = [d[k][:, cols, h - 1] for k in ("model", "sim")]
            values = metrics(p, t)
            chosen = cols[p.argmax(1)]
            for key in ("fail", "progress"):
                m = d["sim_" + key][:, :, h - 1]
                values["chosen_" + key] = m[np.arange(len(m)), chosen]
                values["nominal_" + key] = m[:, 0]
            values["chosen_vx"] = values["chosen_progress"] / (h * CFG["control_dt"])
            values["nominal_vx"] = values["nominal_progress"] / (h * CFG["control_dt"])
            values["opposite_agreement"] = (
                0.5
                + 0.5
                * np.sign(p[:, 1::2] - p[:, 2::2])
                * np.sign(t[:, 1::2] - t[:, 2::2])
            ).mean(1)
            result = {
                k: summarize(
                    values, episode, s, k in ("all", "obstacle", "switch", "steady")
                )
                for k, s in groups.items()
            }
            for key, sub in (
                ("small", np.arange(9)),
                ("large", np.r_[0, 9:17]),
                ("perturbed_only", np.arange(1, 17)),
            ):
                v = metrics(p[:, sub], t[:, sub])
                if key == "perturbed_only":
                    v = {
                        k: v[k]
                        for k in ("rho", "concordance", "top1", "normalized_regret")
                    }
                result[key] = summarize(v, episode, zone, False)
            curve[h] = result
        report["modes"][mode] = curve
    np.savez_compressed(OUT / "returns.npz", **d)
    (OUT / "report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print(report["starts"], report["obstacle"], report["max_replay_error"])
    for mode, c in report["modes"].items():
        for h, r in c.items():
            print(
                mode,
                h,
                *[
                    round(r["obstacle"][k], 4)
                    for k in (
                        "rho",
                        "concordance",
                        "top1",
                        "gain",
                        "better",
                        "worse",
                        "normalized_regret",
                    )
                ],
            )


if __name__ == "__main__":
    main()
