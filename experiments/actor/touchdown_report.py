"""Paired effects on all eligible events, resampling complete training tiles."""

import json

import numpy as np

from experiments.actor.touchdown_probe import OUT, H
from scripts.collect_world_model import digest


def bootstrap(values, groups):
    unique, ix = np.unique(groups, return_inverse=True)
    totals = np.zeros((len(unique), values.shape[1]))
    np.add.at(totals, ix, values)
    count = np.bincount(ix)
    sample = np.random.default_rng(108).integers(len(unique), size=(5000, len(unique)))
    boot = totals[sample].sum(1) / count[sample].sum(1)[:, None]
    return np.column_stack([values.mean(0), np.percentile(boot, [2.5, 97.5], axis=0).T])


def stats(sim, pred, position, grad, groups):
    groups = np.asarray(groups)
    ok = sim[:, :, 1].astype(bool)
    q = sim[:, :, 5:] @ np.array([1.5, 0.75])
    delta = q[:, 1] - q[:, 2]
    distance = np.linalg.norm(sim[:, :, 3:5] - sim[:, :1, 3:5], axis=2) * 1000

    def shift(sl):
        v = distance[:, sl][ok[:, sl]]
        return dict(
            n=len(v),
            median_mm=float(np.median(v)),
            p90_mm=float(np.percentile(v, 90)),
            over5mm=float((v > 5).mean()),
        )

    effect = np.stack(
        [
            q[:, 1] - q[:, 0],
            delta,
            q[:, 1] - q[:, 3:].mean(1),
            sim[:, 1, 5] - sim[:, 0, 5],
            sim[:, 1, 6] - sim[:, 0, 6],
        ],
        1,
    )
    ci = bootstrap(effect, groups)
    matched = ok.all(1)
    tiles = np.unique(groups)
    equal = np.stack([effect[groups == tile, :3].mean(0) for tile in tiles])
    robustness = dict(
        matched_n=int(matched.sum()),
        matched=bootstrap(effect[matched, :3], groups[matched]).tolist()
        if matched.any()
        else None,
        equal_tile=bootstrap(equal, tiles).tolist(),
    )
    random_ad = (grad * (pred["delta"][:, 3] - pred["delta"][:, 4])).sum((1, 2))
    random_truth = q[:, 3] - q[:, 4]
    decisive = (abs(random_ad) > 1e-6) & (abs(random_truth) > 1e-8)
    both = ok[:, 1] & ok[:, 2]
    dx = sim[both, 1, 3:5] - sim[both, 2, 3:5]
    dp = position[both, 1] - position[both, 2]
    valid = (np.linalg.norm(dx, axis=1) > 1e-6) & (np.linalg.norm(dp, axis=1) > 1e-6)
    return dict(
        events=len(sim),
        sensitivity=robustness,
        tiles=len(set(groups)),
        nonzero=int((abs(grad).sum((1, 2)) > 0).sum()),
        miss=(~ok).sum(0).tolist(),
        lost=sim[:, :, 2].sum(0).astype(int).tolist(),
        positive_shift=shift(1),
        random_shift=shift(slice(3, 5)),
        direction_agree=float(((dx[valid] * dp[valid]).sum(1) > 0).mean())
        if valid.any()
        else None,
        matched_moving=int(valid.sum()),
        random_decisive=int(decisive.sum()),
        random_sign=float((random_ad[decisive] * random_truth[decisive] > 0).mean())
        if decisive.any()
        else None,
        predicted_plus_minus=float((pred["score"][:, 1] - pred["score"][:, 2]).mean()),
        win_tie_loss=[
            int((delta > 1e-8).sum()),
            int((abs(delta) <= 1e-8).sum()),
            int((delta < -1e-8).sum()),
        ],
        mean_ci95=dict(
            zip(
                [
                    "vs_nominal",
                    "vs_negative",
                    "vs_random",
                    "support_vs_nominal",
                    "margin_vs_nominal",
                ],
                ci.tolist(),
            )
        ),
        passed=bool((ci[:3, 1] > 0).all()),
    )


def main():
    selection = json.loads((OUT / "selection.json").read_text())
    rows = selection["events"]
    groups = np.array([r["tid"] for r in rows])
    kinds = np.array([r["kind"] for r in rows])
    result = dict(
        eligible=selection["eligible"],
        selected=len(rows),
        world=digest(OUT.parent / "action_ranking/frozen_h8.pt"),
        horizons={},
    )
    with np.load(OUT / "sim.npz") as sim, np.load(OUT / "predictions.npz") as pred:
        assert (
            str(sim["predictions"]) == digest(OUT / "predictions.npz")
            and str(pred["sha"]) == result["world"]
            and str(pred["selection"]) == digest(OUT / "selection.json")
        )
        for h in H:

            def one(mask):
                return stats(
                    sim[str(h)][mask],
                    dict(delta=pred[f"delta{h}"][mask], score=pred[f"pred{h}"][mask]),
                    pred[f"pos{h}"][mask],
                    pred[f"grad{h}"][mask],
                    groups[mask],
                )

            r = one(kinds != "")
            print(h, r, flush=True)
            r["kinds"] = {str(name): one(kinds == name) for name in np.unique(kinds)}
            result["horizons"][str(h)] = r
    (OUT / "report.json").write_text(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
