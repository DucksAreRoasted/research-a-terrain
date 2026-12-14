"""P35 terminal-value pilot. Train on other layouts and a different reset seed."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.online.tri_analyze import returns
from scripts.online.tri_stone_horizon import compare, menu


def centered(x):
    # Only the five selectable actions define the group mean.
    return x - x[:, :5].mean(1, keepdims=True)


def read(src, seed, tick):
    with np.load(src / str(seed) / f"fork{tick}.npz") as f:
        z = dict(f)
    idx = menu(z)
    assert int(z["seed"]) == seed and len(idx) == 64
    assert len(z["valid"]) >= 32
    cutoff = 360 - tick
    t4 = z["reach"][:, :, 3]
    assert not ((t4 >= 0) & (t4 < 10 * cutoff)).any()
    actual = np.column_stack(
        (z["terminal_state"][:, :3] - z["origin"], z["terminal_action"])
    )
    wm = np.column_stack((z["wm_pos"][-1] - z["origin"], z["wm_target"][-1]))
    # Mask terminal observations if a trajectory has already failed.
    af = z["failed"][:32].any(0)
    wf = z["wm_failed"].any(0)
    for a, dead in [(actual, af), (wm, wf)]:
        a[dead] = 0.0
    tile = np.arange(len(idx)) % len(z["top"])
    short = returns(z["wm_reward"], z["wm_failed"])
    future = (z["loaded"][32:cutoff] * z["valid"][32:cutoff]).sum(0) * 0.002
    # Count only support events first confirmed after the 32nd tick.
    end = z["steady"][:, :, :3] + 20
    events = ((end > 320) & (end <= cutoff * 10)).sum((1, 2))
    return {
        "events": events[idx],
        "tile": tile,
        "short": short[idx],
        "future": future[idx],
        "wm_end": np.column_stack([wm, wf])[idx],
        "actual_end": np.column_stack([actual, af])[idx],
        "action": np.eye(6)[z["order"]][idx],
        "reach4": (t4 >= 0).any(1)[idx],
        "both3": (z["steady"][:, :, 2] >= 0).all(1)[idx],
    }


def fit(x, y, test):
    a = centered(x.astype(float))[:, :5].reshape(-1, x.shape[2])
    b = centered(y.astype(float))[:, :5].ravel()
    scale = np.maximum(a.std(0), 1e-6)
    a = a / scale
    coef = np.linalg.solve(a.T @ a + len(a) * np.eye(a.shape[1]), a.T @ b)
    pred = centered(test.astype(float)) / scale @ coef
    # Training-only RMS for the equal-scale combination with WM returns.
    return pred, np.sqrt(np.mean((a @ coef) ** 2))


def predict(train, test, target="future"):
    result = {"short": test["short"], "future": test[target]}
    for name in ("action", "wm_end", "actual_end"):
        value = np.empty_like(test["short"])
        blend = np.empty_like(value)
        for tile in np.unique(test["tile"]):
            keep = train["tile"] != tile
            evaluate = test["tile"] == tile
            assert keep.sum() == 56 and evaluate.sum() == 8
            pred, scale = fit(
                train[name][keep], train[target][keep], test[name][evaluate]
            )
            value[evaluate] = pred
            norm = np.sqrt(np.mean(centered(train["short"][keep])[:, :5] ** 2))
            blend[evaluate] = centered(test["short"][evaluate]) + pred * norm / max(
                scale, 1e-9
            )
        result[name] = value
        result["blend_" + name] = blend
    return result


def run(src, out):
    records = []
    rows = []
    for tick in (200, 265):
        train = read(src, 3411, tick)
        test = read(src, 3511, tick)
        for target in ("future", "events"):
            predictions = predict(train, test, target)
            for name, score in predictions.items():
                for label in ("reach4", "both3", target):
                    records.append(
                        {
                            "fork": tick,
                            "target": target,
                            "score": name,
                            "label": label,
                            **compare(score, test[label]),
                        }
                    )
            d = pd.DataFrame({k: v.ravel() for k, v in predictions.items()})
            d["reach4"] = test["reach4"].ravel()
            d["both3"] = test["both3"].ravel()
            d["start"] = d.index // 6
            d["action_id"] = d.index % 6
            d["tile"] = test["tile"][d["start"]]
            rows.append(d.assign(fork=tick, target=target))
    out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(records)
    df.to_csv(out / "terminal.csv", index=False)
    pd.concat(rows).to_csv(out / "predictions.csv", index=False)
    print(df.query("label=='reach4'").round(3).to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("src", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    run(args.src, args.out)
