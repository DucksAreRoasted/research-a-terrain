"""Summarize frozen rollout endpoints and first contact-event timing."""

import json

import numpy as np

from experiments.world_model.rollout_frozen import DEST, MAX_H, OUT
from experiments.world_model.validate_one_step import binary
from experiments.world_model.verify_world_model import stats
from scripts.collect_world_model import digest

LIMITS = {
    "position_p95_m": 0.02,
    "rotation_p95_deg": 3.0,
    "sole_p95_m": 0.03,
    "contact_f1_min": 0.90,
}


def distribution(x):
    if not x.size:
        return None
    return {
        "n": x.size,
        "mean": float(x.mean()),
        "median": float(np.median(x)),
        "p95": float(np.percentile(x, 95)),
        "max": float(x.max()),
    }


def summarize(a, idx):
    e = a["error"][idx]
    actual = a["actual"][idx]
    previous = a["prev_actual"][idx]
    pred = a["prob"][idx] >= 0.5
    prev_pred = a["prev_pred"][idx]
    feet = np.linalg.norm(a["foot_delta"][idx], axis=-1)
    true_touch = ~previous & actual
    true_lift = previous & ~actual
    score = stats(e)
    contact = binary(actual, pred)
    p95 = score["p95"]
    gates = {
        "position": p95["position_m"] <= LIMITS["position_p95_m"],
        "rotation": bool(np.rad2deg(p95["rotation_rad"]) <= LIMITS["rotation_p95_deg"]),
        "sole": bool(np.percentile(feet, 95) <= LIMITS["sole_p95_m"]),
        "contact": (contact["f1"] or 0) >= LIMITS["contact_f1_min"],
    }
    return {
        "steps": len(e),
        "state": score,
        "sole_m": distribution(feet),
        "support_m": distribution(feet[previous & actual]),
        "touchdown_m": distribution(feet[true_touch]),
        "contact": contact,
        "left": binary(actual[:, 0], pred[:, 0]),
        "right": binary(actual[:, 1], pred[:, 1]),
        "touchdown": binary(true_touch, ~prev_pred & pred),
        "liftoff": binary(true_lift, prev_pred & ~pred),
        "switches": binary(previous != actual, prev_pred != pred),
        "mask_disagreement": float(a["mask_changes"][idx].mean() / 68),
        "checks": gates,
        "passed": all(gates.values()),
    }


def event_timing(actual, pred):
    exists = actual.any(0)
    found = pred.any(0)
    paired = exists & found
    dt = (pred.argmax(0) - actual.argmax(0))[paired] * 20
    return {
        "event_in_window": binary(exists, found),
        "absolute_ms": distribution(abs(dt)),
        "signed_mean_ms": float(dt.mean()) if dt.size else None,
        "within_one_step": int((abs(dt) <= 20).sum()),
    }


def main():
    report_checkpoint(OUT, OUT / "epoch43.pt", 43, baseline=True)


def report_checkpoint(destination, checkpoint, epoch, baseline=False):
    a = dict(np.load(destination / "endpoints.npz"))
    if digest(checkpoint) != str(a["sha256"]) or digest(DEST / "validation.npz") != str(
        a["validation_sha256"]
    ):
        raise ValueError("Mismatched run")
    ref = json.loads((DEST / "validation.json").read_text())["model"]["unshared"]
    report = {
        "epoch": epoch,
        "sha256": str(a["sha256"]),
        "thresholds": LIMITS,
        "rows": len(a["h"]),
        "groups": {},
    }
    common = a["limit"] == MAX_H
    groups = {
        "all": a["limit"] > 0,
        "common": common,
        "obstacle": a["zone"],
        "common_obstacle": common & a["zone"],
    }
    for k in np.unique(a["kind"]):
        groups[k] = a["kind"] == k
        groups[k + "_obstacle"] = groups[k] & a["zone"]
    for name, mask in groups.items():
        curve = {}
        for h in range(1, MAX_H + 1):
            idx = np.flatnonzero((a["h"] == h) & mask[a["start"]])
            if not len(idx):
                break
            curve[h] = summarize(a, idx)
        prefix = next((h - 1 for h, r in curve.items() if not r["passed"]), len(curve))
        report["groups"][name] = {"prefix": prefix, "curve": curve}
        print(name, prefix, flush=True)
    if baseline:
        first = report["groups"]["all"]["curve"][1]
        for field in ("mean", "p95"):
            for key, v in ref["state"][field].items():
                np.testing.assert_allclose(
                    first["state"][field][key], v, rtol=1e-4, atol=1e-7
                )
        assert first["contact"] == ref["contact"]
    c = common[a["start"]]
    np.testing.assert_array_equal(
        a["start"][c].reshape(MAX_H, -1), np.tile(np.flatnonzero(common), (MAX_H, 1))
    )
    prev = a["prev_actual"][c].reshape(MAX_H, -1, 2)
    actual = a["actual"][c].reshape(MAX_H, -1, 2)
    old = a["prev_pred"][c].reshape(MAX_H, -1, 2)
    pred = a["prob"][c].reshape(MAX_H, -1, 2) >= 0.5
    np.testing.assert_array_equal(old[1:], pred[:-1])
    np.testing.assert_array_equal(prev[1:], actual[:-1])
    report["first_touchdown"] = event_timing(~prev & actual, ~old & pred)
    report["first_liftoff"] = event_timing(prev & ~actual, old & ~pred)
    (destination / "report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
