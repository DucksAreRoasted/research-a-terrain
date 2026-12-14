"""Replay logged TRI branches. No candidate may be reselected after seeing physics."""

import argparse
import hashlib
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import torch

from research_a.models.rollout import unpack
from research_a.online.dynamics import dynamics_step, new_model
from research_a.online.terrain_course import CourseGeometry, TerrainG1
from scripts.online.tri_analyze import returns, save
from scripts.online.tri_probe import PULSES, scene


def replay(e, geo, wm, start, prev, targets, labels):
    st = unpack(start)
    rows = []
    for target, label in zip(targets, labels, strict=True):
        cmd = geo.command(st)
        st, pred, force = dynamics_step(wm, geo, st, target, prev, with_force=True)
        prob = pred[:, 70:72].sigmoid()
        terms = {}
        score = e.feedback_reward.score
        reward, _ = score(st, cmd, prob, target, prev, force, terms=terms)
        corrected, _ = score(st, cmd, label.float(), target, prev, force)
        rows.append(
            dict(
                reward=reward,
                corrected=corrected,
                failed=e.feedback_reward.termination(st, soft=False),
                feet=geo.feet(st)[0],
                **terms,
            )
        )
        prev = target
    return {k: torch.stack([r[k] for r in rows]).cpu().numpy() for k in rows[0]}


def measure(folder, meta, case, z, cfg, wm):
    n = meta["n"]
    m = len(PULSES) * n
    t = meta.get("forks", {}).get(case, meta["start"])
    sl = np.s_[t : t + 32, :m]
    atlas = scene(*meta["cases"][case])
    e = TerrainG1(m, cfg, atlas, max_steps=308, seed=meta["seed"])
    geo = CourseGeometry(e.model, e.device, e.surface)
    geo.configure_world(cfg, atlas)

    def run(targets):
        return replay(
            e,
            geo,
            wm,
            torch.as_tensor(z["state"][t], device=e.device).repeat(len(PULSES), 1),
            torch.as_tensor(z["target"][t - 1, :m], device=e.device),
            torch.as_tensor(targets, device=e.device),
            torch.as_tensor(z["contact"][sl], device=e.device),
        )

    closed = run(z["wm_target"])
    np.testing.assert_allclose(closed["reward"], z["wm_reward"], atol=2e-5)
    np.testing.assert_allclose(closed["feet"], z["wm_feet"], atol=2e-5)
    np.testing.assert_array_equal(closed["failed"], z["wm_failed"])
    forced = run(z["target"][sl])
    out = compare(z, closed, forced, n, t)
    out["first"] = z["first"][:n] // 10 - t
    return [
        dict(batch=folder.name, case=case, trial=i, **{k: v[i] for k, v in out.items()})
        for i in range(n)
    ]


def compare(z, closed, forced, n, t=0, groups=None):
    """Score a fixed winner and reranking controls on paired 32-step traces."""
    m = len(PULSES) * n
    sl = np.s_[t : t + 32, :m]
    real = z["reward"][sl]
    done = z["failed"][sl]
    assert not z["failed"][:t, :m].any()

    def total(r, d, h=32):
        return returns(r[:h], d[:h]).reshape(-1, n)

    W = total(closed["reward"], closed["failed"])
    R = total(real, done)
    ix = np.arange(n)
    win = W[:-1].argmax(0)
    col = win * n + ix

    def pick(a):
        return a[win, ix] - a[0]

    # Random reassignment of chosen actions within a layout, in expectation.
    err = W - R
    if groups is None:
        groups = np.zeros(n, dtype=int)
    matched = np.empty(n)
    for group in np.unique(groups):
        keep = groups == group
        matched[keep] = (err[:, keep] - err[0, keep]).mean(1)[win[keep]]
    out = {
        "choice": win,
        "model": pick(W),
        "physics": pick(R),
        "bias": pick(err),
        "matched": matched,
        "fixed": (err[1:5] - err[0]).mean(0),
        "base_error": err[0],
        "winner_error": err[win, ix],
        "oracle": R[:-1].max(0) - R[0],
        "sham": R[-1] - R[0],
        "ends": (
            done[:, col]
            | done[:, :n]
            | closed["failed"][:, col]
            | closed["failed"][:, :n]
        )
        .any(0)
        .astype(int),
    }
    # Nested search budgets. Average every subset so leg preference is balanced.
    for k in range(1, 5):
        winners = np.stack(
            [
                np.array([0, *subset])[W[[0, *subset]].argmax(0)]
                for subset in combinations(range(1, 5), k)
            ]
        )
        for name, values in (("pred", W), ("real", R)):
            out[f"search_{name}{k}"] = values[winners, ix].mean(0) - values[0]
    # Change the selector only, always evaluate the original 32-step objective.
    for key in (
        "hiking_edge",
        "support",
        "slip",
        "action_change",
        "posture_and_other_motion",
    ):
        term = total(closed[key], closed["failed"])
        alt = (W - term)[:-1].argmax(0)
        out["omit_" + key] = R[alt, ix] - R[0]
    for h in (1, 4, 8, 12, 16, 24, 32):
        scores = [
            pick(total(a[key], a["failed"], h))
            for a, key in (
                (closed, "reward"),
                (forced, "reward"),
                (forced, "corrected"),
            )
        ]
        best_short = total(closed["reward"], closed["failed"], h)[:-1].argmax(0)
        out[f"short{h}"] = R[best_short, ix] - R[0]
        w, f, c = scores
        r = pick(total(real, done, h))
        out.update(
            {
                f"{key}{h}": val
                for key, val in {
                    "w": w,
                    "r": r,
                    "policy": w - f,
                    "contact": f - c,
                    "rest": c - r,
                    "rad": np.sqrt(
                        np.mean(
                            (z["wm_target"][h - 1, col] - z["target"][t + h - 1, col])
                            ** 2,
                            axis=-1,
                        )
                    ),
                    "mm": np.linalg.norm(
                        closed["feet"][h - 1, col] - z["feet"][t + h - 1, col], axis=-1
                    ).mean(1)
                    * 1000,
                    "forced_mm": np.linalg.norm(
                        forced["feet"][h - 1, col] - z["feet"][t + h - 1, col], axis=-1
                    ).mean(1)
                    * 1000,
                }.items()
            }
        )
    parts = [k[5:] for k in z if k.startswith("real_")]
    if parts:
        np.testing.assert_allclose(sum(z["real_" + k] for k in parts), real, atol=2e-6)
        for key in parts:
            a = pick(total(closed[key], closed["failed"]))
            b = pick(total(forced[key], forced["failed"]))
            c = pick(total(z["real_" + key], done))
            out["wm_" + key] = a
            out["forced_" + key] = b
            out["sim_" + key] = c
        np.testing.assert_allclose(
            sum(out["wm_" + k] - out["sim_" + k] for k in parts), out["bias"], atol=2e-6
        )
    return out


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("folders", nargs="+", type=Path)
    args = p.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    cp = torch.load(args.checkpoint, map_location="cpu", weights_only=True, mmap=True)
    with args.checkpoint.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    cfg = cp["config"]
    wm = new_model("cuda", cfg).eval()
    wm.load_state_dict(cp["model"])
    for folder in args.folders:
        meta = json.loads((folder / "protocol.json").read_text())
        if (
            digest != meta["sha256"]
            or tuple(meta["modes"][:6]) != PULSES
            or meta["horizon"] != 32
        ):
            raise ValueError("Mismatch between checkpoint or protocol and traces")
        rows = []
        for case in meta["cases"]:
            with np.load(folder / f"{case}.npz") as f:
                z = {
                    k: f[k]
                    for k in f
                    if k
                    in (
                        "target",
                        "state",
                        "contact",
                        "reward",
                        "failed",
                        "feet",
                        "first",
                    )
                    or k.startswith(("wm_", "real_"))
                }
            rows.extend(measure(folder, meta, case, z, cfg, wm))
            print(
                folder,
                case,
                np.mean([x["bias"] for x in rows[-meta["n"] :]]),
                flush=True,
            )
        save(folder / "bias.csv", rows)


if __name__ == "__main__":
    main()
