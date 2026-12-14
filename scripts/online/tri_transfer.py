"""Apply frozen full-course calibration to the earlier edited single obstacles."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from research_a.online.dynamics import new_model
from research_a.online.terrain_course import CourseGeometry, TerrainG1
from scripts.online.tri_analyze import returns
from scripts.online.tri_bias import replay
from scripts.online.tri_calibrate import evaluate, summary
from scripts.online.tri_candidates import predicted_features
from scripts.online.tri_factor import SHA, load
from scripts.online.tri_probe import PULSES, scene


@torch.no_grad()
def extract(folder, cp, wm):
    meta = json.loads((folder / "protocol.json").read_text())
    assert meta["sha256"] == SHA and tuple(meta["modes"][:6]) == PULSES
    cfg = cp["config"]
    n = meta["n"]
    m = n * len(PULSES)
    parts = []
    for name, params in meta["cases"].items():
        if name == "base":
            continue
        t = meta.get("forks", {}).get(name, meta["start"])
        atlas = scene(*params)
        e = TerrainG1(m, cfg, atlas, max_steps=308, seed=meta["seed"])
        geo = CourseGeometry(e.model, e.device, e.surface)
        geo.configure_world(cfg, atlas)
        with np.load(folder / f"{name}.npz") as z:
            start = torch.as_tensor(z["state"][t], device=e.device).repeat(
                len(PULSES), 1
            )
            prev = torch.as_tensor(z["target"][t - 1, :m], device=e.device)
            targets = z["wm_target"]
            contact = z["wm_contact"]
            w = replay(
                e,
                geo,
                wm,
                start,
                prev,
                torch.as_tensor(targets, device=e.device),
                torch.zeros(contact.shape, device=e.device),
            )
            np.testing.assert_allclose(w["reward"], z["wm_reward"], atol=2e-5)
            feats = predicted_features(w, targets, contact)
            sl = np.s_[t : t + 32, :m]
            actual = returns(z["reward"][sl], z["failed"][sl]).reshape(-1, n).T
            d = pd.DataFrame({k: v.ravel() for k, v in feats.items()})
            parts.append(
                d.assign(
                    real=(actual[:, 1:5] - actual[:, :1]).ravel(),
                    trial=np.repeat(np.arange(n), 4),
                    row=meta["seed"],
                    kind=name,
                    tick=t,
                    pulse=np.tile(np.arange(1, 5), n),
                )
            )
    return pd.concat(parts, ignore_index=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    cp, _ = load(args.checkpoint)
    wm = new_model("cuda", cp["config"]).eval()
    wm.load_state_dict(cp["model"])
    model = json.loads((args.out / "model.json").read_text())
    for batch in ["guided", "event"]:
        data = extract(args.root / batch, cp, wm)
        result = evaluate(model, data)
        raw = result[(result.rule == "raw") & (result.coverage == "natural")]
        ref = pd.read_csv(args.root / batch / "decisions.csv")
        d = raw.merge(
            ref, left_on=["kind", "trial"], right_on=["case", "trial"], validate="1:1"
        )
        assert len(d) == len(raw)
        np.testing.assert_allclose(d.actual, d.real_gain, atol=1e-6)
        summary(result).to_csv(
            args.out / f"{batch}.csv", index=False, float_format="%.9f"
        )
