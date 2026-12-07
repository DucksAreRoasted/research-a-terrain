"""Apply frozen dynamics to exactly the same starting states and targets as MuJoCo."""

import json

import numpy as np
import torch

from experiments.world_model.action_branches import OUT, H, K
from experiments.world_model.rollout_frozen import forecast
from research_a.models.one_step import DynamicsMLP
from research_a.models.world_model import WorldModelIO
from scripts.collect_world_model import ROOT, digest


@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    meta = json.loads((OUT / "config.json").read_text())
    path = OUT / "frozen_h8.pt"
    assert digest(path) == meta["checkpoint_sha256"]
    ckpt = torch.load(path, weights_only=True, map_location="cpu")
    assert ckpt["horizon"] == 8
    model = DynamicsMLP().eval().requires_grad_(False)
    model.load_state_dict(ckpt["state_dict"])
    io = WorldModelIO()
    (OUT / "forecasts").mkdir(exist_ok=True)
    for tid in meta["episodes"]:
        source = OUT / "episodes" / f"{tid}.npz"
        with np.load(source) as f:
            a = f["actions"]
            n, b = a.shape[:2]
            assert b == 2 * K - 1
            state = np.repeat(f["initial"], b, axis=0)
            prev = np.repeat(f["prev"], b, axis=0)
            step = np.repeat(f["step"], b)
        rollout = []
        for j in range(H):
            action = a[:, :, j].reshape(-1, 29)
            state, _, _ = forecast(model, io, state, tid, action, prev, step + j > 0)
            rollout.append(
                np.column_stack([state[:, :7], state[:, 36:42]]).reshape(n, b, 13)
            )
            prev = action
        pred = np.stack(rollout, axis=2)
        assert np.isfinite(pred).all()
        np.testing.assert_allclose(pred[:, 1:K, 0], pred[:, K:, 0], rtol=0, atol=1e-6)
        np.savez_compressed(
            OUT / "forecasts" / source.name,
            pred=pred,
            source=digest(source),
            checkpoint=digest(path),
        )
        print(tid, n, flush=True)
    assert digest(path) == digest(ROOT / "multistep/h8.pt") == meta["checkpoint_sha256"]
    for key, value in model.state_dict().items():
        torch.testing.assert_close(value, ckpt["state_dict"][key], atol=0, rtol=0)


if __name__ == "__main__":
    main()
