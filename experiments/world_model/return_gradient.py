"""Frozen model return gradients through predicted states and FK."""

import json

import numpy as np
import torch

from experiments.world_model.action_branches import CFG
from experiments.world_model.action_branches import OUT as RANK
from research_a.models.one_step import DynamicsMLP
from research_a.models.rollout import Geometry, advance, unpack
from research_a.models.world_model import WorldModelIO
from scripts.collect_world_model import digest

OUT = RANK.parent / "gradient_check"
HORIZONS = (1, 2, 4, 8)


def frozen(device):
    path = RANK / "frozen_h8.pt"
    assert (
        digest(path)
        == json.loads((RANK / "config.json").read_text())["checkpoint_sha256"]
    )
    model = DynamicsMLP()
    model.load_state_dict(
        torch.load(path, weights_only=True, map_location="cpu")["state_dict"]
    )
    return model.to(device).eval().requires_grad_(False)


def reward(old, s, failed):
    p, r, _, v, w, _ = s
    up = r[:, 2, 2]
    failed = failed | (p[:, 2] < 0.5) | (up < 0.65)
    # atan2 is well-conditioned even near the upright orientation.
    tilt = torch.atan2(torch.linalg.vector_norm(r[:, 2, :2], dim=1), up)
    track = torch.exp(
        -((v[:, 0] - 0.55) ** 2 + v[:, 1] ** 2) / CFG["velocity_scale"] ** 2
    )
    yaw = torch.exp(-((r[:, 2] * w).sum(1) / CFG["yaw_scale"]).square())
    balance = torch.exp(-(tilt / CFG["tilt_scale"]).square())
    progress = ((p[:, 0] - old[0][:, 0]) / 0.011).clamp(-1, 1)
    a, b, c, d = CFG["weights"]
    return torch.where(
        failed, -1.0, a * track + b * yaw + c * balance + d * progress
    ), failed


def returns(model, geo, ids, s, prev, a, delta):
    failed = torch.zeros(len(a), dtype=torch.bool, device=a.device)
    scores = []
    for j in range(8):
        u = a[:, j] if j else a[:, j] + torch.nn.functional.pad(delta, (0, 17))
        x = geo.features(s, ids, torch.cat([u, prev], 1))
        new = advance(s, model(x)[:, :70])
        r, failed = reward(s, new, failed)
        scores.append(r)
        s, prev = new, u
    return torch.stack(scores, 1).cumsum(1)


def main():
    OUT.mkdir(exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = frozen(device).double()
    names = json.loads((RANK / "config.json").read_text())["episodes"]
    geo = Geometry(WorldModelIO().terrain, names, device, torch.float64)
    rows = []
    for name in names:
        with np.load(RANK / "episodes" / f"{name}.npz") as f:
            rows.append(
                {
                    "initial": f["initial"],
                    "prev": f["prev"],
                    "actions": f["actions"][:, 0],
                    "step": f["step"],
                    "terrain": f["terrain"],
                }
            )
    d = {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}
    tensor = lambda x: torch.as_tensor(x, device=device)
    ids = tensor(np.repeat(np.arange(len(names)), [len(r["step"]) for r in rows]))
    args = (
        model,
        geo,
        ids,
        unpack(tensor(d["initial"])),
        tensor(d["prev"]),
        tensor(d["actions"]),
    )
    delta = torch.zeros(
        (len(ids), 12), device=device, dtype=torch.float64, requires_grad=True
    )
    ret = returns(*args, delta)
    grad = torch.stack(
        [
            torch.autograd.grad(ret[:, h - 1].sum(), delta, retain_graph=True)[0]
            for h in HORIZONS
        ],
        1,
    )
    assert torch.isfinite(grad).all() and (grad.norm(dim=2) > 0).all()
    with torch.no_grad():
        direction = tensor(np.random.default_rng(108).normal(size=delta.shape))
        direction = direction / direction.norm(dim=1, keepdim=True)
        eps = 1e-6
        fd = (returns(*args, eps * direction) - returns(*args, -eps * direction)) / (
            2 * eps
        )
        err = (fd[:, np.array(HORIZONS) - 1] - (grad * direction[:, None]).sum(2)).abs()
        print(
            "fd",
            torch.quantile(
                err,
                torch.tensor([0.5, 0.99, 1.0], dtype=err.dtype, device=device),
                dim=0,
            ),
        )
        np.savez_compressed(
            OUT / "gradient.npz",
            grad=grad.cpu().numpy(),
            fd_error=err.cpu().numpy(),
            nominal=ret.cpu().numpy(),
            step=d["step"],
            terrain=d["terrain"],
            sha=digest(RANK / "frozen_h8.pt"),
        )


if __name__ == "__main__":
    main()
