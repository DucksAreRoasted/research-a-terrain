"""Frozen differentiable v2 event objective, independent of dense tracking reward."""

import json

import numpy as np
import torch

from experiments.actor import task_reward as task
from experiments.actor.touchdown_probe import OUT, H, episodes
from experiments.world_model.return_gradient import RANK, frozen
from research_a.models.rollout import Geometry, advance, unpack
from research_a.models.world_model import WorldModelIO
from scripts.collect_world_model import digest


def predict(model, geo, ids, state, prev, seq, k, frac, field):
    s = unpack(state)
    ix = torch.arange(len(k), device=k.device)
    for u in seq.unbind(1):
        old = s
        s = advance(s, model(geo.features(s, ids, torch.cat([u, prev], 1)))[:, :70])
        prev = u
    a, b = [task.centers(geo, x)[ix, k] for x in (old, s)]
    xy = torch.lerp(a, b, frac[:, None])
    grid = (xy - field["xy"]) / task.RADIUS
    safe = torch.nn.functional.grid_sample(
        field["data"], grid[:, None, None], align_corners=True
    )[:, :, 0, 0]
    return safe @ safe.new_tensor([1.5, 0.75]), xy


def main():
    torch.set_num_threads(4)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    def tensor(x):
        return torch.as_tensor(np.array(x), device=device)

    rows = json.loads((OUT / "selection.json").read_text())["events"]
    ep = episodes()
    names = [e.terrain_id for e in ep]
    geo = Geometry(WorldModelIO().terrain, names, device)
    model = frozen(device)
    ids = [names.index(r["tid"]) for r in rows]
    ticks = np.array([r["tick"] for r in rows])
    k = tensor([r["side"] for r in rows])
    xy = tensor([r["xy"] for r in rows]).float()
    frac = tensor(((ticks - 1) % 10 + 1) / 10).float()
    rng = np.random.default_rng(108)
    signs = rng.choice([-1.0, 1.0], size=(len(rows), 8, 12))
    out = {}
    for h in H:
        pairs = list(zip(ids, (ticks + 9) // 10 - h))
        state = tensor([ep[i].state[t] for i, t in pairs]).float()
        prev = tensor([ep[i].action[t - 1] for i, t in pairs]).float()
        seq = tensor([ep[i].action[t : t + h] for i, t in pairs]).float()
        field = dict(xy=xy, data=task.make_fields(geo, state, tensor(ids), k, xy)[1:])

        def run(delta):
            return predict(
                model,
                geo,
                tensor(ids),
                state,
                prev,
                seq + torch.nn.functional.pad(delta, (0, 17)),
                k,
                frac,
                field,
            )

        zero = torch.zeros_like(seq[:, :, :12], requires_grad=True)
        score, pos = run(zero)
        grad = torch.autograd.grad(score.sum(), zero)[0]
        assert torch.isfinite(grad).all()
        direction = grad.sign()
        random = tensor(signs[:, -h:]).float()
        # Identical control bounds and saturation handling in simulator and model.
        lo, hi = tensor(WorldModelIO().terrain.model.actuator_ctrlrange[:12]).float().T
        nominal = seq[:, :, :12]
        delta = (
            torch.stack(
                [torch.zeros_like(grad), direction, -direction, random, -random], 1
            )
            * 0.02
        )
        a = nominal[:, None]
        delta = torch.where((a >= lo) & (a <= hi), (a + delta).clamp(lo, hi) - a, 0.0)
        with torch.no_grad():
            p = list(zip(*(run(v) for v in delta.unbind(1))))
        for key, v in dict(
            delta=delta, grad=grad, pred=torch.stack(p[0], 1), pos=torch.stack(p[1], 1)
        ).items():
            out[f"{key}{h}"] = v.cpu().numpy()
        print(
            h,
            len(rows),
            float((grad.abs().sum((1, 2)) > 0).float().mean()),
            float((p[0][1] - p[0][2]).mean()),
            flush=True,
        )
    np.savez_compressed(
        OUT / "predictions.npz",
        sha=digest(RANK / "frozen_h8.pt"),
        selection=digest(OUT / "selection.json"),
        **out,
    )


if __name__ == "__main__":
    main()
