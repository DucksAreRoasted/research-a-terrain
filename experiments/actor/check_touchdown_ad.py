"""Double precision independent directional derivative check on common FPM events."""

import json

import numpy as np
import torch

from experiments.actor import task_reward as task
from experiments.actor.touchdown_gradient import predict
from experiments.actor.touchdown_probe import OUT, H, episodes
from experiments.world_model.return_gradient import frozen
from research_a.models.rollout import Geometry
from research_a.models.world_model import WorldModelIO


def main():
    torch.set_num_threads(3)
    device = "cpu"
    rows = json.loads((OUT / "selection.json").read_text())["events"]
    rng = np.random.default_rng(303)
    rows = [rows[i] for i in rng.choice(len(rows), 64, replace=False)]
    ep = {e.terrain_id: e for e in episodes()}
    names = sorted({r["tid"] for r in rows})
    io = WorldModelIO()
    geo = Geometry(io.terrain, names, device, torch.float64)
    model = frozen(device).double()
    ids = torch.tensor([names.index(r["tid"]) for r in rows])
    ticks = np.array([r["tick"] for r in rows])
    k = torch.tensor([r["side"] for r in rows])
    xy = torch.tensor([r["xy"] for r in rows], dtype=torch.float64)
    frac = torch.tensor(((ticks - 1) % 10 + 1) / 10)
    results = {}
    for h in H:
        pairs = list(zip([ep[r["tid"]] for r in rows], (ticks + 9) // 10 - h))
        state = torch.tensor(np.stack([e.state[t] for e, t in pairs])).double()
        prev = torch.tensor(np.stack([e.action[t - 1] for e, t in pairs])).double()
        seq = torch.tensor(np.stack([e.action[t : t + h] for e, t in pairs])).double()
        field = dict(xy=xy, data=task.make_fields(geo, state, ids, k, xy)[1:].double())
        v = torch.tensor(rng.standard_normal((len(rows), h, 12)))

        def run(z):
            u = seq + torch.nn.functional.pad(z * v, (0, 17))
            return predict(model, geo, ids, state, prev, u, k, frac, field)[0]

        z = torch.zeros((len(rows), 1, 1), requires_grad=True, dtype=torch.float64)
        ad = torch.autograd.grad(run(z).sum(), z)[0].flatten()
        with torch.no_grad():
            eps = 1e-7
            fd = (run(eps) - run(-eps)) / (2 * eps)
        results[h] = dict(
            n=len(rows),
            nonzero=int((ad.abs() > 1e-6).sum()),
            max_error=float((fd - ad).abs().max()),
        )
        print(h, results[h], flush=True)
        torch.testing.assert_close(ad, fd, atol=1e-5, rtol=1e-5)
    (OUT / "finite_difference.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
