"""Bootstrap joint state innovations by both feet's predicted support regimes."""

import gc

import numpy as np
import torch
from m711_bank import ROOT as BANK
from m711_bank import SOURCES, env, unpack

from research_a.models.rollout import advance
from research_a.online.dynamics import deltas, dynamics_step, new_model

OUT = BANK.parent / "m715"


def regime(force):
    z = force[..., 2]
    foot = (z > 40).long() + (z > 180).long() + (z > 400).long()
    return foot[:, 0] * 4 + foot[:, 1]


@torch.no_grad()
def errors(source):
    assert source[0] == "train"
    cp, _, e, geo, _ = env(source)
    wm = new_model(e.device, cp["config"]).eval()
    wm.load_state_dict(cp["model"])
    with np.load(BANK / f"{source[2]}.npz") as z:
        valid = z["active"] & ~z["bad"]
        frames = [
            torch.tensor(z[k][valid], device=e.device)
            for k in ["raw", "nxt", "target", "prev"]
        ]
    ids, innov = [], []
    for raw, nxt, target, prev in zip(*(v.split(2048) for v in frames), strict=True):
        _, out, f = dynamics_step(wm, geo, unpack(raw), target, prev, with_force=True)
        ids.append(regime(f))
        innov.append(deltas(torch.stack([raw, nxt], 1))[:, 0] - out[:, :70])
    return torch.cat(ids).cpu(), torch.cat(innov).cpu()


def build():
    OUT.mkdir(exist_ok=True)
    parts = []
    for source in SOURCES[:2]:
        parts.append(errors(source))
        gc.collect()
        torch.cuda.empty_cache()
    ids, res = [torch.cat(v) for v in zip(*parts, strict=True)]
    assert torch.isfinite(res).all()
    order = ids.argsort(stable=True)
    counts = ids.bincount(minlength=16)
    print(len(res), counts, flush=True)
    torch.save((counts, res[order]), OUT / "errors.pt")


class Bootstrap:
    def __init__(self, seed, device):
        self.counts, self.errors = torch.load(
            OUT / "errors.pt", weights_only=True, map_location=device
        )
        self.start = self.counts.cumsum(0) - self.counts
        self.gen = torch.Generator(device=device).manual_seed(seed)

    def __call__(self, state, out, force):
        group = regime(force)
        # Coupled draws across both policy prefixes and every suffix intervention.
        u = (
            torch.rand((len(out) // 20, 1), device=out.device, generator=self.gen)
            .expand(-1, 20)
            .flatten()
        )
        n = self.counts[group]
        i = self.start[group] + (u * n).long()
        i = torch.where(n > 0, i, (u * len(self.errors)).long())
        return advance(state, out[:, :70] + self.errors[i])


if __name__ == "__main__":
    build()
