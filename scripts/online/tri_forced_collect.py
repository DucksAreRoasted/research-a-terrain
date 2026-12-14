"""P7 matched physical targets, solver contact observations and stochastic closed-loop forecasts."""

import argparse
from pathlib import Path

import torch

from research_a.online.foot_loads import FootLoads
from scripts.online.tri_phase_collect import collect
from scripts.online.tri_phase_imagine import Probe


class Recorder:
    def attach(self, e, geo, cp, atlas):
        self.loads = FootLoads(e)
        self.history = []
        e.contact_observer = self

    def __call__(self, k):
        self.loads(k)
        if k == 9:
            self.history.append(
                torch.stack([self.loads.output[..., :3].sum(-1), self.loads.slip], -1)
            )

    def read(self, replay, slots):
        if len(self.history) != len(slots):
            raise ValueError("Incomplete substeps")
        saved = torch.stack(self.history)
        self.history.clear()
        if not torch.isfinite(saved).all():
            raise ValueError("Nonfinite contact")
        return {
            "solver": saved,
            **{
                k: replay.data[k][slots]
                for k in ("state", "next_state", "target", "previous", "foot_force")
            },
        }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--validation", action="store_true")
    args = p.parse_args()
    args.out.mkdir(exist_ok=False, parents=True)
    seed = 1111 if args.validation else 1010
    torch.manual_seed(seed)
    collect(
        args.checkpoint,
        args.out,
        seed,
        192,
        None if args.validation else Probe(args.out),
        observer=Recorder(),
    )
