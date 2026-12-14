"""P8: evaluate two bootstrap rules on one unmodified D8500 training graph."""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch.utils.checkpoint import checkpoint

from research_a.online.policy import Mirror, flat_returns
from research_a.online.start_sampling import assign_imagination_command
from scripts.online import train_terrain_wm as train
from scripts.online.tri_phase_collect import collect
from scripts.online.tri_phase_imagine import Probe


def gates(before, after, missing):
    old = (1 - before.float()) * after * missing > 0.3
    new = (before < 0.5) & (after >= 0.5) & (missing > 0.3)
    return old, new


def cutoff(flags, delay):
    # Number of rewards kept. An event that bootstraps at the horizon has no effect.
    n = flags.shape[0]
    indices = torch.arange(n, device=flags.device)[:, None]
    return torch.where(flags, indices + delay + 1, n).amin(0).clamp_max(n)


class Shadow(Probe):
    horizon = 32

    def setup(self, cp, actor, geo, e, atlas, seed):
        super().setup(cp, actor, geo, e, atlas, seed)
        self.critic.requires_grad_(False)
        self.wm.requires_grad_(False)
        self.mirror = Mirror(self.joints)
        assert cp["run"]["scan_grad"] == "none" and actor.lr_coef and actor.recipe

    def __call__(self, c, t, env, stop):
        b = c.replay.read(t, env, starts_only=True)
        assign_imagination_command(b, self.rng)
        depth = c.depth.branch(c.replay, b)
        trace = []
        data = {}

        def step(*args):
            out = checkpoint(train.imagined_step, *args, use_reentrant=False)
            trace.append((out[9].detach(), out[10].detach()))
            return out

        def returns(r, s, v, events, *, event_delay):
            assert event_delay == 5 and len(r) == 32
            after, missing = (torch.stack(x) for x in zip(*trace, strict=True))
            prev = torch.cat([b["contact"][:, 0].float()[None], after[:-1]])
            old, new = gates(prev, after, missing)
            assert torch.equal(old.any(-1), torch.stack(events))
            baseline, labels = flat_returns(r, s, v, events, event_delay=event_delay)
            shadow, targets = flat_returns(
                r, s, v, new.any(-1), event_delay=event_delay
            )
            assert torch.equal(labels, targets)
            a, bcut = (cutoff(x.any(-1), event_delay) for x in (old, new))
            assert torch.equal(baseline[a == bcut], shadow[a == bcut])
            data.update(
                old=old.transpose(0, 1),
                new=new.transpose(0, 1),
                old_stop=a,
                new_stop=bcut,
                old_return=baseline,
                new_return=shadow,
                alive=torch.stack(s, 1),
                reward=torch.stack(r, 1),
                values=torch.stack(v, 1),
            )
            return baseline, labels

        with torch.enable_grad(), patch.object(train, "flat_returns", returns):
            loss, *_ = train.imagined_loss(
                self.actor,
                self.critic,
                self.wm,
                self.geo,
                self.joints,
                self.mirror,
                b,
                32,
                depth=depth,
                step=step,
            )
            params = [p for p in self.actor.parameters() if p.requires_grad]

            def grad(f, retain):
                return torch.cat(
                    [
                        x.flatten()
                        for x in torch.autograd.grad(f, params, retain_graph=retain)
                    ]
                )

            base = grad(loss, True)
            delta = grad((data["old_return"] - data["new_return"]).mean(), False)
        data.update(
            tick=t,
            world=env,
            stand=(b["imagination_command"] == 0).all(1),
            grad=base,
            delta=delta,
        )
        result = {k: x.detach().cpu().numpy() for k, x in data.items()}
        if not all(np.isfinite(x).all() for x in result.values()):
            raise ValueError("Nonfinite trace or gradient")
        np.savez_compressed(self.out / f"shadow_{stop}.npz", **result)
        print(
            "shadow",
            stop,
            len(base),
            base.norm().item(),
            delta.norm().item(),
            torch.cuda.max_memory_allocated() / 1e9,
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("--seeds", type=int, nargs="+", default=[1212, 1313])
    args = p.parse_args()
    for seed in args.seeds:
        torch.manual_seed(seed)
        out = args.root / str(seed)
        out.mkdir(exist_ok=False, parents=True)
        collect(args.checkpoint, out, seed, 192, Shadow(out))
