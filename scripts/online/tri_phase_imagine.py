"""One frozen, training-style 64-tick forecast per draw. Reuse its prefix for paired 32-tick comparisons."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn

from research_a.models.rollout import unpack
from research_a.online.course_reward import touchdown_event
from research_a.online.dynamics import new_model
from research_a.online.normalization import RunningNorm
from research_a.online.start_sampling import assign_imagination_command
from scripts.online.train_terrain_wm import imagined_step
from scripts.online.tri_phase_collect import collect


class Probe:
    def __init__(self, out):
        self.out = out

    def setup(self, cp, actor, geo, e, atlas, seed):
        self.actor = actor
        actor.sensor_noise = True
        self.geo = geo
        self.joints = e.joints
        geo.configure_world(cp["config"], atlas)
        geo.reward = e.feedback_reward
        geo.reward.margin_weight = cp["config"]["margin_weight"]
        geo.reward.touchdown_delay = 5
        self.wm = new_model(e.device, cp["config"]).eval()
        self.wm.load_state_dict(cp["model"])
        self.critic = (
            nn.Sequential(
                RunningNorm(189),
                nn.Linear(189, 512),
                nn.ELU(),
                nn.Linear(512, 256),
                nn.ELU(),
                nn.Linear(256, 1),
            )
            .to(e.device)
            .eval()
        )
        self.critic.load_state_dict(cp["critic"])
        self.rng = torch.Generator(device=e.device).manual_seed(seed + 373)

    def __call__(self, c, t, env, stop):
        b = c.replay.read(t, env, starts_only=True)
        assign_imagination_command(b, self.rng)
        depth = c.depth.branch(c.replay, b)
        state = unpack(b["state"][:, 0])
        history, mask, previous = b["history"], b["history_mask"], b["previous"][:, 0]
        before = b["contact"][:, 0]
        age = before.int() * 8
        cmd = b["imagination_command"]
        logs = []
        for i in range(64):
            terrain = depth(state, cmd)
            noise = torch.randn((len(t), 29), device=t.device)
            (
                state,
                previous,
                history,
                mask,
                value,
                _,
                reward,
                alive,
                _,
                after,
                missing,
                *_,
            ) = imagined_step(
                self.actor,
                self.critic,
                self.wm,
                self.geo,
                self.joints,
                state,
                history,
                mask,
                previous,
                terrain,
                noise,
                before,
                cmd,
                age,
            )
            event = touchdown_event(before, after, missing)
            logs.append(torch.stack([event.float(), reward, alive, value], 1))
            before = after
            age = torch.where(before >= 0.5, age + 1, 0)
        data = torch.stack(logs, 1)
        if not torch.isfinite(data).all():
            raise ValueError("Nonfinite imagination")
        np.savez_compressed(
            self.out / f"forecast_{stop}.npz",
            data=data.cpu().numpy(),
            tick=t.cpu().numpy(),
            world=env.cpu().numpy(),
            stand=(cmd == 0).all(1).cpu().numpy(),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    torch.manual_seed(909)
    args.out.mkdir(exist_ok=True, parents=True)
    collect(args.checkpoint, args.out, 909, 192, Probe(args.out))
