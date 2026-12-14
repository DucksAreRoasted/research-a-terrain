"""Compare physical values and matched policy gradients with terminal V on/off."""

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from research_a.online.actions import JointTargets
from research_a.online.collector import ColdActor
from research_a.online.dynamics import FlatGeometry, new_model
from research_a.online.env import flat_model
from research_a.online.policy import (
    Mirror,
    Policy,
    check_value,
    guarded_backward,
    imagine,
)
from research_a.online.replay import OnlineReplay
from research_a.online.tgi_flat import FlatReward


def diagnose(path):
    s = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    r = OnlineReplay(s["config"]["envs"], "cpu", s["config"]["capacity"])
    r.count = s["count"]
    r.generation = s["generation"]
    r.data = s["replay"]
    m = flat_model()
    config = s["config"]
    actor = ColdActor(config=config)
    actor.load_state_dict(s["actor"])
    p = Policy(actor, JointTargets(m, "cpu", tgi_pose=config.get("tgi_pose", False)))
    p.load_state_dict(s["policy"])
    row = check_value(p.critic, r, 1621)
    row["monitor"] = check_value(p.critic, r, 1621, monitor=True)
    geo = FlatGeometry(m, "cuda")
    joints = JointTargets(m, "cuda", tgi_pose=config.get("tgi_pose", False))
    joints.linear_actions = actor.linear_actions
    net = new_model("cuda", config)
    reward = (
        FlatReward(geo, joints, impact=config.get("impact", False))
        if config.get("reward")
        else None
    )
    net.load_state_dict(s["model"])
    actor.cuda()
    p.critic.cuda()
    mirror = Mirror(joints)
    results = []
    rng = torch.Generator().manual_seed(279)
    for i in range(8):
        starts = r.sample(512, starts_only=True, generator=rng)
        cmd = r.data["command"][starts["start"] % r.capacity, starts["env"]].cuda()
        b = {k: v.cuda() for k, v in starts.items()}
        gradients = []
        for scale in (0.0, 1.0):
            torch.manual_seed(1041 + i)
            loss, _, _, _, _, tail = imagine(
                actor,
                p.critic,
                net,
                geo,
                joints,
                mirror,
                b,
                cmd,
                scale,
                horizon=p.horizon,
                flat_reward=reward,
                balance_weight=p.balance_weight,
                paired_weight=p.paired_weight,
                absolute_pair=p.absolute_pair,
            )
            grad = torch.autograd.grad(
                loss, tuple(actor.parameters()), retain_graph=bool(scale)
            )
            gradients.append(torch.cat([g.flatten() for g in grad]))
        # Stress the cap even if the value check would switch the path off.
        actor.zero_grad(set_to_none=True)
        applied = guarded_backward(loss, tail, actor.parameters(), 1.0)
        guarded = torch.cat([p.grad.flatten() for p in actor.parameters()])
        base, full = gradients
        terminal = full - base
        results.append(
            torch.stack(
                (
                    base.norm(),
                    terminal.norm(),
                    F.cosine_similarity(base, full, dim=0),
                    F.cosine_similarity(base, terminal, dim=0),
                    F.cosine_similarity(base, guarded, dim=0),
                    base.new_tensor(applied),
                )
            )
        )
    result = torch.stack(results)
    row.update(
        iteration=s["iteration"],
        policy_horizon=p.horizon,
        batches=len(results),
        batch=512,
        guarded_opposite_batches=(result[:, 4] < 0).sum().item(),
        opposite_batches=(result[:, 2] < 0).sum().item(),
    )
    row.update(
        zip(
            (
                "detached_norm",
                "terminal_norm",
                "cosine_full_detached",
                "cosine_terminal_detached",
                "cosine_guarded_detached",
                "guarded_scale",
            ),
            result.mean(0).tolist(),
            strict=True,
        )
    )
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", type=Path, nargs="+")
    for path in parser.parse_args().checkpoints:
        print(json.dumps(diagnose(path), allow_nan=False), flush=True)
