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
from research_a.online.policy import Mirror, Policy, check_value, imagine
from research_a.online.replay import OnlineReplay


def diagnose(path):
    s = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    r = OnlineReplay(s["config"]["envs"], "cpu", s["config"]["capacity"])
    r.count = s["count"]
    r.generation = s["generation"]
    r.data = s["replay"]
    m = flat_model()
    actor = ColdActor()
    actor.load_state_dict(s["actor"])
    p = Policy(actor, JointTargets(m, "cpu"))
    p.load_state_dict(s["policy"])
    row = check_value(p.critic, r, 1621)
    geo = FlatGeometry(m, "cuda")
    joints = JointTargets(m, "cuda")
    net = new_model("cuda")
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
            loss = imagine(actor, p.critic, net, geo, joints, mirror, b, cmd, scale)[0]
            grad = torch.autograd.grad(loss, tuple(actor.parameters()))
            gradients.append(torch.cat([g.flatten() for g in grad]))
        base, full = gradients
        terminal = full - base
        results.append(
            torch.stack(
                (
                    base.norm(),
                    terminal.norm(),
                    F.cosine_similarity(base, full, dim=0),
                    F.cosine_similarity(base, terminal, dim=0),
                )
            )
        )
    result = torch.stack(results)
    row.update(
        iteration=s["iteration"],
        batches=len(results),
        batch=512,
        opposite_batches=(result[:, 2] < 0).sum().item(),
    )
    row.update(
        zip(
            (
                "detached_norm",
                "terminal_norm",
                "cosine_full_detached",
                "cosine_terminal_detached",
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
