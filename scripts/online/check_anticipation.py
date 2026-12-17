"""Check graph connectivity on recorded M6 observations without fitting any model."""

from types import SimpleNamespace

import mujoco as mj
import numpy as np
import torch

from research_a.online.actions import JointTargets
from research_a.online.anticipation import forecast_loss, physical_targets
from research_a.online.collector import proprioception
from research_a.online.dynamics import FlatGeometry
from research_a.online.low_step import StepActor
from research_a.online.m8 import push


def main():
    torch.manual_seed(123)
    f = np.load("results/btp/m711/7113.npz")
    model = mj.MjModel.from_binary_path("results/btp/m720/demo/course.mjb")
    g = FlatGeometry(model, "cuda")
    j = JointTargets(model, "cuda", tgi_pose=True)
    actor = StepActor(
        {
            "anticipate": True,
            "btp": True,
            "representation": "HC",
            "normalize": True,
            "tgi_recipe": True,
            "tgi_feedback": True,
            "course_fused_actor": True,
        }
    ).cuda()

    def t(k):
        return torch.tensor(f[k], device="cuda")

    active = t("active")
    raw = t("raw")
    cmd = t("cmd")
    scan = t("scan")
    force = raw.new_zeros(*raw.shape[:2], 2, 3)
    force[..., 2] = t("load")
    tick, env = (
        active[:-64:20] & active[64::20] & (scan[:-64:20, :, -5:].amax(2) > 0)
    ).nonzero(as_tuple=True)
    tick *= 20
    ok = tick >= 6
    tick, env = tick[ok], env[ok]
    idx = torch.cat([(env % 6 == i).nonzero().flatten()[:32] for i in range(6)])
    tick, env = tick[idx], env[idx]
    print("samples", torch.bincount(env % 6))
    h = proprioception(raw[tick, env], j.default, t("prev")[tick, env])[:, None]
    motion = h.new_zeros(len(h), 5, 10)
    for i in range(-5, 1):
        motion = push(motion, raw[tick + i, env, 42:], force[tick + i - 1, env, :, 2])
    b = {
        "start": tick,
        "env": env,
        "history": h,
        "history_mask": None,
        "motion": motion,
        "command": cmd[tick, env, None],
    }
    replay = SimpleNamespace(
        count=len(raw),
        capacity=len(raw),
        oldest=0,
        data={
            "state": raw,
            "next_state": t("nxt"),
            "terrain_observation": scan,
            "foot_force": force,
            "episode": (~active).long(),
            "fallen": t("bad"),
            "timeout": ~active,
        },
    )
    b.update(physical_targets(replay, b, g))
    print("valid", b["future_valid"].sum(0))
    s = b["observed_scan"].clone().requires_grad_()
    out = actor.mean(h, None, b["command"][:, 0], s, motion)
    grad = torch.autograd.grad(out.square().sum(), s)[0]
    print(
        "far slots connected", torch.bincount(env[grad[:, -10:-5].abs().sum(1) > 0] % 6)
    )
    loss = forecast_loss(actor, b)
    print("finite", out.isfinite().all().item(), loss.isfinite().item())
    assert torch.isfinite(loss)

    assert torch.isfinite(out).all()
    assert torch.bincount(env % 6).tolist() == [32] * 6
    assert (grad[:, -10:-5].abs().sum(1) > 0).all()


if __name__ == "__main__":
    main()
