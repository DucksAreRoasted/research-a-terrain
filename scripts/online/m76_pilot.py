"""M7.6 offline BTP policy-head pilot, starting from M6 train trajectories only."""

import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
from m7_forks import perturb
from m71_data import OUT, setup

from research_a.models.rollout import unpack
from research_a.online import btp_routes as routes
from research_a.online.dynamics import new_model
from research_a.online.gpu_course_depth import FixedImaginedDepth
from research_a.online.viability import Root, depth_start, rollout

ROOT = Path("results/btp/m76")
H = 48
SPLIT = 16
N = 24
K = 4


@torch.no_grad()
def initialize(data, ids, e, sensor):
    t, j = ids.T

    def grab(key, k=0):
        return data[key][t + k, j]

    raw = grab("raw")
    e.route.copy_(data["route"][j])
    e.steps.copy_(t)
    r = routes.snapshot(e)
    cmd = routes.command(unpack(raw), r)
    sensor.sequence.fill_(-1)
    # All starts share the exposure phase. No future physical poses are read.
    for k in range(-200, 1, 5):
        sensor.observe(grab("raw", k), t + k, e.episode, 200 + k, command=cmd)
    refs = (
        sensor.rows[:, None] * sensor.capacity
        + (sensor.sequence[:, None] - sensor.lag) % sensor.capacity
    ).int()
    stamps = sensor.slot_ticks[refs].clone()
    refs.masked_fill_(sensor.sequence[:, None] < sensor.lag, -1)
    stamps.masked_fill_(refs < 0, -1000)

    def root():
        return Root(raw, grab("prev"), r, depth_start(sensor, refs, stamps, t, H))

    return root


def main():
    ROOT.mkdir(exist_ok=True, parents=True)
    torch.manual_seed(76)
    rng = np.random.default_rng(76)
    cp, actor, e, geo, s = setup(16000, "train", N, True)
    actor.requires_grad_(False)
    suffix = copy.deepcopy(actor)
    actor.btp_head.requires_grad_(True)
    model = new_model(e.device, cp["config"]).eval().requires_grad_(False)
    model.load_state_dict(cp["model"])
    with np.load(OUT / "train_16000.npz") as z:
        data = {
            k: torch.as_tensor(z[k], device=e.device) for k in ("raw", "prev", "route")
        }
        t, j = np.nonzero(z["active"])
        x = z["pos"][t, j, 0]
        keep = (t >= 200) & (t % 5 == 0) & (x >= 1.6) & (x < 6.4)
        pool = [np.stack((t, j), 1)[keep & (j % 6 == i)] for i in range(6)]
    params = list(actor.btp_head.parameters())
    opt = torch.optim.AdamW(params, lr=1e-5, weight_decay=0.0)
    logs = []

    def compute(x, u):
        value = rollout(
            actor, suffix, model, geo, e.joints, e.feedback_reward, x, u, SPLIT, H
        )
        return value.detach(), torch.autograd.grad(-value.mean(), params)

    def capture_step(x, u):
        d = x.depth
        branch = FixedImaginedDepth(s, d.refs, d.stamps, d.start, d.steps, d.scratch)
        return compute(Root(x.raw, x.previous, x.route, branch), u)

    for iteration in range(32):
        begin = time.perf_counter()
        ids = np.concatenate([p[rng.integers(len(p), size=N // 6)] for p in pool])
        root = initialize(data, torch.as_tensor(ids, device=e.device), e, s)
        leg = rng.integers(2, size=(N, 2))
        kind = rng.integers(4, size=(N, 2))
        pulse = perturb(e, leg.flatten(), (2 * kind + 1).flatten()).reshape(N, 2, 29)
        pulses = torch.cat([pulse, -pulse], 1)
        opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        start = time.perf_counter()
        x = root()
        if iteration == 0:
            fixed, static_u = x, pulses
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(2):
                    capture_step(fixed, static_u)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    value, gradients = capture_step(fixed, static_u)
            torch.cuda.current_stream().wait_stream(stream)
        else:
            static_u.copy_(pulses)
            for field in ("raw", "previous", "route"):
                getattr(fixed, field).copy_(getattr(x, field))
            for field in ("refs", "stamps", "start", "steps"):
                getattr(fixed.depth, field).copy_(getattr(x.depth, field))
        graph.replay()
        if iteration in (0, 1, 31):
            y, g = compute(root(), pulses)
            for a, b in zip((value, *gradients), (y, *g), strict=True):
                torch.testing.assert_close(a, b, rtol=0.001, atol=1e-5)
        for p, grad in zip(params, gradients, strict=True):
            p.grad = grad.clone()
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        opt.step()
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        with torch.no_grad():
            for dst, src in zip(suffix.btp_head.parameters(), params, strict=True):
                dst.copy_(src)
        logs.append(
            {
                "step": iteration + 1,
                "seconds": elapsed,
                "score": value.mean().item(),
                "wall": time.perf_counter() - begin,
                "checked": iteration in (0, 1, 31),
                "grad": norm.item(),
                "spread": value.std(1).mean().item(),
            }
        )
        print(logs[-1], flush=True)
    assert all(p.grad is None for p in model.parameters())
    state = actor.state_dict()
    changed = [k for k, v in state.items() if not torch.equal(v.cpu(), cp["ema"][k])]
    assert changed and all(k.startswith("btp_head.") for k in changed)
    (ROOT / "pilot.json").write_text(json.dumps(logs, indent=2))
    # Evaluation only. Retain source round and distinguish from resume files.
    torch.save(
        {
            "ema": state,
            "config": cp["config"],
            "fpm": cp["fpm"],
            "btp": cp["btp"],
            "round": 16000,
            "m76_updates": 32,
        },
        ROOT / "policy.pt",
    )


if __name__ == "__main__":
    main()
