"""Validate signed pulse proposals on training tiles before policy distillation."""

import gc
import math

import numpy as np
import pandas as pd
import torch
import warp as wp
from m711_bank import ROOT, SOURCES, env, frame, routes, unpack

from research_a.online.dynamics import new_model
from research_a.online.replay_adjoint import local_gradient, unit_direction

H = 66
WINDOWS = (20, 30, 40, 50, 60)
CONTROL = (0.0, 0.12, -0.12, 0.30, -0.30, 0.30, -0.30)
L = len(CONTROL)


def propose(source, z, t, j, *, stage_utility=None):
    cp, actor, e, geo, _ = env(source)
    model = new_model(e.device, cp["config"]).eval().requires_grad_(False)
    model.load_state_dict(cp["model"])
    actor.requires_grad_(False)
    ticks = t[None, :] - H + 1 + torch.arange(H, device=e.device)[:, None]
    b = {k: z[k][ticks, j] for k in ("raw", "nxt", "target", "scan", "cmd", "bad")}
    b["bad"] = b["bad"].unsqueeze(-1)
    prev = z["prev"][ticks[0], j]
    grad, err = local_gradient(
        actor,
        model,
        geo,
        e.joints,
        e.feedback_reward,
        b,
        prev,
        H - 1,
        torch.zeros_like(prev),
        all_ticks=True,
        stage_utility=stage_utility,
    )
    assert err < 0.001 and torch.isfinite(grad).all()
    return grad


@torch.no_grad()
def verify(source, z, t, j, grad, capture=False, *, progress_starts=None):
    n = len(t)
    _, actor, e, _, s = env(source, n * L)
    warm = wp.to_torch(e.sim.wp_data.qacc_warmstart)
    gen = torch.Generator(device=e.device).manual_seed(source[2] + 11)

    def repeat(v):
        return v.repeat_interleave(L, 0)

    e.origins.copy_(repeat(z["origins"][j]))
    e.tile.copy_(repeat(j % 6))
    e.route.copy_(repeat(z["route"][j]))
    examples = []
    stats = []
    tracking = progress_starts is not None
    if tracking and (capture or source[0] != "train"):
        raise ValueError("Progress labels require training trajectories")
    limit = 75 if tracking else 145
    for offset in [0] if tracking else [40] if capture else WINDOWS:
        start = (t - offset) // 5 * 5
        i = torch.arange(8, device=e.device)[:, None]
        grad_win = (
            grad[:8]
            if tracking
            else grad[start - t + H - 1 + i, torch.arange(n, device=e.device)]
        )
        if tracking:
            assert torch.equal(start, progress_starts)
            progress_error = torch.zeros(n * L, device=e.device)
            failed = torch.zeros_like(progress_error, dtype=torch.bool)
        weights = torch.sin((i + 1) * math.pi / 9)
        g = unit_direction((grad_win * weights[:, :, None]).sum(0))
        direction = g[:, None].expand(-1, L, -1).clone()
        direction[:, -2:] = unit_direction(
            torch.randn(n, 1, 29, generator=gen, device=e.device)
        )
        pulse = (direction * grad.new_tensor(CONTROL)[None, :, None]).flatten(0, 1)
        raw = repeat(z["raw"][start, j])
        e.qpos.copy_(raw[:, :36])
        e.qvel.copy_(raw[:, 36:])
        e.ctrl.copy_(e.joints.controls(repeat(z["prev"][start, j])))
        e.steps.copy_(repeat(start))
        warm.zero_()
        s.sequence.fill_(-1)
        # A regular phase aligns all the exposures. Episodes with a shorter
        # history have no exposures before tick zero.
        for lag in range(-200, 0, 5):
            idx = start + lag
            past = repeat(z["raw"][idx.clamp_min(0), j])
            valid = repeat(idx >= 0)
            step = repeat(idx).masked_fill(~valid, 1)
            s.observe(
                past,
                step,
                e.episode,
                lag + 200,
                command=repeat(z["cmd"][idx.clamp_min(0), j]),
            )
        duration = torch.zeros_like(e.steps)
        active = torch.ones_like(duration, dtype=torch.bool)
        progress = raw[:, 0].clone()
        inputs = []
        poses = []
        if capture:
            poses.append(e.qpos.clone())
        for tick in range(limit):
            raw = e.state()
            state = unpack(raw)
            cmd = routes.command(state, routes.snapshot(e))
            scan = s.observe(raw, e.steps, e.episode, tick + 200, command=cmd)
            obs = frame(state, e.joints.default, e.joints.from_controls(e.ctrl))
            act = actor.transform(actor.mean(obs[:, None], None, cmd, scan))
            if tick < 8:
                if tick == 0:
                    torch.testing.assert_close(
                        act.view(n, L, -1),
                        act[::L, None].expand(n, L, -1),
                        atol=1e-5,
                        rtol=0.0,
                    )
                base = actor.encode(obs[:, None], None, cmd, scan[:, :200])
                inputs.append(torch.cat([base[:, :99], scan[:, 200:]], 1))
                act += pulse * weights[tick]
            nxt, _, bad, end = e.step(act.clamp(-10, 10))
            if capture:
                poses.append(e.qpos.clone())
            if tracking:
                from research_a.models.rollout import mv

                post = unpack(nxt)
                vel = mv(post[1].mT, post[3])[:, :2]
                diff = (vel - cmd[:, :2]).square().sum(1) + 0.16 * (
                    post[4][:, 2] - cmd[:, 2]
                ).square()
                progress_error += diff * active
                failed |= active & bad
            duration += active.long()
            duration.masked_fill_(active & e.passed, limit)
            progress = torch.where(active, nxt[:, 0], progress)
            active &= ~(bad | end)
        duration = duration.view(n, L)
        if capture:
            import mujoco as mj

            q = torch.stack(poses).view(146, n, L, 36)[:, :, [0, 3]].cpu().numpy()
            np.testing.assert_array_equal(q[0, :, 0], q[0, :, 1])
            np.savez(
                ROOT / "video.npz",
                q=q,
                lanes=j.cpu().numpy(),
                duration=duration[:, [0, 3]].cpu().numpy(),
            )
            mj.mj_saveModel(e.model, str(ROOT / "video.mjb"), None)
            return
        progress = (progress - repeat(z["raw"][start, j, 0])).view(n, L)
        # Require at least another 0.6s beyond both the sham and the opposite direction.
        # Keep comparisons at equal magnitude and avoid teaching stationary escapes.
        margin = duration[:, 1:5] - torch.maximum(
            duration[:, 0:1], duration[:, [2, 1, 4, 3]]
        )
        accepted = (margin >= 30) & (progress[:, 1:5] >= progress[:, :1] - 0.05)
        scores = duration[:, 1:5].float() + progress[:, 1:5].clamp(-1, 1) * 3
        if tracking:
            mae = progress_error.reshape(n, L) / limit
            delta = progress[:, 1:5] - torch.maximum(
                progress[:, :1], progress[:, [2, 1, 4, 3]]
            )
            valid = ~failed.view(n, L)
            accepted = (
                (delta > 0.025)
                & valid[:, 1:5]
                & valid[:, :1]
                & (mae[:, 1:5] < mae[:, :1])
            )
            scores = delta
        best = scores.masked_fill(~accepted, -1e4).argmax(1) + 1
        take = accepted.any(1)
        ids = torch.arange(n, device=e.device)[take] * L + best[take]
        examples.append((torch.stack(inputs, 1)[ids], pulse[ids, None] * weights))
        if tracking:
            return (*examples[0], best[take], j[take], progress, mae, failed.view(n, L))
        for idx, (lane, a, ds, choice, ok) in enumerate(
            zip(
                j.tolist(),
                start.tolist(),
                duration.tolist(),
                best.tolist(),
                take.tolist(),
                strict=True,
            )
        ):
            stats.append([source[2], lane, a, offset, *ds, choice if ok else 0])
        print(source, offset, duration.float().mean(0).tolist(), len(ids), flush=True)
    df = pd.DataFrame(
        stats,
        columns=[
            "seed",
            "lane",
            "start",
            "before",
            "zero",
            "p12",
            "n12",
            "p30",
            "n30",
            "random",
            "opposite",
            "choice",
        ],
    )
    df.to_csv(ROOT / f"{source[2]}.proposals.csv", index=False)
    if source[0] != "train":
        return
    inputs, labels = [torch.cat(v).cpu() for v in zip(*examples, strict=True)]
    assert torch.isfinite(inputs).all() and torch.isfinite(labels).all()
    torch.save((inputs, labels), ROOT / f"{source[2]}.examples.pt")


def run(source, capture=False):
    assert source in SOURCES
    with np.load(ROOT / f"{source[2]}.npz") as b:
        z = {
            k: torch.tensor(b[k], device="cuda")
            for k in (
                "raw",
                "nxt",
                "target",
                "prev",
                "cmd",
                "scan",
                "route",
                "origins",
                "bad",
                "active",
            )
        }
    t, j = (z["bad"] & z["active"]).nonzero(as_tuple=True)
    assert t.min() >= H and len(j.unique()) == len(t)
    grad = propose(source, z, t, j)
    gc.collect()
    torch.cuda.empty_cache()
    verify(source, z, t, j, grad, capture=capture)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--test", action="store_true")
    for source in SOURCES[2:] if parser.parse_args().test else SOURCES[:2]:
        run(source)
        gc.collect()
        torch.cuda.empty_cache()
