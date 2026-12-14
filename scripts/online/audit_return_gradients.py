"""Directional audit on saved physical pairs. Separate true forward differences and proxy gradients."""

import argparse
import json
from pathlib import Path

import torch
from audit_paired_returns import (
    H,
    NativePhysics,
    average,
    configure,
    critic_for,
    rollout,
    save,
    scores,
    setup,
)
from torch.nn.functional import cosine_similarity

from research_a.online.dynamics import new_model
from research_a.online.wm_terrain import load_world


def restore(checkpoint, directory, arm, n):
    report = json.loads((directory / "report.json").read_text())
    cp = torch.load(checkpoint, map_location="cpu", weights_only=True)
    import hashlib

    if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != report["sha256"]:
        raise ValueError("Actor/critic checkpoint differs from pair generation")
    data = torch.load(directory / "pairs.pt", map_location="cuda:0", weights_only=True)
    trained = torch.load(
        directory / (arm + ".pt"), map_location="cuda:0", weights_only=True
    )
    env, geo, c = setup(
        cp, "validation", report["validation_rows"], n, report["seed"] + 1
    )
    configure(geo, env, trained["config"])
    model = new_model(env.device, trained["config"])
    load_world(model, trained["config"], trained)
    model.eval().requires_grad_(False)
    c.actor.eval().requires_grad_(False)
    # Remap the saved exposures by original environment to a compact batch.
    ids = torch.arange(n, device=env.device) * 2
    if len(data["batch"]["start"]) < 2 * n:
        raise ValueError("Requested more distinct anchors than were saved")
    batch = {k: v[ids] for k, v in data["batch"].items()}
    rows = batch["env"]
    for key, value in data["prefix"].items():
        getattr(c.depth, key).copy_(value[rows])
    c.replay.data = {k: v[:, rows] for k, v in data["meta"].items()}
    batch["env"] = torch.arange(n, device=env.device)
    return env, geo, c, critic_for(cp), batch, model, data["real"]["action"][ids]


def objective(trace, physical):
    return scores(trace, hard=physical)["plain"][:, -1]


def summarize(x, y, mask):
    active = mask & (x.abs() > 1e-5) & (y.abs() > 1e-5)
    return dict(
        n=int(mask.sum()),
        near_zero=int((mask & ~active).sum()),
        agree=average((x[active] * y[active]) > 0),
        mae=average((x - y).abs()[mask]),
        median_abs_model=float(x[mask].abs().median()) if mask.any() else None,
        median_abs_difference=float(y[mask].abs().median()) if mask.any() else None,
    )


def changes(a, b):
    bad = (a["event"] != b["event"]).any(1) | (a["done"] != b["done"]).any(1)
    bad |= ((a["contact"] > 0.5) != (b["contact"] > 0.5)).flatten(1).any(1)
    if "cells" in a:
        bad |= (a["cells"] != b["cells"]).flatten(1).any(1)
        bad |= (a["known"] != b["known"]).flatten(1).any(1)
    if "highest" in a:
        bad |= (a["highest"] != b["highest"]).flatten(1).any(1)
    bad |= (a["reward_cells"] != b["reward_cells"]).flatten(1).any(1)
    bad |= (a["saturated"] | b["saturated"]).flatten(1).any(1)
    return bad


def audit(context, closed, epsilons, seed):
    env, geo, c, critic, batch, wm, base = context
    n = len(base)
    gen = torch.Generator(device=base.device).manual_seed(seed)
    # Four orthogonal directions in the first eight leg-action vectors.
    q = torch.linalg.qr(torch.randn(n, 8 * 12, 4, device=base.device, generator=gen)).Q
    basis = base.new_zeros(n, 4, H, 29)
    basis[:, :, :8, :12] = q.mT.reshape(n, 4, 8, 12)

    def run(delta, physical=False):
        return rollout(
            env,
            geo,
            c,
            critic,
            batch,
            wm=None if physical else wm,
            actions=None if closed else base + delta,
            offset=delta if closed else None,
            diagnostics=True,
        )

    zeros = torch.zeros_like(base, requires_grad=True)
    trace = run(zeros)
    reward = objective(trace, False)
    gradient = torch.autograd.grad(reward.sum(), zeros, retain_graph=True)[0]
    first = torch.autograd.grad(trace["reward"][:, 0].sum(), zeros, retain_graph=True)[
        0
    ]
    projected_first = (first[:, None] * basis).sum((-1, -2))
    progress = torch.autograd.grad(trace["pos"][:, -1, 0].sum(), zeros)[0]
    projected = (gradient[:, None] * basis).sum((-1, -2))
    projected_x = (progress[:, None] * basis).sum((-1, -2))
    g = gradient.clone()
    g[:, 8:] = 0
    g[:, :, 12:] = 0
    direction = g / g.flatten(1).norm(dim=1).clamp_min(1e-9)[:, None, None]
    result = dict(
        forward=reward.detach().tolist(),
        projected=projected.tolist(),
        highest_tie_rollouts=int(trace["tied"].flatten(1).any(1).sum())
        if "tied" in trace
        else None,
        saturation_rollouts=int(trace["saturated"].flatten(1).any(1).sum()),
    )
    with torch.no_grad():
        origin = run(torch.zeros_like(base), True)
        real0 = objective(origin, True)
        repeat = run(torch.zeros_like(base), True)
        repeat_error = (objective(repeat, True) - real0).abs()
        result["repeat_max_abs"] = float(repeat_error.max())
        result["repeat_median_abs"] = float(repeat_error.median())
        for eps in epsilons:
            fd, fd_x, fd_real, unstable, physical_change = [], [], [], [], []
            fd_real_soft = []
            fd_first, first_switch = [], []
            for d in basis.unbind(1):
                a, b = run(eps * d), run(-eps * d)
                fd_first.append((a["reward"][:, 0] - b["reward"][:, 0]) / (2 * eps))
                first_switch.append(
                    changes(
                        {k: v[:, :1] for k, v in a.items()},
                        {k: v[:, :1] for k, v in b.items()},
                    )
                )
                fd.append((objective(a, False) - objective(b, False)) / (2 * eps))
                fd_x.append((a["pos"][:, -1, 0] - b["pos"][:, -1, 0]) / (2 * eps))
                unstable.append(changes(a, b))
                a, b = run(eps * d, True), run(-eps * d, True)
                fd_real.append((objective(a, True) - objective(b, True)) / (2 * eps))
                physical_change.append(changes(a, b))
                fd_real_soft.append(
                    (objective(a, False) - objective(b, False)) / (2 * eps)
                )
            fd, fd_x, fd_real, unstable, physical_change = [
                torch.stack(x, 1)
                for x in (fd, fd_x, fd_real, unstable, physical_change)
            ]
            plus = objective(run(eps * direction, True), True)
            minus = objective(run(-eps * direction, True), True)
            gain = plus - real0
            reliable = gain.abs() > torch.maximum(
                repeat_error, torch.full_like(gain, 1e-5)
            )
            all_rows = torch.ones_like(unstable)
            result[str(eps)] = dict(
                first_smooth=summarize(
                    projected_first,
                    torch.stack(fd_first, 1),
                    ~torch.stack(first_switch, 1),
                ),
                model=summarize(projected, fd, all_rows),
                model_no_detected_switch=summarize(projected, fd, ~unstable),
                model_switch=summarize(projected, fd, unstable),
                progress=summarize(projected_x, fd_x, all_rows),
                physical=summarize(projected, fd_real, all_rows),
                physical_matched_soft=summarize(
                    projected, torch.stack(fd_real_soft, 1), all_rows
                ),
                physical_no_detected_switch=summarize(
                    projected, fd_real, ~physical_change
                ),
                physical_switch=summarize(projected, fd_real, physical_change),
                cosine_model_4d=average(cosine_similarity(projected, fd)),
                cosine_physical_4d=average(cosine_similarity(projected, fd_real)),
                gain_mean=average(gain),
                gain_median=float(gain.median()),
                gain_above_noise=int((reliable & (gain > 0)).sum()),
                loss_above_noise=int((reliable & (gain < 0)).sum()),
                positive_vs_negative=average(plus > minus),
            )
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("directory", type=Path)
    p.add_argument("--arm", default="g1-g1")
    p.add_argument("--envs", type=int, default=24)
    p.add_argument("--eps", type=float, nargs="+", default=[0.003, 0.03, 0.3])
    p.add_argument("--grad", choices=("none", "height", "fpm", "both"), default="none")
    p.add_argument("--native", action="store_true")
    p.add_argument("--closed-only", action="store_true")
    args = p.parse_args()
    torch.manual_seed(108)
    context = restore(args.checkpoint, args.directory, args.arm, args.envs)
    context[2].depth.scan_grad = args.grad
    if args.native:
        context[0].native = NativePhysics(context[0])
    report = dict(
        native=args.native,
        arm=args.arm,
        grad=args.grad,
        n=args.envs,
        seed=108,
        objective="32-step discounted pure reward. Model soft survival, physical hard termination. No Critic, event cutoff, likelihood or symmetry. Forward reward contains straight-through terms.",
    )
    suffix = "-native" if args.native else ""
    path = args.directory / f"directions-{args.arm}-{args.grad}{suffix}.json"
    for closed in [True] if args.closed_only else [False, True]:
        name = "closed" if closed else "open"
        report[name] = audit(context, closed, args.eps, 108)
        save(path, report)
        print(name, flush=True)


if __name__ == "__main__":
    main()
