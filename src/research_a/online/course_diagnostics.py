"""Same-action physical replay probes and independent continuous-course selection."""

import torch

from research_a.models.rollout import unpack
from research_a.online.dynamics import dynamics_step
from research_a.online.footholds import foothold_input, future_footholds


def assess(rows, iteration, previous, course):
    rates = {
        k: sum(x["passed"] for x in rows if x["kind"] == k)
        / sum(x["kind"] == k for x in rows)
        for k in sorted({x["kind"] for x in rows})
    }
    macro = sum(rates.values()) / len(rates)
    distance = sum(x["farthest_m"] for x in rows) / len(rows)
    landings = sum(x["steps_with_load"] for x in rows)
    coverage = sum(x["coverage_sum"] for x in rows) / max(1, landings)
    score = [macro, min(rates.values()), distance, coverage]
    best = previous.get("best", [-1] * 4)
    streak = (
        previous.get("streak", 0) + 1
        if len(rates) == 6 and min(rates.values()) >= 0.8
        else 0
    )
    flat = course.flat_last or [0.0, 0.0, 0.45]
    metrics = score + course.current.tolist() + [flat[0], flat[1], -flat[2]]
    thresholds = (
        [0.01, 0.01, 0.10, 0.01] + [1.0] * len(course.current) + [0.01, 0.10, 0.01]
    )
    peak = previous.get("peak", [-1.0] * len(metrics))
    improved = [
        x >= y + eps for x, y, eps in zip(metrics, peak, thresholds, strict=True)
    ]
    last = iteration if any(improved) else previous["last"]
    return dict(
        rates=rates,
        score=score,
        best=max(score, best),
        new_best=score > best,
        best_round=iteration if score > best else previous["best_round"],
        peak=[x if ok else y for x, y, ok in zip(metrics, peak, improved, strict=True)],
        last=last,
        streak=streak,
        d_passed=previous.get("d_passed", False) or streak >= 2,
        stop="plateau_review" if iteration - max(1500, last) >= 1500 else None,
    )


def _mean(x, mask):
    selected = x[mask]
    return float(selected.float().mean()) if selected.numel() else None


@torch.no_grad()
def replay_check(collector, model, geo, seed):
    """Never give the model a future observation. Use recorded targets as interventions."""
    r = collector.replay
    sensor = collector.depth
    device = r.device
    if r.count - r.oldest < 37:
        return dict(skipped="insufficient replay")
    n = min(sensor.branch_shape[0], 256)
    rng = torch.Generator(device=device).manual_seed(seed)
    start = torch.randint(
        r.oldest + 4, r.count - 31, (n,), generator=rng, device=device
    )
    env = torch.randint(r.num_envs, (n,), generator=rng, device=device)
    batch = r.read(start, env, starts_only=True)
    slots = (start[None] + torch.arange(32, device=device)[:, None]) % r.capacity

    def get(key):
        return r.data[key][slots, env[None]]

    same = get("episode") == get("episode")[:1]
    if "impulse_velocity" in r.data:
        same[1:] &= get("impulse_velocity")[1:].ne(0).any(-1).long().cumsum(0) == 0
    terminal = get("fallen") | get("timeout")
    real = get("next_state")
    tiles = get("tile")[0].tolist()
    kinds = [collector.env.atlas.specs[i][1].kind for i in tiles]
    initial = unpack(batch["state"][:, 0])
    predicted = [initial]
    physical = [initial]
    contacts = []
    falls = []
    for t, (target, prev) in enumerate(
        zip(get("target"), get("previous"), strict=True)
    ):
        actual = unpack(real[t])
        state, out, _ = dynamics_step(model, geo, predicted[-1], target, prev)

        def live(new, old):
            return tuple(
                torch.where(same[t].reshape(-1, *([1] * (v.ndim - 1))), v, u)
                for v, u in zip(new, old, strict=True)
            )

        predicted.append(live(state, predicted[-1]))
        physical.append(live(actual, physical[-1]))
        contacts.append(out[:, 70:72].sigmoid() > 0.5)
        falls.append(geo.reward.termination(predicted[-1], soft=False))
    horizons = (1, 8, 16, 32)

    def command(s, t):
        if "route" in batch:
            from research_a.online import btp_routes
            return btp_routes.command(s, batch["route"][:, 0], t)
        return geo.command(s)

    def observe(states):
        branch = sensor.branch(r, batch)
        result = {}
        for t, s in enumerate(states):
            detail = {}
            branch(s, command(s, t), details=detail)
            if t in horizons or t == 0:
                result[t] = detail["z"]
        return result

    # Comparison uses identical live weights. Physical future poses enter only
    # the scoring branch, after model rollout has completed.
    coverage = sensor.coverage.clone()
    counters = {
        k: getattr(sensor, k)
        for k in (
            "cache_requests",
            "cache_misses",
            "rebuilt_exposures",
            "imagined_exposures",
            "paired_starts",
        )
    }
    old_refresh = sensor.refresh_imagination
    try:
        imagined = observe(predicted)
        sensor.refresh_imagination = True
        measured = observe(physical)
        torch.testing.assert_close(imagined[0], measured[0], equal_nan=True)
    finally:
        sensor.refresh_imagination = old_refresh
        sensor.coverage.copy_(coverage)
        for key, value in counters.items():
            setattr(sensor, key, value)
    feet = torch.stack([geo.feet(s)[0] for s in physical[1:]])
    labels, valid = future_footholds(
        get("fpm_contact"),
        terminal,
        real[..., :3],
        torch.stack([unpack(x)[1] for x in real]),
        feet,
    )
    fpm = sensor.predictor(foothold_input(physical[1], command(physical[1], 1)))
    error = (fpm - labels[0]).norm(dim=-1).mean(1)
    actual_contacts = get("fpm_contact")
    result = {}
    for kind in sorted(set(kinds)):
        group = torch.tensor([k == kind for k in kinds], device=device)
        result[kind] = dict(
            starts=int(group.sum()),
            fpm_labels=int((valid[0] & group).sum()),
            fpm_xy_error_m=_mean(error, valid[0] & group),
            horizons={},
        )
        for t in horizons:
            ok = group & same[t - 1]
            p, rp = predicted[t][:2]
            q, rq = physical[t][:2]
            angle = (
                (((rp.mT @ rq).diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2)
                .clamp(-1, 1)
                .acos()
            )
            a, b = imagined[t], measured[t]
            common = a.isfinite() & b.isfinite() & ok[:, None]
            foot_error = (geo.feet(predicted[t])[0] - feet[t - 1]).norm(dim=-1)
            onset = actual_contacts[t - 1] & ~get("contact")[t - 1] & ok[:, None]
            result[kind]["horizons"][t] = dict(
                samples=int(ok.sum()),
                ended_before=int((group & ~same[t - 1]).sum()),
                position_m=_mean((p - q).norm(dim=-1), ok),
                rotation_rad=_mean(angle, ok),
                feet_m=_mean(foot_error, ok),
                touchdowns=int(onset.sum()),
                touchdown_m=_mean(foot_error, onset),
                predicted_coverage=_mean(a.isfinite(), ok),
                physical_coverage=_mean(b.isfinite(), ok),
                common_cells=int(common.sum()),
                paired_patch_height_mae_m=_mean((a - b).abs(), common),
                contact_disagreement=_mean(
                    contacts[t - 1] != actual_contacts[t - 1], ok
                ),
                termination_disagreement=_mean(
                    falls[t - 1] != geo.reward.termination(physical[t], soft=False), ok
                ),
            )
    return result
