"""E6 initialization and durable numbered training snapshots."""

import os
from pathlib import Path

import torch
from torch.nn import functional as F

from research_a.online.replay import FRAME, HISTORY


def migrate_e6(source, actor):
    """Keep history exactly or reproduce the legacy constant-history projection."""
    weights = dict(source)
    old = weights["net.0.weight"]
    end = HISTORY * FRAME
    if old.shape[1] != end + HISTORY + 3:
        raise ValueError("Expected a proprioceptive E6 checkpoint")
    if actor.single_frame:
        weights["net.0.bias"] = source["net.0.bias"] + old[:, end:end + HISTORY].sum(1)
        frames = old[:, :end].reshape(len(old), HISTORY, FRAME).sum(1)
        old = torch.cat((frames, old[:, -3:]), 1)
    weights["net.0.weight"] = F.pad(old, (0, 102))
    weights.update({"extra_norm." + k: v for k, v in actor.extra_norm.state_dict().items()})
    if actor.adapt is not None:
        weights.update({"adapt." + k: v for k, v in actor.adapt.state_dict().items()})
    return weights


def full_milestone(step, *, legacy=False):
    """Absolute rounds, including when continuing a previous run."""
    if not legacy:
        return step > 0 and step % 5000 == 0
    # Historical run summaries must still check the original schedule.
    if step <= 2000:
        return step == 2000
    if step <= 4000:
        return step % 1000 == 0
    if step <= 10000:
        return step % 2000 == 0
    return step % 5000 == 0


def research_weights(snapshot):
    """Portable evaluation checkpoint. Excludes simulator, replay and optimizer state."""
    keys = ("round", "config", "run", "progress", "model", "actor", "ema",
            "critic", "fpm", "fpm_round", "fpm_active")
    if snapshot["config"].get("btp"):
        keys += ("btp",)
    return {**{k: snapshot[k] for k in keys}, "weights_only": True}


def save_round(directory, snapshot, *, best=False, tiered=False, final=False):
    directory = Path(directory)
    step = snapshot["round"]
    numbered = not tiered or final or full_milestone(step)
    # Keep the latest resumable even between milestones. Only numbered full
    # snapshots should be picked up by the external models_*.pt archiver.
    target = directory / (f"models_{step}.pt" if numbered else "latest.pt")
    tmp = directory / ".checkpoint.tmp"
    if tiered:
        torch.save(research_weights(snapshot), tmp)
        tmp.replace(directory / f"weights_{step}.pt")
    # BTP is evaluation-only on disk. No replay or optimizer can be restored.
    portable_only = tiered and snapshot["config"].get("btp")
    if portable_only:
        target = directory / f"weights_{step}.pt"
    else:
        torch.save(snapshot, tmp)

    def publish(source, alias):
        link = directory / f".{alias}.tmp"
        link.unlink(missing_ok=True)
        os.link(source, link)
        link.replace(directory / f"{alias}.pt")
        link.unlink(missing_ok=True)

    latest = directory / "latest.pt"
    if tiered and latest.exists():
        publish(latest, "previous")
    if not portable_only:
        tmp.replace(target)
    if target != latest:
        publish(target, "latest")
    if best:
        publish(target, "best")


def protect_gait(actor):
    """Train only the terrain columns. Optimizers start fresh with no weight decay."""
    actor.requires_grad_(False)
    actor.freeze_proprio_norm = True
    if actor.adapt is not None:
        actor.adapt.requires_grad_(True)
        return
    weight = actor.net[0].weight.requires_grad_(True)
    weight.register_hook(lambda grad: F.pad(grad[:, -102:], (grad.shape[1]-102, 0)))


def assess(rows, iteration, previous):
    """Compare identical validation scenes. Use worst family for promotion."""
    rates = {}
    for kind in sorted({r["kind"] for r in rows}):
        subset = [r for r in rows if r["kind"] == kind]
        rates[kind] = sum(r["passed"] for r in subset)/len(subset)
    macro = sum(rates.values())/len(rates)
    distance = sum(r["farthest_m"] for r in rows)/len(rows)
    score = [macro, min(rates.values()), distance]
    best = previous.get("best", [-1, -1, -1])
    peak = previous.get("peak", [-1, -1, -1])
    improved = [x >= y + eps for x, y, eps in zip(score, peak, (.01, .01, .10))]
    last = iteration if any(improved) else previous["last"]
    streak = previous.get("streak", 0)+1 if min(rates.values()) >= .8 else 0
    stop = "promote" if streak >= 2 else None
    if not stop and iteration-max(1500, last) >= 1000:
        stop = "plateau"
    return dict(rates=rates, score=score, best=max(score, best), new_best=score > best,
                peak=[x if ok else y for x, y, ok in zip(score, peak, improved)],
                last=last, streak=streak, stop=stop)
