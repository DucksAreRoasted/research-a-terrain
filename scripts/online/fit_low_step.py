"""Fit and verify the one-step world model on disjoint approach trajectories."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from research_a.models.rollout import unpack
from research_a.online.dynamics import deltas
from research_a.online.env import flat_model
from research_a.online.low_step import (
    LandingStepDynamics,
    LowStep,
    RiserStepDynamics,
    StepDynamics,
    StepGeometry,
)

TRAIN_SEEDS = (108, 129, 173, 257, 811, 1319)
HOLDOUT_SEEDS = (1987, 2671, 5011, 8191)
KINDS = ("riser_collision", "edge_landing", "clean_crossing")
WINDOW = 8
MIN_TRIPLETS = 8
MIN_EVENT_F1 = 0.70
MIN_BALANCED_CLASS_RECALL = 0.70
MIN_RANKING = 0.75


def dataset(root, seeds):
    fields = {}
    for seed in seeds:
        with np.load(root / f"seed_{seed}.npz") as pick:
            for key in pick.files:
                fields.setdefault(key, []).append(pick[key])
    return {key: np.concatenate(blocks) for key, blocks in fields.items()}


def predict(model, geo, initial, controls, previous):
    state = unpack(initial)
    delta, contact, forces, events, frames = [], [], [], [], []
    for target in controls.unbind(1):
        state, increment, logits, force, event = model.transition(
            state, geo, target, previous
        )
        delta.append(increment)
        contact.append(logits)
        forces.append(force)
        events.append(event)
        frames.append(state)
        previous = target
    return tuple(torch.stack(v, 1) for v in (delta, contact, forces, events)), frames


def supervise(model, geo, states, actual_target, prior, force, event, positive_weight):
    (increment, contact, pred_force, pred_event), frames = predict(
        model, geo, states[:, 0], actual_target, prior
    )
    motion_loss = ((increment - deltas(states)) / model.y_scale).square().mean()
    contact_loss = F.binary_cross_entropy_with_logits(
        contact, (force[..., 2] >= 35).float()
    )
    force_loss = (
        F.smooth_l1_loss(pred_force / 100, force / 100, reduction="none").sum(-1).mean()
    )
    repairing = isinstance(model, LandingStepDynamics)
    # Weight infrequent event errors without shifting the learned 0.5 boundary.
    event_input = pred_event + positive_weight.log() if repairing else pred_event
    event_loss = F.binary_cross_entropy_with_logits(
        event_input, event.float(), pos_weight=positive_weight
    )
    loss = motion_loss + 0.5 * (force_loss + contact_loss + event_loss)
    if repairing:
        forecast = tuple(torch.cat(v) for v in zip(*frames, strict=True))
        measured = unpack(states[:, 1:].transpose(0, 1).flatten(0, 1))
        # Explicitly supervise position and orientation of the sole against
        # the step edge over the rollout, rather than only the robot increments.
        foot_error = (geo.points(forecast) - geo.points(measured)) / 0.03
        loss = loss + 0.9 * F.smooth_l1_loss(foot_error, torch.zeros_like(foot_error))
    return loss


def train(root, model, geometry, rounds, device):
    sample = dataset(root, TRAIN_SEEDS)
    roots, variants, horizon, _ = sample["target"].shape
    initial = torch.from_numpy(sample["previous"]).to(device)
    rollout = {
        k: torch.from_numpy(sample[k]).flatten(0, 1).to(device)
        for k in ("state", "target", "force", "events")
    }
    labels = rollout["events"] >= torch.tensor([25.0, 35.0], device=device)[:, None]
    fraction = labels.float().mean((0, 1))
    weight = ((1 - fraction) / fraction.clamp_min(0.01)).clamp(1, 12)
    # Preserve the E6 output codec. Widen only scales in formerly constant
    # geometry channels so a new height discontinuity is not a numerical spike.
    model.x_scale[128:196].clamp_min_(0.04)
    optim = torch.optim.Adam(model.parameters(), lr=1e-4)
    repairing = isinstance(model, LandingStepDynamics)
    branch_groups = (
        [
            torch.tensor(np.flatnonzero(sample["kinds"].ravel() == name), device=device)
            for name in KINDS
        ]
        if repairing
        else []
    )
    rng = torch.Generator(device=device).manual_seed(2719)
    for it in range(rounds):
        size = 96 if repairing else 128
        window = (
            (24 if it % 8 == 0 else 16 if it % 4 == 0 else WINDOW)
            if repairing
            else WINDOW
        )
        ids = torch.randint(roots * variants, (size,), device=device, generator=rng)
        for i, group in enumerate(branch_groups):
            ids[i * 16 : (i + 1) * 16] = group[
                torch.randint(len(group), (16,), device=device, generator=rng)
            ]
        start = torch.randint(
            horizon - window + 1, (size,), device=device, generator=rng
        )
        t = start[:, None] + torch.arange(window, device=device)[None]
        prev = torch.where(
            start[:, None] > 0,
            rollout["target"][ids, (start - 1).clamp_min(0)],
            initial[ids // variants],
        )
        loss = supervise(
            model,
            geometry,
            rollout["state"][ids[:, None], torch.cat((t, t[:, -1:] + 1), 1)],
            rollout["target"][ids[:, None], t],
            prev,
            rollout["force"][ids[:, None], t],
            labels[ids[:, None], t],
            weight,
        )
        optim.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optim.step()
        if (it + 1) % 200 == 0 or it + 1 == rounds:
            print(
                json.dumps({"world_updates": it + 1, "loss": float(loss.detach())}),
                flush=True,
            )


def outcomes(front, top, coverage, progress, fell):
    # Compare the first meaningful collision with the first sustained top load.
    first_front = front.argmax(1)
    first_top = top.argmax(1)
    sustained_top = top.sum(1) >= 2
    collision = front.any(1) & (~sustained_top | (first_front <= first_top))
    area = coverage[np.arange(len(coverage)), first_top]
    area = np.where(sustained_top, area, 0.0)
    category = np.where(
        collision,
        0,
        np.where(
            sustained_top & ~fell & (area >= 0.12), np.where(area >= 0.75, 2, 1), -1
        ),
    )
    score = area - collision - fell + 0.15 * np.clip(progress / 0.3, -1, 1)
    return category, score, collision, sustained_top


def f1(truth, prediction):
    positives = int(truth.sum())
    called = int(prediction.sum())
    hits = int((truth & prediction).sum())
    return {
        "f1": 2 * hits / max(1, positives + called),
        "labels": positives,
        "predictions": called,
        "hits": hits,
    }


def diagnose(event, prediction, actual_coverage, forecast_coverage, progress, falls):
    """Swap readouts only. The underlying imagined trajectory stays untouched."""
    actual_front, actual_top = event[..., 0] >= 25, event[..., 1] >= 35
    pred_front, pred_top = prediction[..., 0] >= 0.5, prediction[..., 1] >= 0.5
    combos = {}
    for timing, pose, collision in itertools.product((False, True), repeat=3):
        label = (
            "+".join(
                name
                for name, swap in zip(
                    ("time", "pose", "riser"), (timing, pose, collision), strict=True
                )
                if swap
            )
            or "model_only"
        )
        cat, _, _, _ = outcomes(
            actual_front if collision else pred_front,
            actual_top if timing else pred_top,
            actual_coverage if pose else forecast_coverage,
            progress,
            falls,
        )
        combos[label] = cat
    true_clean = np.arange(len(event)) % 3 == 2
    missed = true_clean & (combos["model_only"] != 2)
    had_top = pred_top.sum(1) >= 2
    true_t, model_t = actual_top.argmax(1), pred_top.argmax(1)
    idx = np.arange(len(event))
    rows = [
        {
            "branch": int(i // 3),
            "initial_error": int(combos["model_only"][i]),
            "true_landing_tick": int(true_t[i]),
            "pred_landing_tick": int(model_t[i]) if had_top[i] else None,
            "true_pose_at_true_time": float(actual_coverage[i, true_t[i]]),
            "true_pose_at_pred_time": float(actual_coverage[i, model_t[i]])
            if had_top[i]
            else None,
            "pred_pose_at_true_time": float(forecast_coverage[i, true_t[i]]),
            "pred_pose_at_pred_time": float(forecast_coverage[i, model_t[i]])
            if had_top[i]
            else None,
            "recovered_by": [k for k, v in combos.items() if v[i] == 2],
        }
        for i in idx[missed]
    ]
    return {
        "clean_cases": int(true_clean.sum()),
        "missed": int(missed.sum()),
        "all_clean_timing": {
            "with_predicted_top_support": int((true_clean & had_top).sum()),
            "early": int((true_clean & had_top & (model_t < true_t)).sum()),
            "median_absolute_error_ticks": (
                float(np.median(np.abs(model_t - true_t)[true_clean & had_top]))
                if (true_clean & had_top).any()
                else None
            ),
        },
        "rescued": {k: int((v[missed] == 2).sum()) for k, v in combos.items()},
        "median_landing_offset_ticks": (
            float(np.median((model_t - true_t)[missed & had_top]))
            if (missed & had_top).any()
            else None
        ),
        "rows": rows,
    }


@torch.no_grad()
def evaluate(root, model, geo, device, seeds=HOLDOUT_SEEDS, diagnostic=False):
    sample = dataset(root, seeds)
    kinds = sample["kinds"]
    selected = []
    rng = np.random.default_rng(647)
    for i, labels in enumerate(kinds):
        if all(kind in labels for kind in KINDS):
            selected.append(
                (i, [rng.choice(np.flatnonzero(labels == kind)) for kind in KINDS])
            )
    if not selected:
        raise RuntimeError("No matched holdout triplets")
    group = np.repeat([x[0] for x in selected], 3)
    variant = np.concatenate([x[1] for x in selected])
    states = torch.tensor(sample["state"][group, variant], device=device)
    targets = torch.tensor(sample["target"][group, variant], device=device)
    previous = torch.tensor(sample["previous"][group], device=device)
    swing = sample["phases"][group, 2].astype(int)
    slots = np.arange(len(group))
    event = sample["events"][group, variant].transpose(0, 3, 1, 2)[slots, swing]
    (delta, _, _, pred_events), frames = predict(
        model, geo, states[:, 0], targets, previous
    )
    predicted_event = (
        pred_events.sigmoid().cpu().numpy().transpose(0, 3, 1, 2)[slots, swing]
    )

    def area(state):
        foot, orient = geo.feet(state)
        return geo.terrain.top(geo.sole_points(foot, orient)[..., :2]).float().mean(-1)

    horizon = targets.shape[1]
    observed_area = (
        area(unpack(states[:, 1:].flatten(0, 1))).reshape(-1, horizon, 2).cpu().numpy()
    )
    predicted_area = torch.stack([area(f) for f in frames], 1).cpu().numpy()
    p = torch.stack([f[0] for f in frames], 1)
    upright = torch.stack([f[1][:, 2, 2] for f in frames], 1)
    index = torch.arange(len(group), device=device)
    truth = outcomes(
        event[..., 0] >= 25,
        event[..., 1] >= 35,
        observed_area[slots, :, swing],
        (states[:, -1, 0] - states[:, 0, 0]).cpu().numpy(),
        sample["falls"][group, variant].any(1),
    )
    prediction = outcomes(
        predicted_event[..., 0] >= 0.5,
        predicted_event[..., 1] >= 0.5,
        predicted_area[slots, :, swing],
        (p[:, -1, 0] - states[:, 0, 0]).cpu().numpy(),
        ((p[..., 2] < 0.5) | (upright < 0.65)).any(1).cpu().numpy(),
    )
    expected = np.tile(np.arange(3), len(selected))
    assert np.array_equal(truth[0], expected), (
        "Data contract and physical scoring diverge"
    )
    confusion = {
        KINDS[i]: {
            label: int((prediction[0][expected == i] == j).sum())
            for j, label in enumerate(KINDS)
        }
        | {"other": int((prediction[0][expected == i] < 0).sum())}
        for i in range(len(KINDS))
    }
    recalls = [(prediction[0][expected == k] == k).mean().item() for k in range(3)]
    pair = [(0, 1), (0, 2), (1, 2)]
    truth_score = truth[1].reshape(-1, 3)
    pred_score = prediction[1].reshape(-1, 3)
    ranking = (
        np.concatenate(
            [
                (truth_score[:, b] - truth_score[:, a])
                * (pred_score[:, b] - pred_score[:, a])
                > 0
                for a, b in pair
            ]
        )
        .mean()
        .item()
    )
    by_pair = {
        f"{KINDS[a]} vs {KINDS[b]}": float(
            (
                (truth_score[:, b] - truth_score[:, a])
                * (pred_score[:, b] - pred_score[:, a])
                > 0
            ).mean()
        )
        for a, b in pair
    }
    front, top = f1(truth[2], prediction[2]), f1(truth[3], prediction[3])
    finite = bool(delta.isfinite().all())
    metrics = {
        "holdout_seeds": seeds,
        "triplets": len(selected),
        "horizon": horizon,
        "riser": front,
        "top_support": top,
        "recall_by_case": dict(zip(KINDS, recalls, strict=True)),
        "mean_recall": sum(recalls) / 3,
        "confusion": confusion,
        "rank_agreement": ranking,
        "rank_agreement_by_pair": by_pair,
        "final_pelvis_mae_m": float(
            (p[index, -1] - states[:, -1, :3]).norm(dim=-1).mean()
        ),
        "passed": finite
        and len(selected) >= MIN_TRIPLETS
        and min(front["f1"], top["f1"]) >= MIN_EVENT_F1
        and sum(recalls) / 3 >= MIN_BALANCED_CLASS_RECALL
        and ranking >= MIN_RANKING,
    }
    if diagnostic:
        metrics["oracle_swaps"] = diagnose(
            event,
            predicted_event,
            observed_area[slots, :, swing],
            predicted_area[slots, :, swing],
            (p[:, -1, 0] - states[:, 0, 0]).cpu().numpy(),
            ((p[..., 2] < 0.5) | (upright < 0.65)).any(1).cpu().numpy(),
        )
    print(json.dumps(metrics, allow_nan=False), flush=True)
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("--updates", type=int, default=1800)
    parser.add_argument(
        "--evaluate-model",
        type=Path,
        help="Run the locked holdout against an existing pilot model",
    )
    parser.add_argument("--diagnose", action="store_true")
    parser.add_argument(
        "--repair-from",
        type=Path,
        help="Initialize the landing-aware model from the original pilot",
    )
    parser.add_argument("--output-model", type=Path)

    parser.add_argument("--holdout-seeds", type=int, nargs="+", default=HOLDOUT_SEEDS)
    args = parser.parse_args()
    torch.manual_seed(108)
    device = "cuda"
    step = LowStep()
    geometry = StepGeometry(flat_model(terrain=step), device, step)
    if args.evaluate_model is not None:
        weights = torch.load(
            args.evaluate_model, map_location="cpu", mmap=True, weights_only=True
        )
        cls = StepDynamics
        if any(k.startswith("event_readout.") for k in weights):
            cls = LandingStepDynamics
        if any(k.startswith("riser_readout.") for k in weights):
            cls = RiserStepDynamics
        model = cls().to(device)
        model.load_state_dict(weights)
        evaluate(
            args.data, model.eval(), geometry, device, args.holdout_seeds, args.diagnose
        )
        return
    if args.repair_from is not None:
        model = LandingStepDynamics().to(device)
        state = torch.load(
            args.repair_from, map_location="cpu", mmap=True, weights_only=True
        )
        allowed_missing = "event_readout."
    else:
        model = StepDynamics().to(device)
        state = torch.load(
            args.checkpoint, map_location="cpu", mmap=True, weights_only=True
        )["model"]
        allowed_missing = "step_contacts."
    restored = model.load_state_dict(state, strict=False)
    if restored.unexpected_keys or any(
        not key.startswith(allowed_missing) for key in restored.missing_keys
    ):
        raise ValueError("Incompatible source weights")
    train(args.data, model, geometry, args.updates, device)
    model.eval()
    torch.save(model.state_dict(), args.output_model or (args.data / "one_step_wm.pt"))
    evaluate(args.data, model, geometry, device, args.holdout_seeds, args.diagnose)


if __name__ == "__main__":
    main()
