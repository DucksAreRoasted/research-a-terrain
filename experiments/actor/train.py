"""Optimize a bounded residual with a frozen differentiable world model."""

import argparse
import json

import numpy as np
import torch

from experiments.actor import task_reward as task
from experiments.actor.prepare import OUT
from experiments.world_model.return_gradient import RANK, frozen, reward
from research_a.models.fixed_actor import (
    POLICY,
    Controller,
    FixedActor,
    action,
    observe,
)
from research_a.models.rollout import Geometry, advance, heading, unpack
from research_a.models.world_model import WorldModelIO
from research_a.replay.buffer import ReplayBuffer
from scripts.collect_world_model import ROOT, digest


def load(split, io, device, horizon=4):
    base = ROOT / split
    assert (
        digest(base / "buffer.npz")
        == json.loads((ROOT / "audit.json").read_text())[split]["buffer_sha256"]
    )
    buf = ReplayBuffer.load(base / "buffer.npz")
    names = [e.terrain_id for e in buf.episodes]
    rows = []
    with np.load(base / "quality_masks.npz") as masks:
        for i, ep in enumerate(buf.episodes):
            with np.load(OUT / "anchors" / f"{ep.terrain_id}.npz") as f:
                t = f["step"]
                keep = t + horizon <= len(ep)
                keep[keep] = ~np.lib.stride_tricks.sliding_window_view(
                    masks[ep.terrain_id + "_shared_train"], horizon
                )[t[keep]].any(1)
                ticks = t[keep]
                assert np.all(
                    (ticks % 5 == 0) & (ticks >= 5) & (ticks + horizon <= len(ep))
                )
                rows.append(
                    {
                        "maps": f["maps"][keep],
                        "estimated": f["estimated"][keep],
                        "state": ep.state[ticks],
                        "prev": ep.action[ticks - 1],
                        "step": ticks,
                        "ids": np.full(len(ticks), i),
                    }
                )
    b = {
        k: torch.as_tensor(
            np.concatenate([r[k] for r in rows]),
            device=device,
            dtype=torch.long if k in ("ids", "step") else torch.float32,
        )
        for k in rows[0]
    }
    b["horizon"] = horizon
    b["geo"] = Geometry(io.terrain, names, device)
    return b


def rollout(b, idx, model, ctrl, actor):
    s = unpack(b["state"][idx])
    est = unpack(b["estimated"][idx])
    anchor = est[0], heading(est[1])[:, :2, :2]
    prev = b["prev"][idx]
    step = b["step"][idx]
    geo = b["geo"]
    ids = b["ids"][idx]
    maps = b["maps"][idx]
    failed = torch.zeros_like(step, dtype=torch.bool)
    score = 0
    if "events" in b:
        foot = task.centers(geo, s)
    for j in range(b.get("horizon", 4)):
        obs = ctrl.proprio(est, prev, step + j)
        features = observe(geo, ctrl, est, anchor, maps, j)
        if b.get("proprio", False):
            features.zero_()
        u = action(ctrl, actor, obs, features)
        y = model(geo.features(s, ids, torch.cat([u, prev], 1)))
        nxt = advance(s, y[:, :70])
        if "events" in b:
            newfoot = task.centers(geo, nxt)
            risk = task.costs(b, b["events"][idx, j], foot, newfoot)
            foot = newfoot
            r, failed = task.task_step(s, nxt, failed, risk)
        else:
            r, failed = reward(s, nxt, failed)
        score = score + r
        est = advance(est, y[:, :70])
        s, prev = nxt, u
    return score


def verify(ctrl):
    import onnxruntime as ort

    rng = np.random.default_rng(108)
    ortctrl = ort.InferenceSession(str(POLICY), providers=["CPUExecutionProvider"])
    x = rng.normal(0, 0.5, (24, 103)).astype("f")
    y = np.concatenate(
        [ortctrl.run(["continuous_actions"], {"obs": v[None]})[0] for v in x]
    )
    np.testing.assert_allclose(
        ctrl(torch.from_numpy(x)).numpy(),
        ctrl.neutral.numpy() + 0.5 * y,
        atol=2e-5,
        rtol=0,
    )


@torch.no_grad()
def validate(b, model, ctrl, actor):
    idx = torch.arange(len(b["step"]), device=b["step"].device)
    return (
        torch.cat([rollout(b, i, model, ctrl, actor) for i in idx.split(512)])
        .cpu()
        .numpy()
    )


def focus_mask(train, selective=False):
    directory = ROOT / "touchdown_probe"
    report = json.loads((directory / "report.json").read_text())
    assert report["horizons"]["8"]["passed"] and report["world"] == digest(
        RANK / "frozen_h8.pt"
    )
    events = json.loads((directory / "selection.json").read_text())["events"]
    if selective:
        events = [
            r for r in events if report["horizons"]["8"]["kinds"][r["kind"]]["passed"]
        ]
    targets = {(r["tid"], (r["tick"] + 9) // 10 - 8, r["side"]) for r in events}
    names = train["geo"].names
    keep = torch.tensor(
        [
            [(names[i], t, k) in targets for k in (0, 1)]
            for i, t in zip(train["ids"].tolist(), train["step"].tolist())
        ],
        device=train["step"].device,
    )
    return (keep & (train["events"][:, 7] > 0)).any(1)


def sample_order(mask, ratio):
    device = mask.device
    focus = mask.nonzero().flatten()
    other = (~mask).nonzero().flatten()
    n = round(len(mask) * ratio)
    if not len(focus) or n < len(focus):
        raise ValueError("Invalid target fraction")
    extra = focus[torch.randint(len(focus), (n - len(focus),), device=device)]
    rest = other[torch.randperm(len(other), device=device)[: len(mask) - n]]
    return torch.cat([focus, extra, rest])[torch.randperm(len(mask), device=device)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--v2", action="store_true")
    parser.add_argument(
        "--proprio", action="store_true", help="Train v2 with all terrain inputs masked"
    )
    parser.add_argument("--h8", choices=["edge", "uniform", "selective"])
    parser.add_argument("--replicates", action="store_true")
    args = parser.parse_args()
    if args.replicates and args.h8 != "selective":
        parser.error("use --h8 selective")
    v2 = args.v2 or args.proprio or args.h8
    out = ROOT / "actor_reward_v2" if v2 else OUT
    if args.proprio:
        out = ROOT / "actor_proprio_v2"
    horizon = 8 if args.h8 else 4
    if args.h8:
        if args.proprio:
            parser.error("h8 uses fixed queries")
        out = ROOT / ("actor_h8_" + args.h8)
    out.mkdir(exist_ok=True)
    report = json.loads((ROOT / "gradient_check/report.json").read_text())
    if not report["passed"] or report["sha"] != digest(RANK / "frozen_h8.pt"):
        raise ValueError("Gradient check or model hash mismatch")
    torch.manual_seed(108)
    torch.set_num_threads(4)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    io = WorldModelIO()
    ctrl = Controller(io.terrain.model)
    verify(ctrl)
    ctrl.to(device)
    model = frozen(device)
    actor = FixedActor().to(device)
    train, val = [load(k, io, device, horizon) for k in ("train", "validation")]
    info = {}
    if v2:
        audit = json.loads((ROOT / "audit.json").read_text())
        info["weights"] = task.WEIGHTS
        if args.proprio:
            info["proprio"] = True
            train["proprio"] = val["proprio"] = True
        for key, b in zip(("train", "validation"), (train, val)):
            info[key] = task.build(b, {r["id"]: r for r in audit[key]["records"]})
            print(key, info[key], flush=True)
    if args.h8:
        focus = focus_mask(train, args.h8 == "selective")
        info["focus_count"] = int(focus.sum())
        info["sampling"] = args.h8
        info["focus_fraction"] = (
            0.1 if args.h8 in ("edge", "selective") else float(focus.float().mean())
        )
    if args.replicates:
        from experiments.actor.stability import OUT as study
        from experiments.actor.stability import SEEDS, SHA

        assert digest(study / "108/best.pt") == SHA
        assert (
            json.loads((study / "108/training.json").read_text())["task_reward"] == info
        )
        for seed in SEEDS[1:]:
            dest = study / str(seed)
            dest.mkdir(exist_ok=True)
            if (dest / "training.json").exists():
                assert (
                    digest(dest / "best.pt")
                    == json.loads((dest / "training.json").read_text())["sha256"]
                )
                continue
            torch.manual_seed(seed)
            # Match the original RNG consumption before Actor initialization.
            ref = Controller(io.terrain.model).to(device)
            world = frozen(device)
            replica = FixedActor().to(device)
            optimize(
                train,
                val,
                world,
                ref,
                replica,
                device,
                report,
                info,
                dest,
                horizon,
                args,
                focus,
                seed,
            )
        return
    optimize(
        train,
        val,
        model,
        ctrl,
        actor,
        device,
        report,
        info,
        out,
        horizon,
        args,
        focus if args.h8 else None,
        108,
    )


def optimize(
    train,
    val,
    model,
    ctrl,
    actor,
    device,
    report,
    info,
    out,
    horizon,
    args,
    focus,
    seed,
):
    opt = torch.optim.AdamW(actor.parameters(), lr=0.0005, weight_decay=0.0001)
    baseline = validate(val, model, ctrl, None)
    np.testing.assert_allclose(validate(val, model, ctrl, actor), baseline, atol=1e-5)
    log = {
        "task_reward": info,
        "seed": seed,
        "steps": horizon,
        "train": len(train["step"]),
        "validation": len(baseline),
        "baseline": float(baseline.mean()),
        "world": report["sha"],
        "policy": digest(POLICY),
        "history": [],
    }
    print(log, flush=True)
    best = -np.inf
    for epoch in range(1, 9):
        actor.train()
        order = (
            sample_order(focus, 0.1)
            if args.h8 in ("edge", "selective")
            else torch.randperm(len(train["step"]), device=device)
        )
        for idx in order.split(512):
            opt.zero_grad(set_to_none=True)
            loss = -rollout(train, idx, model, ctrl, actor).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                actor.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
        actor.eval()
        valret = validate(val, model, ctrl, actor)
        gain = float((valret - baseline).mean())
        row = {
            "epoch": epoch,
            "gain": gain,
            "better": float((valret > baseline).mean()),
        }
        print(row, flush=True)
        log["history"].append(row)
        if gain > best:
            best = gain
            log["best"] = epoch
            torch.save(
                {
                    "actor": actor.state_dict(),
                    "epoch": epoch,
                    "policy": log["policy"],
                    "world": log["world"],
                },
                out / "best.pt",
            )
            np.savez(
                out / "validation.npz",
                base=baseline,
                actor=valret,
                step=val["step"].cpu().numpy(),
                ids=val["ids"].cpu().numpy(),
            )
    assert all(p.grad is None for p in model.parameters())
    assert digest(RANK / "frozen_h8.pt") == log["world"]
    log["sha256"] = digest(out / "best.pt")
    (out / "training.json").write_text(
        json.dumps(log, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
