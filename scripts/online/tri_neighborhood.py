"""P3: identical physical forks across nearby obstacle geometries, including unseen combinations."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import warp as wp

from research_a.models.rollout import unpack
from research_a.online.collector import proprioception
from research_a.online.dynamics import new_model
from research_a.online.replay import FRAME, HISTORY
from research_a.online.terrain_course import TerrainCourse, stage_specs
from research_a.terrains.geometry import slab
from scripts.online.tri_factor import SHA, course_environment, load
from scripts.online.tri_probe import PULSES, H, act, forecast, offsets

FORK = 165
# x, top, lateral center offset, width. Zero width denotes an ascending step.
ANCHORS = {
    "dev": [
        (1.875, 0.11, 0, 0),
        (1.915, 0.15, 0, 0),
        (1.875, 0.13, -0.075, 0.40),
        (1.895, 0.15, 0.085, 0.40),
        (1.915, 0.12, 0, 0.34),
        (1.885, 0.16, 0, 0.46),
    ],
    "test": [
        (1.905, 0.13, 0, 0),
        (1.885, 0.17, 0, 0),
        (1.905, 0.145, -0.095, 0.38),
        (1.865, 0.125, 0.055, 0.36),
        (1.925, 0.155, 0, 0.42),
        (1.895, 0.105, -0.025, 0.32),
    ],
}
# Front and back move together, narrowing moves each side inward.
EDITS = {
    "center": (0, 0, 0, 0),
    "near": (-0.02, 0, 0, 0),
    "far": (0.02, 0, 0, 0),
    "up": (0, 0.02, 0, 0),
    "down": (0, -0.02, 0, 0),
    "left": (0, 0, 0.02, 0),
    "right": (0, 0, -0.02, 0),
    "narrow": (0, 0, 0, -0.04),
    "hidden_a": (-0.015, 0.015, 0.015, -0.02),
    "hidden_b": (0.015, -0.015, -0.015, -0.02),
}


def parameters(split, edit):
    dx, dh, dy, dw = EDITS[edit] if isinstance(edit, str) else edit
    return [
        (x + dx, h + dh, y + dy if w else 0, w + dw if w else 0)
        for x, h, y, w in (ANCHORS[split] if isinstance(split, str) else split)
    ]


def scene(split, edit):
    specs = {
        cfg.kind: cfg for _, cfg in stage_specs("D", "validation", [5], box_layout="v2")
    }
    params = parameters(split, edit)
    atlas = TerrainCourse(
        [
            (f"{split}_{i}", specs["random_boxes" if w else "stairs"])
            for i, (_, _, _, w) in enumerate(params)
        ],
        pit_floor=True,
    )
    for i, (x, h, y, w) in enumerate(params):
        parts, spawn = atlas.tiles[i]
        feature = (
            slab(x, x + 0.40, 4 + y - w / 2, 4 + y + w / 2, h)
            if w
            else slab(x, 8.0, 0.0, 8.0, h)
        )
        atlas.tiles[i] = ([slab(0.0, 8.0, 0.0, 8.0), feature, parts[-1]], spawn)
    return atlas


def validate(e, geo, params):
    # Collision boxes and both discrete fields independently queried at interior points.
    for i, (x, h, y, w) in enumerate(params):
        geom = e.model.geom(f"course_{i:02d}_0001")
        lo, hi = geom.pos - geom.size, geom.pos + geom.size
        o = e.atlas.origins[i]
        np.testing.assert_allclose([lo[0] - o[0], hi[2]], [x, h], atol=3e-6)
        if w:
            np.testing.assert_allclose(
                [lo[1] - o[1], hi[1] - o[1]], [4 + y - w / 2, 4 + y + w / 2], atol=3e-6
            )
    xy = (
        e.qpos.new_tensor([[x + 0.12, 4 + y] for x, h, y, w in params])
        + e.qpos.new_tensor(e.atlas.origins)[:, :2]
    )
    target = xy.new_tensor([p[1] for p in params])
    for func in (geo.wm_map.query, e.feedback_reward.nearest_height):
        torch.testing.assert_close(func(xy), target, atol=2e-5, rtol=0)
        torch.testing.assert_close(
            func(xy - xy.new_tensor([0.24, 0.0])),
            torch.zeros_like(target),
            atol=2e-5,
            rtol=0,
        )


def prefix(cp, actor, split, n, seed):
    e, geo, sensor = course_environment(cp, scene(split, "center"), n, seed, False)
    r = n // 6
    e.qpos[:, 0] += torch.linspace(-0.05, 0.05, r, device=e.device).repeat_interleave(6)
    e.qpos[:, 1] += (
        torch.linspace(-0.045, 0.045, r, device=e.device)
        .roll(r // 3)
        .repeat_interleave(6)
    )
    hist = e.qpos.new_zeros(n, HISTORY, FRAME)
    lag = torch.arange(HISTORY - 1, -1, -1, device=e.device)
    photos = []
    live = torch.ones_like(e.steps, dtype=torch.bool)
    max_x = e.qpos.new_zeros(n)
    for tick in range(FORK + 1):
        raw = e.state()
        st = unpack(raw)
        motion = e.feedback_reward.foot_motion(st)
        points = motion[0].unsqueeze(-2) + e.feedback_reward.volume @ motion[1].mT
        max_x = torch.maximum(max_x, points[..., 0].amax((-1, -2)) - e.origins[:, 0])
        prev = e.joints.from_controls(e.ctrl)
        hist = torch.cat(
            (hist[:, 1:], proprioception(raw, e.joints.default, prev)[:, None]), 1
        )
        scan = sensor.observe(raw, e.steps, e.episode, tick)
        if tick >= FORK - 70 and tick % 5 == 0:
            photos.append(raw)
        u = act(actor, hist, e.steps[:, None] >= lag, geo.command(st), scan)
        if tick == FORK:
            break
        _, _, failed, done = e.step(u)
        live &= ~(failed | done)
    clearance = (
        max_x.new_tensor(
            [p[0] - 0.02 for p in (ANCHORS[split] if isinstance(split, str) else split)]
        ).repeat(r)
        - max_x
    )
    return {
        "photos": torch.stack(photos),
        "history": hist,
        "prev": prev,
        "warm": wp.to_torch(e.sim.wp_data.qacc_warmstart).clone(),
        "scan": scan,
        "target": e.joints.targets(u),
        "clearance": clearance,
        "keep": live & (clearance > 0.01),
    }


def simulate(
    cp,
    actor,
    wm,
    split,
    edit,
    src,
    seed,
    *,
    prediction_only=False,
    observer=None,
    followup=None,
    predictor=forecast,
):
    n = len(src["keep"])
    m = n * len(PULSES)
    e, geo, sensor = course_environment(cp, scene(split, edit), m, seed, True)
    validate(e, geo, parameters(split, edit))

    def expand(a):
        return a.repeat(len(PULSES), *([1] * (a.ndim - 1)))

    state = expand(src["photos"][-1])
    e.qpos.copy_(state[:, :36])
    e.qvel.copy_(state[:, 36:])
    e.ctrl.copy_(e.joints.controls(expand(src["prev"])))
    wp.to_torch(e.sim.wp_data.qacc_warmstart).copy_(expand(src["warm"]))
    hist = expand(src["history"])
    mask = torch.ones((m, HISTORY), device=e.device, dtype=torch.bool)
    for tick, photo in zip(range(FORK - 70, FORK + 1, 5), src["photos"], strict=True):
        e.steps.fill_(tick)
        scan = sensor.observe(expand(photo), e.steps, e.episode, tick)
    torch.testing.assert_close(scan, expand(scan[:n]), atol=2e-6, rtol=0)
    if edit == "center":
        torch.testing.assert_close(scan, expand(src["scan"]), atol=2e-6, rtol=0)
    pulse = offsets(e.joints, n, e.device)
    pred = predictor(sensor, e, geo, actor, wm, hist, scan, pulse)
    start_scan = scan[:n].clone()
    if edit == "center":
        torch.testing.assert_close(
            pred["wm_target"][0, :n], src["target"], atol=2e-5, rtol=0
        )
    if prediction_only:
        return {k: pred[k].cpu().numpy() for k in ("wm_reward", "wm_failed")}
    if observer is not None:
        observer.attach(e, geo, parameters(split, edit))
    logs = []
    length = (
        96
        if observer is not None
        or edit == "center"
        or (isinstance(edit, str) and edit.startswith("hidden"))
        else H
    )
    if followup is not None:
        if followup < length:
            raise ValueError("Cannot shorten forecast audit")
        length = followup
    for j in range(length):
        raw = e.state()
        prev = e.joints.from_controls(e.ctrl)
        if j:
            hist = torch.cat(
                (hist[:, 1:], proprioception(raw, e.joints.default, prev)[:, None]), 1
            )
            scan = sensor.observe(raw, e.steps, e.episode, FORK + j)
        cmd = geo.command(unpack(raw))
        u = act(actor, hist, mask, cmd, scan)
        if j < H:
            u = (u + pulse[j]).clamp(-10, 10)
        nxt, target, failed, _ = e.step(u)
        if not j:
            torch.testing.assert_close(target, pred["wm_target"][0], atol=2e-5, rtol=0)
        st = unpack(nxt)
        contact = e.foot_forces[:, -1].norm(dim=-1) > 1
        terms = {}
        reward, _ = e.feedback_reward.score(
            st, cmd, contact.float(), target, prev, e.foot_forces.mean(1), terms=terms
        )
        logs.append(
            {
                **(observer.measure(st) if observer is not None else {}),
                "reward": reward,
                "failed": failed,
                "x": nxt[:, 0] - e.origins[:, 0],
                "contact": contact,
                "feet": geo.feet(st)[0] - e.origins[:, None],
                "edge": terms["hiking_edge"],
                "support": terms["support"],
            }
        )
    data = {k: torch.stack([d[k] for d in logs]) for k in logs[0]}
    data.update(pred, scan=start_scan)
    return {k: v.cpu().numpy() for k, v in data.items()}


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--split", choices=ANCHORS, required=True)
    p.add_argument("--repeats", type=int, default=16)
    p.add_argument("--edits", nargs="+", choices=EDITS, default=list(EDITS))
    args = p.parse_args()
    seed = {"dev": 444, "test": 555}[args.split]
    torch.manual_seed(seed)
    cp, actor = load(args.checkpoint)
    wm = new_model("cuda", cp["config"]).eval()
    wm.load_state_dict(cp["model"])
    args.out.mkdir(parents=True, exist_ok=False)
    src = prefix(cp, actor, args.split, 6 * args.repeats, seed)
    np.savez_compressed(
        args.out / "prefix.npz", **{k: v.cpu().numpy() for k, v in src.items()}
    )
    print(
        "eligible",
        src["keep"].view(-1, 6).sum(0).tolist(),
        src["clearance"].min().item(),
        flush=True,
    )
    meta = {
        "sha256": SHA,
        "seed": seed,
        "split": args.split,
        "repeats": args.repeats,
        "fork": FORK,
        "modes": PULSES,
        "geometries": {k: parameters(args.split, k) for k in args.edits},
    }
    (args.out / "protocol.json").write_text(json.dumps(meta, indent=2))
    for edit in args.edits:
        z = simulate(cp, actor, wm, args.split, edit, src, seed)
        np.savez_compressed(args.out / f"{edit}.npz", **z)
        print(
            edit,
            z["failed"].any(0).sum(),
            abs(z["scan"] - src["scan"].cpu().numpy()).max(),
            flush=True,
        )


if __name__ == "__main__":
    main()
