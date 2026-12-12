"""Paired real MuJoCo courses with identical approaches and a controlled terrain change."""

import argparse
import hashlib
import math
from pathlib import Path

import torch
from audit_paired_returns import average, save

from research_a.models.rollout import unpack
from research_a.online.collector import proprioception
from research_a.online.gpu_course_depth import GpuCourseDepth
from research_a.online.low_step import StepActor
from research_a.online.terrain_course import TerrainCourse, TerrainG1, course_specs
from research_a.simulation.sensors import MOUNT
from research_a.terrains.geometry import slab

FRONT = 2.0


def courses():
    # Adjacent tiles have identical x coordinates. First member is flat.
    atlas = TerrainCourse(list(course_specs("validation", [2, 6]))[:8])
    labels = ["flat", "step", "gap_short", "gap_long"]
    widths = [0.0, 0.0, 0.12, 0.22]
    for i in range(8):
        floor = atlas.tiles[i][0][-1]
        front = slab(0.0, FRONT, 0.0, 8.0)
        width = widths[i // 2] if i % 2 else 0.0
        height = 0.12 if i == 3 else 0.0
        atlas.tiles[i][0][:] = [
            front,
            slab(FRONT + width, 8.0, 0.0, 8.0, height),
            floor,
        ]
    return atlas, labels, widths


@torch.no_grad()
def trial(cp, env, actor, mode, steps, seed, labels, widths, pitch_offset=0.0):
    n = env.num_envs
    device = env.device
    env.reset()
    gen = torch.Generator(device=device).manual_seed(seed)
    noise = torch.rand(n // 2, 2, device=device, generator=gen).repeat_interleave(2, 0)
    env.qpos[:, 0] = env.origins[:, 0] + 0.65 + 0.4 * noise[:, 0]
    env.qpos[:, 1] = env.origins[:, 1] + 3.9 + 0.2 * noise[:, 1]
    env.qvel.zero_()
    cfg = cp["config"]
    cmd = env.qpos.new_tensor([0.45, 0.0, 0.0]).expand(n, -1)
    sensor = GpuCourseDepth(
        env.atlas,
        n,
        device,
        replay_capacity=0,
        query_layout="tgi",
        fpm_online=True,
        fpm_weights=cp["fpm"],
        command=lambda state: cmd,
        mark_unknown=cfg.get("scan_source") == "pstm",
    )
    sensor.fpm_active.fill_(cp["fpm_round"] > cp["run"].get("fpm_bootstrap", 1500))
    geo = env.feedback_reward.geo
    history = cmd.new_zeros(n, 5, 96)
    mask = torch.zeros(n, 5, dtype=torch.bool, device=device)
    before = torch.ones(n, 2, dtype=torch.bool, device=device)
    live = torch.ones(n, dtype=torch.bool, device=device)
    crossed = torch.zeros(n, dtype=torch.long, device=device)
    passed = torch.zeros_like(live)
    fell = torch.zeros_like(live)
    pre = torch.ones_like(live)
    records = []
    end = FRONT + cmd.new_tensor(widths)[env.tile // 2]
    angle = math.radians(pitch_offset)
    c, s = math.cos(angle), math.sin(angle)
    tilt = cmd.new_tensor([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    mount = cmd.new_tensor(MOUNT)
    for t in range(steps):
        raw = env.state()
        state = unpack(raw)
        previous = env.joints.from_controls(env.ctrl)
        frame = proprioception(raw, env.joints.default, previous)
        history = torch.cat((history[:, 1:], frame[:, None]), 1)
        mask = torch.cat((mask[:, 1:], torch.ones_like(mask[:, :1])), 1)
        info = {}
        pose = None
        if pitch_offset:
            # Rotate around the optical centre. Rendering and free-space checks
            # use this same frame, while the actor queries the real body pose.
            rotation = state[1] @ tilt
            position = state[0] + (state[1] - rotation) @ mount
            pose = position, rotation
        scan = sensor.observe(raw, env.steps, env.episode, t, details=info, capture_pose=pose)
        known = info["z"].isfinite()
        qx = info["xy"][..., 0] - env.origins[:, 0, None]
        relevant = (qx >= FRONT) & (
            qx <= torch.maximum(end[:, None], end.new_tensor(FRONT + 0.12))
        )
        feet, orient = geo.feet(state)
        points = geo.sole_points(feet, orient)
        tip = points[..., 0].amax((1, 2)) - env.origins[:, 0]
        pre &= live & (tip < FRONT - 0.02)
        if mode in ("fill", "truth"):
            sensor.truth_map = env.feedback_reward
            oracle = sensor.features(state, None, cmd)[0].reshape(n, 2, 51)
            sensor.truth_map = None
            if mode == "truth":
                scan = oracle.flatten(1)
            else:
                view = scan.reshape(n, 2, 51)
                view[..., 2:] = torch.where(
                    known.reshape(n, 2, 49), view[..., 2:], oracle[..., 2:]
                )
        action = actor.transform(actor.mean(history, mask, cmd, scan)).clamp(-10, 10)
        target = env.joints.targets(action)
        following, _, fall, timeout = env.step(action)
        contact = env.foot_forces[:, -1].norm(dim=-1) > 10
        foot, _ = geo.feet(unpack(following))
        local = foot - env.origins[:, None]
        land = contact & ~before & live[:, None] & (local[..., 0] > FRONT - 0.24)
        loaded = env.foot_forces.mean(1)[..., 2].abs() > 10
        before = contact
        x = following[:, 0] - env.origins[:, 0]
        fell |= live & fall
        live &= ~(fall | timeout)
        crossed = torch.where(live & (x > end + 0.45), crossed + 1, 0)
        passed |= crossed >= 20
        records.append(
            dict(
                pre=pre.clone(),
                near=tip > FRONT - 0.55,
                # Lowest sole point of the higher foot, above the shared flat approach.
                lift=points[..., 2].amin(-1).amax(-1),
                target=target,
                land=land,
                loaded_land=land & loaded,
                beyond_land=land & loaded & (local[..., 0] >= end[:, None]),
                support=geo.support_fraction(unpack(following)),
                xy=local[..., :2],
                relevant=relevant.sum(1),
                known=(relevant & known).sum(1),
                x=x,
                live=live.clone(),
                knee=following[:, [10, 16]],
                contact=contact,
            )
        )
        # Finished rows are masked forever. Reset their simulator state to avoid
        # integrating a fallen robot outside the finite course.
        ids = (fall | timeout).nonzero().flatten()
        if len(ids):
            env.reset(ids)
    r = {k: torch.stack([s[k] for s in records], 1) for k in records[0]}
    result = {}
    for j, label in enumerate(labels):
        i = (env.tile == 2 * j).nonzero().flatten()
        other = i + 1
        comparable = r["pre"][i] & r["pre"][other] & r["near"][i] & r["near"][other]
        delta = (r["target"][i] - r["target"][other]).square().mean(-1).sqrt()
        # Compare the first loaded landing near the front on the same foot.
        first = torch.where(
            r["land"], torch.arange(steps, device=device)[None, :, None], steps
        ).amin(1)
        leg = first[i].argmin(1)
        a, b = first[i, leg], first[other, leg]
        both = (a < steps) & (b < steps)
        xy = (
            r["xy"][i, a.clamp_max(steps - 1), leg]
            - r["xy"][other, b.clamp_max(steps - 1), leg]
        )
        total = int(r["relevant"][other][comparable].sum())
        visible = int(r["known"][other][comparable].sum())
        load = r["contact"][other] & r["live"][other, :, None]
        reached = comparable.any(1)
        def peak(rows):
            return r["lift"][rows].masked_fill(~comparable, -torch.inf).amax(1)

        flat_peak, obstacle_peak = peak(i), peak(other)
        flat_lift, obstacle_lift = flat_peak[reached], obstacle_peak[reached]
        # Keep missing landings explicit so a policy that falls earlier cannot
        # gain credit by removing difficult landings from the denominator.
        def first_support(field):
            landings = r[field][other].flatten(1)
            index = landings.long().argmax(1, keepdim=True)
            support = r["support"][other].flatten(1).gather(1, index).squeeze(1)
            return [
                value if present else None
                for value, present in zip(support.tolist(), landings.any(1).tolist(), strict=True)
            ]

        support = first_support("loaded_land")
        result[label] = dict(
            loaded_landings=sum(x is not None for x in support),
            supported_landings=sum(x is not None and x >= 0.75 for x in support),
            first_support_rows=support,
            beyond_support_rows=first_support("beyond_land"),
            pre_clearance_delta_rows=[
                value if present else None
                for value, present in zip((obstacle_peak-flat_peak).tolist(), reached.tolist(), strict=True)
            ],
            paired_approaches=int(reached.sum()),
            peak_pre_clearance_m=average(obstacle_lift),
            paired_pre_clearance_delta_m=average(obstacle_lift-flat_lift),
            n=len(i),
            passes=int(passed[other].sum()),
            flat_passes=int(passed[i].sum()),
            failures=int(fell[other].sum()),
            pre_decisions=int(comparable.sum()),
            relevant_cells=total,
            visible_fraction=visible / total if total else None,
            pre_action_rms_rad=average(delta[comparable]),
            matched_landings=int(both.sum()),
            landing_delta_m=average(xy.norm(dim=1)[both]),
            loaded_knee_rad=average(r["knee"][other][load]),
            pass_rows=passed[other].int().tolist(),
        )
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--repeats", type=int, default=12)
    p.add_argument("--steps", type=int, default=320)
    p.add_argument("--seed", type=int, default=1209)
    p.add_argument("--pitch-sweep", action="store_true", help="Compare fixed 37, 47 and 57 degree downward camera angles")
    args = p.parse_args()
    cp = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    torch.manual_seed(args.seed)
    atlas, labels, widths = courses()
    env = TerrainG1(
        8 * args.repeats,
        dict(cp["config"], tgi_recipe=False),
        atlas,
        max_steps=args.steps + 1,
        seed=args.seed,
    )
    actor = StepActor(cp["config"]).cuda().eval()
    actor.load_state_dict(cp["ema"])
    result = dict(
        seed=args.seed,
        steps=args.steps,
        sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        course=atlas.replay_geometry(),
        checkpoint=args.checkpoint.name,
    )
    modes = {"pstm": 0, "fill": 0, "truth": 0}
    if args.pitch_sweep:
        modes = {"pstm": 0, "pitch_37": -10, "pitch_57": 10}
        result["downward_degrees"] = {key: 47 + offset for key, offset in modes.items()}
    for mode, offset in modes.items():
        result[mode] = trial(
            cp, env, actor, mode, args.steps, args.seed, labels, widths, offset
        )
        save(args.output, result)
        print(mode, [result[mode][k]["passes"] for k in labels], flush=True)


if __name__ == "__main__":
    main()
