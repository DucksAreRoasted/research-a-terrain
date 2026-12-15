"""One externally commanded short retreat after a measured blocked stair approach."""

import argparse
import json
from pathlib import Path

import mujoco_warp as mjw
import torch
import train_terrain_wm as t
import warp as wp
from evaluate_btp import load_policy

from research_a.online.foot_loads import FootLoads


class StairContacts(FootLoads):
    def __init__(self, env, atlas):
        super().__init__(env)
        self.level = torch.zeros(env.model.ngeom, device=env.device, dtype=torch.long)
        self.edges = env.qpos.new_zeros(len(atlas.tiles), 9)
        for i, (parts, _) in enumerate(atlas.tiles):
            previous = 0.0
            for j, part in enumerate(parts[2:], 2):
                height = float(part.top[0, 2])
                if height <= previous:
                    break
                self.level[env.model.geom(f"course_{i:02}_{j:04}").id] = j - 1
                self.edges[i, j - 1] = float(part.top[:, 0].min())
                previous = height
        self.wall = env.qpos.new_zeros(env.num_envs, 2, 9)
        self.load = env.qpos.new_zeros(env.num_envs, 10, 9)

    def __call__(self, tick):
        if tick == 0:
            self.wall.zero_()
            self.load.zero_()
        d = self.data
        mjw.contact_force(self.env.sim.wp_model, d, self.wp_ids, True, self.wp_forces)
        a, b = (
            wp.to_torch(d.contact.geom).long().clamp(0, len(self.level) - 1).unbind(1)
        )
        world = wp.to_torch(d.contact.worldid).long().clamp(0, self.env.num_envs - 1)
        first = self.level[a] > 0
        level = torch.where(first, self.level[a], self.level[b])
        foot = self.side[self.geom_body[torch.where(first, b, a)]]
        valid = (
            (self.ids < wp.to_torch(d.nacon)[0])
            & (level > 0)
            & (foot >= 0)
            & (wp.to_torch(d.contact.efc_address)[:, 0] >= 0)
        )
        sign = torch.where(first, 1.0, -1.0)
        normal = wp.to_torch(d.contact.frame).reshape(-1, 3, 3)[:, 0] * sign[:, None]
        force = self.forces[:, :3] * sign[:, None]
        front = valid & (normal[:, 0] < -0.7)
        top = valid & (normal[:, 2] > 0.9)
        self.wall.flatten().scatter_reduce_(
            0,
            world * 18 + foot.clamp_min(0) * 9 + level,
            torch.where(front, -force[:, 0], 0.0),
            reduce="amax",
        )
        self.load.flatten().scatter_add_(
            0,
            (world * 10 + tick) * 9 + level,
            torch.where(top, force[:, 2].clamp_min(0), 0.0),
        )


def pulse(age, forward):
    # Commands start on the tick after the triggering measurement.
    rise = (age / 10).clamp(0, 1)
    brake = ((70 - age) / 10).clamp(0, 1)
    resume = ((age - 95) / 10).clamp(0, 1)
    return torch.where(
        age < 0, forward, forward * (1 - rise + resume) - 0.30 * rise * brake
    )


@torch.no_grad()
def evaluate_retreat(cp, actor, btp, *, autonomous=False, record=None):
    cfg = cp["config"]
    rows = [1, 3, 5, 7, 9]
    atlas = t.TerrainCourse(
        [
            (name, cfg)
            for name, cfg in t.stage_specs("D", "validation", rows)
            if cfg.kind == "stairs"
        ]
    )
    n = 120
    e = t.TerrainG1(n, cfg, atlas, max_steps=1150, seed=111)
    contacts = StairContacts(e, atlas)
    e.contact_observer = contacts
    ids = torch.arange(n, device=e.device)
    trial = ids // len(rows)
    e.qpos[:, 0] += (trial % 8) * 0.045
    e.qpos[:, 3:7] = e.qpos.new_tensor([1.0, 0.0, 0.0, 0.0])
    start = e.qpos.clone()
    forward = 0.36 + 0.09 * (trial // 8).float()
    sensor = t.GpuCourseDepth(
        atlas,
        n,
        e.device,
        replay_capacity=0,
        representation=cfg["representation"],
        forward_stride=cfg["forward_stride"],
        query_layout="tgi",
        fpm_weights=cp["fpm"],
        fpm_online=True,
        btp=btp,
        mark_unknown=True,
    )
    sensor.fpm_active.fill_(cp["fpm_active"])
    history = e.qpos.new_zeros(n, t.HISTORY, t.FRAME)
    lag = torch.arange(t.HISTORY - 1, -1, -1, device=e.device)
    active = ids >= 0
    zeros = torch.zeros_like(ids)
    trigger = zeros - 1
    ended = zeros - 1
    level = zeros.clone()
    foot = zeros.clone()
    last_hit = zeros - 100
    last_contact = zeros - 100
    hit_count = zeros.clone()
    retry = zeros.clone()
    supported = zeros.clone()
    calm = zeros.clone()
    first_hit = zeros - 1
    peak = torch.zeros_like(forward)
    target_x = peak.clone()
    onset_x = peak.clone()
    retreat = peak.clone()
    settled = active.clone() & False
    success = settled.clone()
    fell = settled.clone()
    recovered = settled.clone()
    previous = []
    trace = []
    bearing = torch.zeros(n, 9, device=e.device, dtype=torch.long)
    for tick in range(e.max_steps):
        raw = e.state()
        prev = e.joints.from_controls(e.ctrl)
        history = torch.cat(
            (history[:, 1:], t.proprioception(raw, e.joints.default, prev)[:, None]), 1
        )
        age = torch.where(trigger >= 0, tick - trigger, -1)
        cmd = raw.new_zeros(n, 3)
        cmd[:, 0] = forward if autonomous else pulse(age, forward)
        cmd[:, 2] = (
            -1.3 * torch.atan2(t.unpack(raw)[1][:, 1, 0], t.unpack(raw)[1][:, 0, 0])
        ).clamp(-0.6, 0.6)
        scan = sensor.observe(raw, e.steps, e.episode, tick, command=cmd)
        mean = actor.mean(history, e.steps[:, None] >= lag, cmd, scan)
        state, _, failed, done = e.step(actor.transform(mean).clamp(-10, 10))
        if record is not None or autonomous:
            q = state[:, :36].clone()
            q[:, :3] -= e.origins
            feet = (
                wp.to_torch(e.sim.wp_data.xpos)[:, contacts.bodies, 0]
                - e.origins[:, :1]
            )
            trace.append(
                torch.cat(
                    (
                        q,
                        cmd,
                        e.loads.mean(1),
                        contacts.load.mean(1),
                        contacts.wall.flatten(1).amax(1, keepdim=True),
                        feet,
                    ),
                    1,
                )
            )
        pos = state[:, 0] - e.origins[:, 0]
        previous.append(pos)
        force, idx = contacts.wall.flatten(1).max(1)
        hit = active & (trigger < 0) & (force >= 35)
        first_hit = torch.where(hit & (first_hit < 0), tick, first_hit)
        same = (level == idx % 9) & (tick - last_hit <= 12)
        hit_count = torch.where(hit, torch.where(same, hit_count + 1, 1), hit_count)
        peak = torch.where(
            hit, torch.where(same, torch.maximum(peak, force), force), peak
        )
        level = torch.where(hit, idx % 9, level)
        foot = torch.where(hit, idx // 9, foot)
        last_hit = torch.where(hit, tick, last_hit)
        load = contacts.load.mean(1)
        bearing = torch.where(load >= 100, bearing + 1, 0)
        loaded = bearing[ids, level] >= 5
        edge = contacts.edges[e.tile, level]
        stalled = pos - previous[max(tick - 10, 0)] < 0.04
        blocked = (
            (tick - last_hit <= 10)
            & (hit_count >= 2)
            & stalled
            & ~loaded
            & (pos < edge + 0.02)
        )
        fire = active & ~failed & ~done & (trigger < 0) & blocked
        trigger = torch.where(fire, tick, trigger)
        onset_x = torch.where(fire, pos, onset_x)
        target_x = torch.where(fire, edge, target_x)
        retreat = torch.where(active & (age == 70), onset_x - pos, retreat)
        stable = (
            (state[:, 36:38].norm(dim=1) < 0.18)
            & (t.unpack(state)[1][:, 2, 2] > 0.92)
            & (e.loads.mean(1).sum(1) > 100)
        )
        calm += (active & stable & (age > 70) & (age <= 95)).long()
        last_contact = torch.where(
            (contacts.wall.flatten(1).amax(1) >= 35), tick, last_contact
        )
        settled |= (
            active
            & ~failed
            & (age == 95)
            & (calm >= 15)
            & (retreat >= 0.10)
            & (onset_x - pos >= 0.10)
            & (tick - last_contact >= 5)
        )
        supported = torch.where(active & (age > 95) & loaded, supported + 1, 0)
        retry = torch.where(
            active & settled & (age > 95) & (age <= 295) & (supported > 0), 1, retry
        )
        success |= (
            active
            & settled
            & ~failed
            & (age > 95)
            & (age <= 295)
            & (retry > 0)
            & (pos >= target_x + 0.1)
        )
        recovered |= active & (age == 295) & success & ~failed
        fell |= active & e.fallen
        finish = active & (failed | done | (age >= 295) | ((trigger < 0) & (pos > 5.6)))
        ended = torch.where(finish, tick, ended)
        active &= ~finish
        e.qpos.copy_(torch.where(active[:, None], e.qpos, start))
        e.qvel.mul_(active[:, None])
        e.ctrl.copy_(
            torch.where(active[:, None], e.ctrl, e.joints.controls(e.joints.default))
        )
        if not active.any():
            break
    outcomes = []
    for i in range(n):
        fired = bool(trigger[i] >= 0)
        outcomes.append(
            {
                "row": rows[i % 5],
                "trial": i // 5,
                "forward": float(forward[i]),
                "contact": int(first_hit[i]),
                "trigger": int(trigger[i]),
                "level": int(level[i]) if fired else None,
                "foot": ("left", "right")[int(foot[i])] if fired else None,
                "edge_x": float(target_x[i]),
                "peak_n": float(peak[i]),
                "retreat_m": float(retreat[i])
                if fired and ended[i] - trigger[i] >= 70
                else None,
                "stable": bool(settled[i]),
                "retry_support": bool(retry[i]),
                "retry_cross": bool(success[i]),
                "recovered": bool(recovered[i]),
                "fell": bool(fell[i]),
                "end": int(ended[i]),
            }
        )
    summary = {
        "n": n,
        "contact": int((first_hit >= 0).sum()),
        "trigger": int((trigger >= 0).sum()),
        "backed_up": int((retreat >= 0.10).sum()),
        "stable": int(settled.sum()),
        "retry_support": int(retry.sum()),
        "retry_cross": int(success.sum()),
        "recovered": int(recovered.sum()),
    }
    if trace:
        import numpy as np

        from research_a.online.terrain_course import ET, append_patches, new_scene

        data = torch.stack(trace).cpu().numpy()
        if autonomous:
            summary = score_unprompted(data, outcomes)
        if record is not None:
            xml = []
            for i, (parts, _) in enumerate(atlas.tiles):
                scene = new_scene("stairs")
                append_patches(scene, parts, np.zeros(3), f"course_{i:02d}")
                xml.append(ET.tostring(scene, encoding="unicode"))
            np.savez_compressed(
                record,
                trace=data,
                xml=xml,
                joints=[e.model.joint(j).name for j in range(e.model.njnt)],
                outcomes=json.dumps(outcomes),
                autonomous=autonomous,
                step=cp["round"],
            )
    return {"summary": summary, "outcomes": outcomes}


def score_unprompted(data, outcomes):
    import numpy as np

    for i, r in enumerate(outcomes):
        for key in ("stable", "retry_support", "retry_cross", "recovered", "retreat_m"):
            del r[key]
        if r["trigger"] < 0:
            continue
        t = r["trigger"]
        x = data[t : r["end"] + 1, i]
        assert (x[:, 36] > 0).all()
        # Require a backward foot placement under load, not just COM recoil.
        displacement = x[0, 0] - x[:, 0]
        n = min(len(x), 96)
        r["max_back_m"] = float(displacement[:n].max())
        r["short_retreat"] = False
        r["recross"] = False
        for k in range(10, n):
            if displacement[k] < 0.10 or displacement[k - 5 : k + 1].min() < 0.075:
                continue
            recent = x[: k + 1]
            step = False
            for leg in range(2):
                free = np.flatnonzero(recent[:, 39 + leg] < 20)
                if len(free):
                    support = recent[free[0] + 1 :]
                    step |= bool(
                        (
                            (support[:, 39 + leg] > 100)
                            & (support[:, 51 + leg] < x[0, 51 + leg] - 0.06)
                        ).any()
                    )
            if not step or 1 - 2 * (x[k, 4:6] ** 2).sum() < 0.92:
                continue
            r["short_retreat"] = True
            r["back_tick"] = t + k
            bearing = x[k:, 41 + r["level"]] >= 100
            if len(bearing) >= 5:
                supported = np.convolve(bearing.astype(int), np.ones(5), "valid") >= 5
                r["recross"] = bool(
                    (
                        np.maximum.accumulate(supported)
                        & (x[k + 4 :, 0] >= r["edge_x"] + 0.10)
                    ).any()
                )
            break
    return {
        "n": len(outcomes),
        "contact": sum(r["contact"] >= 0 for r in outcomes),
        "blocked": sum(r["trigger"] >= 0 for r in outcomes),
        "retreat": sum(r.get("short_retreat", False) for r in outcomes),
        "recross": sum(r.get("recross", False) for r in outcomes),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--autonomous", action="store_true")
    p.add_argument("--record", type=Path)
    args = p.parse_args()
    cp = torch.load(args.weights, map_location="cpu", weights_only=True)
    result = evaluate_retreat(
        cp, *load_policy(cp, "cuda"), autonomous=args.autonomous, record=args.record
    )
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False))
    print(result["summary"])


if __name__ == "__main__":
    main()
