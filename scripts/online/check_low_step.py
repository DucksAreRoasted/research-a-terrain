"""Paired action branches across one low step. Run physics and model separately."""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
import torch

from research_a.models.rollout import unpack
from research_a.online.actions import JointTargets
from research_a.online.collector import proprioception
from research_a.online.env import flat_model
from research_a.online.low_step import LowStep, StepActor, StepGeometry
from research_a.online.replay import FRAME, HISTORY
from research_a.robots.g1 import CONTROL_DECIMATION

HORIZON = 24
VARIANTS = 48


def state(data):
    return np.concatenate((data.qpos, data.qvel)).astype(np.float32)


@torch.no_grad()
def flat_reference(actor, geometry, model, joints, seed):
    rng = np.random.default_rng(seed)
    data = mujoco.MjData(model)
    data.qpos[:] = model.key("init_state").qpos
    data.qpos[2] = 0.78
    data.qpos[7:] = joints.default.numpy()
    data.qvel[:2] = rng.normal(0, 0.015, 2)
    data.ctrl[:] = joints.controls(joints.default)
    mujoco.mj_forward(model, data)
    history = torch.zeros(1, HISTORY, FRAME)
    command = torch.tensor([[0.5, 0.0, 0.0]])
    snapshots = []
    lag = torch.arange(HISTORY - 1, -1, -1)
    for i in range(240):
        raw = torch.from_numpy(state(data))[None]
        prev = joints.from_controls(torch.from_numpy(data.ctrl.astype(np.float32)))[
            None
        ]
        history = torch.cat(
            (history[:, 1:], proprioception(raw, joints.default, prev)[:, None]), 1
        )
        action = actor.mean(
            history, (lag <= i)[None], command, geometry.observations(unpack(raw))
        )
        target = joints.targets(actor.transform(action))[0]
        snapshots.append(
            (
                raw[0].numpy(),
                data.qacc_warmstart.copy(),
                prev[0].numpy(),
                history[0].clone(),
            )
        )
        data.ctrl[:] = joints.controls(target)
        mujoco.mj_step(model, data, nstep=CONTROL_DECIMATION)
    return snapshots


class Physics:
    def __init__(self, model, terrain, joints, geometry):
        self.model = model
        self.terrain = terrain
        self.joints = joints
        self.geometry = geometry
        self.data = mujoco.MjData(model)
        self.step_id = model.geom("low_step").id
        self.ground_id = model.geom("ground").id
        self.feet = [model.body(f"{s}_ankle_roll_link").id for s in ("left", "right")]
        self.foot_ids = {
            i: self.feet.index(b)
            for i, b in enumerate(model.geom_bodyid)
            if b in self.feet
        }
        self.to_ctrl = joints.ctrl_from_joint.numpy()

    def run(self, initial, warm, prev, controls):
        data, model = self.data, self.model
        mujoco.mj_resetData(model, data)
        data.qpos[:] = initial[:36]
        data.qvel[:] = initial[36:]
        data.ctrl[:] = prev[self.to_ctrl]
        mujoco.mj_forward(model, data)
        data.qacc_warmstart[:] = warm
        states, events, forces, fallen = [state(data)], [], [], []
        for target in controls:
            data.ctrl[:] = target[self.to_ctrl]
            force = np.zeros((2, 3), np.float32)
            front = np.zeros(2, np.float32)
            top = np.zeros(2, np.float32)
            fail = False
            for _ in range(CONTROL_DECIMATION):
                mujoco.mj_step(model, data)
                for i, contact in enumerate(data.contact):
                    if contact.efc_address < 0:
                        continue
                    a, b = contact.geom
                    if a in (self.ground_id, self.step_id) and b in self.foot_ids:
                        surface, foot, sign = a, self.foot_ids[b], 1
                    elif b in (self.ground_id, self.step_id) and a in self.foot_ids:
                        surface, foot, sign = b, self.foot_ids[a], -1
                    else:
                        continue
                    wrench = np.zeros(6)
                    mujoco.mj_contactForce(model, data, i, wrench)
                    normal = sign * contact.frame.reshape(3, 3)[0]
                    xyz = sign * (contact.frame.reshape(3, 3).T @ wrench[:3])
                    force[foot] += xyz / CONTROL_DECIMATION
                    if surface == self.step_id:
                        if (
                            normal[0] < -0.45
                            and abs(contact.pos[0] - self.terrain.front) < 0.03
                        ):
                            front[foot] = max(front[foot], wrench[0])
                        if normal[2] > 0.65:
                            top[foot] += max(0.0, xyz[2]) / CONTROL_DECIMATION
                fail |= bool(
                    data.qpos[2] < 0.5 or 1 - 2 * np.square(data.qpos[4:6]).sum() < 0.65
                )
            states.append(state(data))
            events.append(np.stack((front, top)))
            forces.append(force)
            fallen.append(fail)
        return (
            np.asarray(states),
            np.asarray(events),
            np.asarray(forces),
            np.asarray(fallen),
        )


@torch.no_grad()
def candidates(ref, actor, phy, rng):
    states = torch.from_numpy(np.asarray([s[0] for s in ref]))
    foot, _ = phy.geometry.feet(unpack(states))
    foot = foot.numpy()
    idxs = []
    for i in range(55, len(ref) - HORIZON):
        f = int(foot[i, 1, 2] > foot[i, 0, 2])
        if 0.014 < foot[i, f, 2] < 0.095 and foot[i + 3, f, 0] - foot[i, f, 0] > 0.017:
            idxs.append((i, f))
    if not idxs:
        raise RuntimeError("No established swing phase in the flat reference")
    for k in rng.choice(len(idxs), min(len(idxs), 18), replace=False):
        phase, swing = idxs[k]
        initial, warm, prev, hist = ref[phase]
        initial = initial.copy()
        target_x = phy.terrain.front - rng.uniform(0.12, 0.23)
        shift = target_x - foot[phase, swing, 0]
        initial[0] += shift
        nominal = states[phase : phase + HORIZON].clone()
        nominal[:, 0] += shift
        history = torch.stack([item[3] for item in ref[phase : phase + HORIZON]])
        mask = torch.ones(HORIZON, HISTORY, dtype=torch.bool)
        command = torch.tensor([[0.5, 0.0, 0.0]]).expand(HORIZON, -1)
        observation = phy.geometry.observations(unpack(nominal))
        base_controls = phy.joints.targets(
            actor.transform(
                actor.mean(
                    history,
                    mask,
                    command,
                    observation,
                )
            )
        ).numpy()
        gain = np.sin(np.pi * np.minimum(np.arange(HORIZON) / 23, 1))
        traces = []
        for branch in range(VARIANTS):
            controls = base_controls.copy()
            if branch:
                perturb = rng.uniform([-0.7, -0.8, -0.45], [0.6, 1.1, 0.6])
                cols = swing * 6 + np.array([0, 3, 4])
                controls[:, cols] += (gain[:, None] * perturb).astype(np.float32)
            controls = np.clip(
                controls, phy.joints.lower.numpy(), phy.joints.upper.numpy()
            )
            st, event, force, fell = phy.run(initial, warm, prev, controls)
            traces.append((st, event, force, fell, controls))
        yield phase, swing, prev, hist, traces


def candidate_kind(geo, states, events, falls, swing):
    # Focus on the selected swing foot's first upward transition, before the
    # trailing foot reaches the step. Require two loaded control frames.
    front = np.flatnonzero(events[:, 0, swing] >= 25)
    loaded = events[:, 1, swing] >= 35
    landing = np.flatnonzero(loaded)
    if front.size and (landing.size < 2 or front[0] <= landing[0]):
        return "riser_collision"
    if falls.any() or landing.size < 2:
        return None
    state = unpack(torch.from_numpy(states[1:]))
    foot, orient = geo.feet(state)
    coverage = (
        geo.terrain.top(geo.sole_points(foot, orient)[..., :2]).float().mean(2).numpy()
    )
    support = coverage[landing[0], swing]
    if 0.12 <= support < 0.75:
        return "edge_landing"
    if support >= 0.75:
        return "clean_crossing"
    return None


def collect(checkpoint, terrain, seeds, dest):
    config = checkpoint["config"]
    flat = flat_model()
    model = flat_model(terrain=terrain)
    joints = JointTargets(model, "cpu", tgi_pose=True)
    joints.linear_actions = True
    geo = StepGeometry(model, "cpu", terrain)
    actor = StepActor(config)
    restored = actor.load_state_dict(checkpoint["policy"]["ema"], strict=False)
    if restored.unexpected_keys or set(restored.missing_keys) != {
        "terrain_residual.weight",
        "terrain_residual.bias",
    }:
        raise ValueError("Expected an E6 five-frame Actor checkpoint")
    physics = Physics(model, terrain, joints, geo)
    rows, phases, kinds = [], [], []
    for seed in seeds:
        reference = flat_reference(actor, geo, flat, joints, seed)
        rng = np.random.default_rng(seed + 511)
        triplets = 0
        summary = {}
        for phase, swing, prev, hist, traces in candidates(
            reference, actor, physics, rng
        ):
            labels = [
                candidate_kind(geo, st, ev, fl, swing) for st, ev, _, fl, _ in traces
            ]
            for label in labels:
                summary[label or "other"] = summary.get(label or "other", 0) + 1
            matched = all(
                label in labels
                for label in ("riser_collision", "clean_crossing", "edge_landing")
            )
            triplets += matched
            phases.append((seed, phase, swing, matched))
            kinds.extend(labels)
            rows.append((prev, hist, traces))
        print(
            json.dumps(
                {"seed": seed, "label_counts": summary, "matched_triplets": triplets}
            ),
            flush=True,
        )
    n = len(rows)
    fields = {
        key: np.reshape(
            np.stack([item[i] for _, _, traces in rows for item in traces]),
            (n, VARIANTS, *rows[0][2][0][i].shape),
        )
        for i, key in enumerate(("state", "events", "force", "falls", "target"))
    }
    np.savez_compressed(
        dest,
        **fields,
        previous=np.stack([x[0] for x in rows]),
        history=np.stack([x[1].numpy() for x in rows]),
        phases=phases,
        kinds=np.asarray([k or "" for k in kinds]).reshape(n, VARIANTS),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument(
        "--seed",
        type=int,
        nargs="+",
        default=[108, 129, 173, 257, 811, 1319, 1987, 2671],
    )
    args = p.parse_args()
    torch.set_num_threads(2)
    ck = torch.load(args.checkpoint, map_location="cpu", mmap=True, weights_only=True)
    collect(ck, LowStep(), args.seed, args.output)


if __name__ == "__main__":
    main()
