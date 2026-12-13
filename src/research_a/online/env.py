"""Headless flat G1 physics. Explicit reset keeps terminal states available."""

import mujoco
import torch
import warp as wp
from mjlab.asset_zoo.robots.unitree_g1.g1_constants import get_g1_robot_cfg
from mjlab.entity.entity import Entity
from mjlab.sim import MujocoCfg, Simulation, SimulationCfg

from research_a.online.actions import JointTargets
from research_a.robots.g1 import CONTROL_DECIMATION, SIM_DT


def flat_model(*, foot_sensors=False, terrain=None, ground_plane=True):
    spec = Entity(get_g1_robot_cfg()).spec
    if ground_plane:
        spec.worldbody.add_geom(
            name="ground", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05]
        )
    if terrain is not None:
        terrain.add_to(spec)
    if foot_sensors:
        for side in ("left", "right"):
            spec.add_sensor(
                name=f"{side}_ground_force",
                type=mujoco.mjtSensor.mjSENS_CONTACT,
                objtype=mujoco.mjtObj.mjOBJ_BODY,
                objname=f"{side}_ankle_roll_link",
                reftype=mujoco.mjtObj.mjOBJ_GEOM if ground_plane else mujoco.mjtObj.mjOBJ_BODY,
                refname="ground" if ground_plane else "world",
                intprm=[2, 3, 1],  # force, net wrench in world axes, one slot
            )
    model = spec.compile()
    model.opt.timestep = SIM_DT
    return model


class FlatG1:
    """State is [qpos(36), qvel(35)]. Read snapshots before resetting done rows."""

    def __init__(
        self,
        num_envs,
        device="cuda:0",
        max_steps=1000,
        *,
        foot_sensors=False,
        config=None,
        terrain=None,
        ground_plane=True,
    ):
        if num_envs < 1 or max_steps < 1:
            raise ValueError("Positive batch and episode length required")
        self.device = torch.device(device)
        if self.device.type != "cuda":
            raise ValueError("FlatG1 requires CUDA")
        if self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        self.num_envs = num_envs
        self.max_steps = max_steps
        self.model = flat_model(
            foot_sensors=foot_sensors, terrain=terrain, ground_plane=ground_plane
        )
        config = config or {}
        self.joints = JointTargets(
            self.model, self.device, tgi_pose=config.get("tgi_pose", False)
        )
        self.joints.linear_actions = config.get("linear_actions", False)
        cfg = SimulationCfg(
            nconmax=64,
            njmax=256,
            mujoco=MujocoCfg(timestep=SIM_DT, iterations=20, ls_iterations=50),
        )
        self.sim = Simulation(num_envs, cfg, self.model, str(self.device))
        if config.get("continuous_course"):
            # Large multi-tile scenes lost all floor contacts with automatic SAP
            # at 4096 worlds. Re-capture after selecting filtered pair tests.
            from mujoco_warp import BroadphaseType
            m = self.sim.wp_model
            pairs = m.nxn_geom_pair_filtered.shape[0]
            print(dict(worlds=num_envs, geoms=m.ngeom, pairs=pairs,
                       original_broadphase=str(m.opt.broadphase), broadphase=config.get("course_collision","nxn")), flush=True)
            if config.get("course_collision") == "indexed":
                from research_a.online.course_collision import capture
                m.opt.broadphase = BroadphaseType.NXN
                capture(self.sim, self.model)
            elif m.opt.broadphase != BroadphaseType.NXN:
                m.opt.broadphase = BroadphaseType.NXN
                self.sim.create_graph()
        data = self.sim.wp_data
        self.qpos = wp.to_torch(data.qpos)
        self.qvel = wp.to_torch(data.qvel)
        self.ctrl = wp.to_torch(data.ctrl)
        self.time = wp.to_torch(data.time)
        self.contact_observer = None
        self.loads = None
        self.foot_forces = None
        if foot_sensors:
            start = self.model.sensor("left_ground_force").adr[0]
            if config.get("force_head"):
                self.force_xyz = wp.to_torch(data.sensordata)[
                    :, start : start + 6
                ].unflatten(1, (2, 3))
                self.foot_forces = self.qpos.new_empty(
                    num_envs, CONTROL_DECIMATION, 2, 3
                )
            self.force_z = wp.to_torch(data.sensordata)[:, start + 2 : start + 6 : 3]
            self.loads = self.qpos.new_empty(num_envs, CONTROL_DECIMATION, 2)
        self.initial = torch.tensor(
            self.model.key("init_state").qpos, device=self.device, dtype=torch.float32
        )
        if config.get("tgi_pose"):
            self.initial[2] = 0.78
            self.initial[7:] = self.joints.default
        self.steps = torch.zeros(num_envs, dtype=torch.long, device=self.device)
        self.episode = torch.full_like(self.steps, -1)
        # mjlab's reset mask bridge keeps its original Warp stream.
        self.reset_stream = wp.get_stream(self.sim.wp_device)
        wp.synchronize_device(self.sim.wp_device)
        self.reset()

    def _stream(self):
        return wp.ScopedStream(
            wp.stream_from_torch(torch.cuda.current_stream(self.device)),
            sync_enter=False,
        )

    @torch.no_grad()
    def reset(self, ids=None):
        if ids is not None:
            if ids.ndim != 1 or ids.dtype != torch.long or ids.device != self.device:
                raise ValueError(
                    "Expected a vector of device-local int64 environment IDs"
                )
            if not ids.numel():
                return
            if ((ids < 0) | (ids >= self.num_envs)).any():
                raise IndexError("Invalid environment ID")
            ids = ids.unique()
        rows = slice(None) if ids is None else ids
        caller = torch.cuda.current_stream(self.device)
        stream = wp.stream_to_torch(self.reset_stream)
        stream.wait_stream(caller)
        with (
            torch.cuda.stream(stream),
            wp.ScopedStream(self.reset_stream, sync_enter=False),
        ):
            if ids is not None:
                ids.record_stream(stream)
            self.sim.reset(ids)
            self.qpos[rows] = self.initial
            self.qvel[rows] = 0
            self.ctrl[rows] = self.joints.controls(self.joints.default)
            self.steps[rows] = 0
            self.episode[rows] += 1
        caller.wait_stream(stream)

    def state(self):
        return torch.cat((self.qpos, self.qvel), dim=-1)

    @torch.no_grad()
    def step(self, actions):
        if actions.shape != (self.num_envs, 29) or actions.device != self.device:
            raise ValueError("Expected one device-local 29-vector per world")
        if actions.dtype != torch.float32 or not torch.isfinite(actions).all():
            raise ValueError("Expected finite float32 actions")
        targets = self.joints.targets(actions)
        self.ctrl.copy_(self.joints.controls(targets))
        fallen = torch.zeros_like(self.steps, dtype=torch.bool)
        with self._stream():
            for tick in range(CONTROL_DECIMATION):
                self.sim.step()
                if self.contact_observer is not None:
                    self.contact_observer(tick)
                if self.loads is not None:
                    self.loads[:, tick] = self.force_z.abs()
                    if self.foot_forces is not None:
                        # Sensor pair reports foot on ground; supervise ground on foot.
                        self.foot_forces[:, tick] = -self.force_xyz
                upright = 1 - 2 * self.qpos[:, 4:6].square().sum(-1)
                fallen |= (self.qpos[:, 2] < 0.5) | (upright < 0.65)
        self.steps += 1
        return self.state(), targets, fallen, (self.steps >= self.max_steps) & ~fallen
