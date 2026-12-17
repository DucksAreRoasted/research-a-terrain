"""One low step and a shared local terrain observation for the pilot."""

from dataclasses import dataclass

import mujoco
import torch
from torch import nn

from research_a.models.rollout import advance, heading
from research_a.online.collector import ColdActor
from research_a.online.normalization import RunningNorm
from research_a.online.dynamics import ContactDynamics, FlatGeometry
from research_a.perception.observations import PELVIS_GRID, SOLE_GRID


@dataclass(frozen=True)
class LowStep:
    rise: float = 0.06
    front: float = 0.0
    length: float = 1.4
    half_width: float = 0.6

    def add_to(self, spec):
        spec.worldbody.add_geom(
            name="low_step",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[self.length / 2, self.half_width, self.rise / 2],
            pos=[self.front + self.length / 2, 0, self.rise / 2],
        )

    def top(self, xy):
        x, y = xy.unbind(-1)
        return (
            (x >= self.front)
            & (x <= self.front + self.length)
            & (y.abs() <= self.half_width)
        )

    def height(self, xy):
        return self.top(xy).to(xy.dtype) * self.rise


class StepGeometry(FlatGeometry):
    def __init__(self, model, device, terrain):
        super().__init__(model, device)
        self.terrain = terrain
        self.pelvis_grid = self.pos.new_tensor(PELVIS_GRID.reshape(-1, 2))
        self.sole_grid = self.pos.new_tensor(SOLE_GRID.reshape(-1, 2))

    def observations(self, state):
        """Fixed body-local height and validity channels, replaceable by depth."""
        p, r = state[:2]
        xy = p[:, None, :2] + self.pelvis_grid @ heading(r)[:, :2, :2].mT
        height = self.terrain.height(xy) - p[:, 2:3]
        return torch.cat((height, torch.ones_like(height)), 1)

    def sole_points(self, foot, orient):
        local = torch.nn.functional.pad(self.sole_grid, (0, 1))
        return foot[:, :, None] + local @ orient.mT

    def sole_gap(self, foot, orient):
        points = self.sole_points(foot, orient)
        return (points[..., 2] - self.terrain.height(points[..., :2])).amin(-1)

    def points(self, state):
        foot, orient = self.feet(state)
        return self.sole_points(foot, orient)

    def front_feasibility(self, points):
        x, y, z = points.unbind(-1)
        near_x = torch.sigmoid((0.04 - (x - self.terrain.front).abs()) / 0.012)
        below_top = torch.sigmoid((self.terrain.rise + 0.012 - z) / 0.012)
        inside_y = torch.sigmoid((self.terrain.half_width - y.abs()) / 0.02)
        return (near_x * below_top * inside_y).amax(-1)

    def swept_front(self, before, after):
        x0 = before[..., 0]
        dx = after[..., 0] - x0
        # Closest point to the riser during this control interval.
        fraction = ((self.terrain.front - x0) * dx / (dx.square() + 1e-6)).clamp(0, 1)
        crossing = before + fraction[..., None] * (after - before)
        return self.front_feasibility(crossing)

    def top_feasibility(self, points):
        x, y, z = points.unbind(-1)
        on_x = torch.sigmoid((x - self.terrain.front) / 0.012) * torch.sigmoid(
            (self.terrain.front + self.terrain.length - x) / 0.012
        )
        on_y = torch.sigmoid((self.terrain.half_width - y.abs()) / 0.012)
        on_z = torch.sigmoid((0.035 - (z - self.terrain.rise).abs()) / 0.018)
        return (on_x * on_y * on_z).amax(-1)

    def contact_context(self, state):
        foot, orient = self.feet(state)
        points = self.sole_points(foot, orient)
        coverage = self.terrain.top(points[..., :2]).float().mean(2)
        toe = points[..., 0].amax(-1)
        distance = toe - self.terrain.front
        return torch.cat((distance, coverage, foot[..., 2] - self.terrain.rise), 1)

    def features(self, state, target, previous):
        robot = super().features(state, target, previous)[:, :-136]
        p, r = state[:2]
        foot, orient = self.feet(state)
        pxy = p[:, None, :2] + self.pelvis_grid @ heading(r)[:, :2, :2].mT
        fxy = self.sole_points(foot, orient)[..., :2]
        terrain = self.terrain
        h = torch.cat(
            (
                p[:, 2:3] - terrain.height(p[:, :2])[:, None],
                terrain.height(pxy) - p[:, 2:3],
                foot[..., 2] - terrain.height(foot[..., :2]),
                (terrain.height(fxy) - foot[..., 2:3]).flatten(1),
            ),
            1,
        )
        return torch.cat((robot, h, torch.ones_like(h)), 1)


class StepActor(ColdActor):
    """Five-frame E6 backbone with a separate current terrain input."""

    def __init__(self, config):
        super().__init__(config=config)
        self.fused = config.get("course_fused_actor", False)
        self.tgi_feedback = config.get("tgi_feedback", False)
        self.recipe = config.get("tgi_recipe", False)
        self.single_frame = self.recipe and not config.get("keep_history", False)
        self.lr_coef = config.get("lr_coef", .1) if self.recipe else 0.
        self.scan_width = {"H": 102, "HC": 200, "HV": 200, "HVA": 298}[config.get("representation", "H")]
        if self.recipe:
            self.extra_norm = RunningNorm(self.scan_width)
        self.anticipate = config.get("anticipate", False)
        self.m8 = config.get("m8", False) or self.anticipate
        if self.anticipate and not (config.get("btp") and config.get("representation") == "HC"):
            raise ValueError("Anticipation needs HC foot windows and BTP")
        self.btp_head = None
        if config.get("btp"):
            from research_a.online.btp import WIDTH
            if not (self.single_frame and self.fused and self.tgi_feedback and config.get("representation", "H") in ("H", "HC")):
                raise ValueError("BTP requires the single-frame TGI H or HC actor")
            if self.anticipate:
                from research_a.online.anticipation import SupportForecast
                self.btp_head = SupportForecast()
            else:
                self.btp_head = nn.Sequential(
                    nn.Linear(424 if self.m8 else 99 + WIDTH, 96), nn.ELU(), nn.Linear(96, 29)
                )
                nn.init.zeros_(self.btp_head[-1].weight)
                nn.init.zeros_(self.btp_head[-1].bias)
        self.rising_edge = config.get("rising_edge", False)
        self.directed_reward = config.get("directed_reward", config.get("terrain_adapter", False))
        self.correction_limit = config.get("correction_limit", 1.)
        self.adapt = None
        if config.get("terrain_adapter"):
            if not (self.fused and self.recipe and not self.single_frame and self.scan_width == 102):
                raise ValueError("Terrain adapter requires five-frame TGI")
            self.adapt = nn.Sequential(nn.Linear(590, 256), nn.ELU(), nn.Linear(256, 128),
                                       nn.ELU(), nn.Linear(128, 29))
            nn.init.zeros_(self.adapt[-1].weight)
            nn.init.zeros_(self.adapt[-1].bias)
        self.gated = config.get("unified_c", False)
        if self.gated:
            if not (self.fused and self.recipe and self.tgi_feedback and not self.single_frame
                    and self.scan_width == 102 and self.adapt is None):
                raise ValueError("C needs five-frame proprioception and two 7x7 PSTM windows")
            # Retain ColdActor's entire five-frame path, including its initialization.
            self.terrain_residual = None
            self.terrain_encoder = nn.Sequential(nn.Linear(102, 128), nn.ELU(), nn.Linear(128, 512))
            self.gate = nn.Linear(1024, 512)
            nn.init.zeros_(self.gate.weight)
            nn.init.constant_(self.gate.bias, -4.59511985)  # logit(0.01)
            return
        if self.fused:
            if self.anticipate:
                from research_a.online.anticipation import ACTOR_INPUT
                self.net[0] = nn.Linear(ACTOR_INPUT, self.net[0].out_features)
                self.terrain_residual = None
                return
            first = self.net[0]
            self.net[0] = nn.Linear((99 if self.single_frame else first.in_features) + (self.scan_width if self.tgi_feedback else 70), first.out_features)
            if not config.get("course_legacy_skip", False):
                self.terrain_residual = None
                return
        self.terrain_residual = nn.Linear(2 * PELVIS_GRID.reshape(-1, 2).shape[0], 29)
        nn.init.zeros_(self.terrain_residual.weight)
        nn.init.zeros_(self.terrain_residual.bias)

    def encode(self, history, mask, command, terrain):
        if self.single_frame:
            x = torch.cat((self.norm.frames(history[:, -1] * self.norm.scale),
                           self.norm.commands(command)), 1)
        else:
            x = self.norm(history, mask, command)
        if self.recipe and self.adapt is None:
            terrain = self.extra_norm(terrain)
        return torch.cat((x, terrain), 1)

    def fusion(self, x):
        proprio = self.net[0](x[:, :-self.scan_width])
        terrain = self.terrain_encoder(x[:, -self.scan_width:])
        gate = self.gate(torch.cat((proprio, terrain), dim=-1)).sigmoid()
        return proprio, terrain, gate

    def predict(self, x):
        if self.gated:
            proprio, terrain, gate = self.fusion(x)
            out = proprio + gate * terrain
            for layer in list(self.net.children())[1:]:
                out = layer(out)
            return out
        if self.adapt is None:
            return self.net(x)
        # Keep the original gait exactly on level ground. Only visible height
        # differences can activate the correction. Unknown cells stay distinct.
        scan = x[:, -102:].reshape(-1, 2, 51)
        h = scan[..., 2:]
        valid = h != 2
        center = (h*valid).sum((1, 2), keepdim=True) / valid.sum((1, 2), keepdim=True).clamp_min(1)
        rel = torch.where(valid, h-center, 0.)
        gate = (rel.abs().amax((1, 2))/.035).clamp(0, 1)[:, None]
        shape = torch.where(valid, (rel/.05).clamp(-4, 4), 5.)
        patch = torch.cat((scan[..., :2], shape), 2).flatten(1)
        features = torch.cat((x[:, :-102].clamp(-5, 5), patch), 1)
        base = self.net(torch.cat((x[:, :-102], torch.zeros_like(patch)), 1))
        return base + gate * self.correction_limit * (self.adapt(features)/self.correction_limit).tanh()

    def mean(self, history, mask, command, terrain, motion=None):
        if self.fused:
            if self.btp_head is not None:
                base = self.encode(history, mask, command, terrain[:, :self.scan_width])
                if self.m8:
                    from research_a.online.m8 import joint_input
                    if motion is None:
                        raise ValueError("M8 requires causal leg motion history")
                    features = joint_input(base, terrain[:, self.scan_width:], motion)
                else:
                    features = torch.cat((base[:, :99], terrain[:, self.scan_width:]), 1)
                if self.anticipate:
                    return self.net(self.btp_head(features))
                return self.predict(base) + self.btp_head(features)
            mean = self.predict(self.encode(history, mask, command, terrain))
            return mean if self.terrain_residual is None else mean + self.terrain_residual(terrain)
        return super().mean(history, mask, command) + self.terrain_residual(terrain)


class StepDynamics(ContactDynamics):
    """E6 initialization with a dedicated riser force and step-top labels."""

    def __init__(self):
        super().__init__()
        self.step_contacts = nn.Sequential(
            nn.Linear(270, 256), nn.SiLU(), nn.Linear(256, 6)
        )
        nn.init.zeros_(self.step_contacts[-1].weight)
        nn.init.zeros_(self.step_contacts[-1].bias)
        with torch.no_grad():
            self.step_contacts[-1].bias[:4].fill_(-3)

    def front_force_gate(self, geo, state, distance):
        return torch.sigmoid((0.075 - distance.abs()) / 0.02)

    def transition(self, state, geo, target, previous):
        features = (geo.features(state, target, previous) - self.x_mean) / self.x_scale
        context = geo.contact_context(state)
        logits = self.step_contacts(torch.cat((features, 5 * context), -1))
        front, upper, magnitude = logits.split(2, -1)
        distance = context[:, :2]
        near = self.front_force_gate(geo, state, distance)
        impulse_force = near * front.sigmoid() * nn.functional.softplus(magnitude) * 100
        force = nn.functional.pad(-impulse_force[..., None], (0, 2))
        delta, contact, force = super().forward(
            state, geo, target, previous, extra_force=force
        )
        return (
            advance(state, delta),
            delta,
            contact,
            force,
            torch.stack((front, upper), 1),
        )


class LandingStepDynamics(StepDynamics):
    """Estimate contact events over the predicted control interval."""

    def __init__(self):
        super().__init__()
        self.event_readout = nn.Sequential(
            nn.Linear(284, 256), nn.SiLU(), nn.Linear(256, 4)
        )
        nn.init.zeros_(self.event_readout[-1].weight)
        nn.init.zeros_(self.event_readout[-1].bias)

    def front_force_gate(self, geo, state, distance):
        return super().front_force_gate(geo, state, distance) * geo.front_feasibility(
            geo.points(state)
        )

    def transition_features(self, state, geo, target, previous):
        after, inc, contact, force, prior = super().transition(
            state, geo, target, previous
        )
        p0, p1 = geo.points(state), geo.points(after)
        riser = geo.swept_front(p0, p1)
        upper = geo.top_feasibility(p1)
        context = torch.cat(
            (geo.contact_context(state), geo.contact_context(after)), -1
        )
        features = (geo.features(state, target, previous) - self.x_mean) / self.x_scale
        inputs = torch.cat((features, 5 * context, prior.flatten(1), riser, upper), -1)
        correction = self.event_readout(inputs)
        geometric_prior = torch.stack((riser, upper), 1).clamp_min(0.05).log()
        events = geometric_prior + correction.unflatten(-1, (2, 2))
        return (after, inc, contact, force, events), inputs

    def transition(self, state, geo, target, previous):
        return self.transition_features(state, geo, target, previous)[0]


class RiserStepDynamics(LandingStepDynamics):
    """Calibrate transient pre-landing impacts without changing free rollout."""

    def __init__(self):
        super().__init__()
        self.riser_readout = nn.Sequential(
            nn.Linear(288, 128), nn.SiLU(), nn.Linear(128, 2)
        )
        nn.init.zeros_(self.riser_readout[-1].weight)
        nn.init.zeros_(self.riser_readout[-1].bias)

    def riser_logits(self, inputs, events):
        return events[..., 0, :] + self.riser_readout(
            torch.cat((inputs, events.flatten(-2)), -1)
        )

    def transition(self, state, geo, target, previous):
        (after, inc, contact, force, events), inputs = self.transition_features(
            state, geo, target, previous
        )
        events = torch.stack((self.riser_logits(inputs, events), events[..., 1, :]), -2)
        return after, inc, contact, force, events
