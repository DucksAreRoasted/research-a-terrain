"""FPM-free short-horizon foothold interventions, in metres."""

import torch

from research_a.models.rollout import heading


class SwingGoal:
    """Pin a swing-foot window in world XY. Other foot uses a moving gait prior."""

    def __init__(self, state, foot, distance):
        pos, rot = state[:2]
        self.foot = foot
        self.lanes = torch.arange(len(pos), device=pos.device)
        self.lateral = pos.new_tensor([0.10, -0.10])
        self.direction = heading(rot)[:, :2, :2]
        xy = torch.stack((distance, self.lateral[foot]), -1)
        self.world = pos[:, :2] + (self.direction @ xy.unsqueeze(-1)).squeeze(-1)

    def __call__(self, state, command, surfaces, refs):
        pos, rot = state[:2]
        # Invert the horizontal projection of root XY used by TGI windows.
        # Fall back to heading near a singular (fallen) posture.
        x, y = (self.world - pos[:, :2]).unbind(-1)
        a, b = rot[:, 0, :2].unbind(-1)
        c, d = rot[:, 1, :2].unbind(-1)
        det = a * d - b * c
        xy = (
            torch.stack((d * x - b * y, a * y - c * x), -1)
            / det.clamp_min(0.25)[:, None]
        )
        fallback = (self.world - pos[:, :2]).unsqueeze(1) @ heading(rot)[:, :2, :2]
        xy = torch.where((det > 0.25)[:, None], xy, fallback.squeeze(1))
        other = (command[:, :2] * 0.55).clamp(-0.35, 0.35)
        goals = other[:, None].repeat(1, 2, 1)
        goals[:, :, 1] += self.lateral
        goals[self.lanes, self.foot] = xy
        return goals


def pitch_residual(joints, foot, shift, horizon):
    """Small G1 hip rotation and compensating ankle rotation, then release."""
    out = shift.new_zeros(horizon, len(shift), 29)
    side = ("left", "right")
    # Linearized dx = -leg_length * d_pitch. One action unit is 0.25 rad.
    tick = torch.arange(horizon, device=shift.device)
    pulse = ((12 - tick) / 5).clamp(0, 1)[:, None]
    for i, name in enumerate(side):
        delta = (shift / (0.70 * 0.25)).clamp(-0.35, 0.35) * (foot == i)
        out[:, :, joints.names.index(name + "_hip_pitch_joint")] = -pulse * delta
        out[:, :, joints.names.index(name + "_ankle_pitch_joint")] = pulse * delta
    return out


def robust_choice(values, risk=0.5):
    """[terrain, candidate, lane]. No physical outcomes enter selection."""
    score = values.mean(0) - risk * values.std(0, correction=0)
    return score.argmax(0)


def touchdown(load, failed):
    """First two consecutive loaded steps after two unloaded steps, before termination."""
    prior_air = (load[:-1] < 10) & (load[1:] < 10)
    sustained = (load[:-1] >= 35) & (load[1:] >= 35)
    valid = prior_air.cummax(0).values & sustained & ~failed.cummax(0).values[1:]
    return valid.long().argmax(0), valid.any(0)


def support_choice(heights):
    """Three landing sites x three fore-aft registration errors x nine sole probes."""
    known = heights.isfinite()
    level = heights[..., 4:5]
    support = (known & ((heights - level).abs() < 0.035)).float().mean(-1)
    # Candidate zero is the least invasive option. Abstain on poor coverage.
    score = support.mean(-1) - 0.5 * support.std(-1, correction=0)
    best, idx = score.max(-1)
    return torch.where((best > 0.55) & (best > score[..., 0] + 0.1), idx, 0)


class ReactiveGoals:
    """Causal probe, no world geometry. Trigger a single correction at toe-off."""

    def __init__(self, count, device):
        self.loaded = torch.zeros(count, 2, dtype=torch.bool, device=device)
        self.age = torch.full_like(self.loaded, 20, dtype=torch.long)
        self.shift = torch.zeros_like(self.loaded, dtype=torch.float32)
        self.sign = self.shift.new_tensor([0.10, -0.10])
        self.offsets = self.shift.new_tensor([0.0, -0.05, 0.05])
        self.sole = self.shift.new_tensor(
            [[x, y] for x in (-0.08, 0.0, 0.08) for y in (-0.035, 0.0, 0.035)]
        )

    def advance(self, load):
        measured = torch.where(self.loaded, load > 10, load >= 35)
        self.age = torch.where(self.loaded & ~measured, 0, self.age + 1)
        self.loaded = measured
        self.shift.masked_fill_(measured, 0)

    def __call__(self, state, command, surfaces, refs):
        pos, rot = state[:2]
        # Shorter lookahead as the foot swings. Keep the scan independent of selection.
        time = torch.where(
            self.loaded, 0.65, (0.49 - 0.02 * self.age).clamp(0.18, 0.49)
        )
        centers = time[..., None] * command[:, None, :2]
        centers[..., 1] += self.sign
        if (self.age == 0).any():
            query = centers[:, :, None, None, None, :] + self.sole
            query = query.expand(-1, -1, 3, 3, -1, -1).clone()
            query[..., 0] += self.offsets[:, None, None] + 0.5 * self.offsets[:, None]
            xy = pos[:, None, :2] + query.flatten(1, 4) @ heading(rot)[:, :2, :2].mT
            heights, _ = surfaces.read(refs, xy)
            idx = support_choice(heights.view(-1, 2, 3, 3, 9))
            self.shift = torch.where(self.age == 0, self.offsets[idx], self.shift)
        return centers

    def apply(self, joints, action):
        out = action.clone()
        for i, name in enumerate(("left", "right")):
            amount = (
                self.shift[:, i]
                / (0.70 * 0.25)
                * ((12 - self.age[:, i]) / 5).clamp(0, 1)
            )
            out[:, joints.names.index(name + "_hip_pitch_joint")] -= amount
            out[:, joints.names.index(name + "_ankle_pitch_joint")] += amount
        return out.clamp(-10, 10)


def choose_site(z, offsets, *, guarded=False):
    """Prefer known support under the whole sole. Unknown or deep ground cannot win."""
    center = z[..., 4:5]
    valid = center.isfinite() & (center.abs() < 0.24)
    support = (((z - center).abs() < 0.045) & valid).float().mean(-1)
    robust = support.mean(-1) - 0.5 * support.std(-1, correction=0)
    # Changing stride is costly. Avoid short steps when probing across a void.
    score = robust - offsets.norm(dim=-1) * 1.25 - (offsets[:, 0] < 0).float() * 0.07
    if guarded:
        # Avoid reacting to an unseen footprint or treating a hole as a low tread.
        coverage = z.isfinite().float().mean((-1, -2))
        strong = (support.amin(-1) >= 6 / 9) & (coverage >= 0.8)
        credible = (coverage[..., 0] >= 0.75) & (robust[..., 0] < 0.65)
        best, idx = score.masked_fill(~strong, -torch.inf).max(-1)
        return torch.where(credible & (best > score[..., 0] + 0.22), idx, 0)
    best, idx = score.max(-1)
    return torch.where((best > 0.48) & (best > score[..., 0] + 0.08), idx, 0)


class PhaseGoals(ReactiveGoals):
    """Estimate remaining travel from foot contact events. No learned predictor."""

    def __init__(self, count, device, *, guarded=False):
        super().__init__(count, device)
        self.guarded = guarded
        self.stance_age = torch.full_like(self.age, 12)
        self.side_shift = torch.zeros_like(self.shift)
        self.delta = self.shift.new_tensor(
            [(x, y) for x in (0.0, 0.06, -0.05, 0.11) for y in (0.0, 0.045, -0.045)]
        )
        self.jitter = self.shift.new_tensor(
            [[0.0, 0.0], [0.025, 0.0], [-0.025, 0.0], [0.0, 0.02], [0.0, -0.02]]
        )

    def advance(self, load):
        previous = self.loaded
        super().advance(load)
        self.stance_age = torch.where(self.loaded & ~previous, 0, self.stance_age + 1)
        self.side_shift.masked_fill_(self.loaded, 0)

    def __call__(self, state, command, surfaces, refs):
        pos, rot = state[:2]
        # At touchdown a new stride starts. The swing window shortens until landing.
        horizon = torch.where(
            self.loaded,
            (1.25 - 0.02 * self.stance_age).clamp(0.76, 1.25),
            (0.79 - 0.02 * self.age).clamp(0.32, 0.79),
        )
        centers = horizon[..., None] * command[:, None, :2]
        centers[..., 1] += self.sign
        if (self.age == 0).any():
            query = (
                centers[:, :, None, None, None, :]
                + self.delta[:, None, None, :]
                + self.jitter[:, None, :]
                + self.sole
            )
            xy = pos[:, None, :2] + query.flatten(1, 4) @ heading(rot)[:, :2, :2].mT
            heights, _ = surfaces.read(refs, xy)
            relative = heights - pos[:, 2:3] + 0.75
            idx = choose_site(
                relative.view(-1, 2, len(self.delta), 5, 9),
                self.delta,
                guarded=self.guarded,
            )
            step = self.delta[idx]
            if self.guarded:
                step = step.clamp(-0.025, 0.025)
            self.shift = torch.where(self.age == 0, step[..., 0], self.shift)
            self.side_shift = torch.where(self.age == 0, step[..., 1], self.side_shift)
        return centers

    def apply(self, joints, action):
        out = action.clone()
        for i, name in enumerate(("left", "right")):
            gain = ((18 - self.age[:, i]) / 6).clamp(0, 1) / (0.70 * 0.25)
            if self.guarded:
                gain = ((12 - self.age[:, i]) / 5).clamp(0, 1) / (0.70 * 0.25)
            for axis, displacement in (
                ("pitch", -self.shift[:, i]),
                ("roll", self.side_shift[:, i]),
            ):
                amount = (gain * displacement).clamp(-0.40, 0.40)
                out[:, joints.names.index(f"{name}_hip_{axis}_joint")] += amount
                out[:, joints.names.index(f"{name}_ankle_{axis}_joint")] -= amount
        return out.clamp(-10, 10)
