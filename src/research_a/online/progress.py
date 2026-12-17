"""Causal forward tracking residual for a frozen M7.11 locomotion policy."""

import torch
from torch import nn

from research_a.online.recovery_split import History, SplitHead
from research_a.online.recovery_student import features


class Progress(nn.Module):
    def __init__(self):
        super().__init__()
        self.need = SplitHead(1)
        self.amount = SplitHead(1)

    def forward(self, x):
        confidence = self.need(x).flatten().sigmoid()
        amplitude = self.amount(x).flatten().clamp(0, 1.2) * 0.1
        return ((confidence - 0.3) / 0.35).clamp(0, 1) * amplitude


class Tracker:
    """Call every 20 ms. Reset ended rows before reuse."""

    def __init__(self, model, n, device):
        self.model = model
        self.hist = History(n, device)
        self.offset = torch.zeros(n, device=device)
        self.age = torch.zeros(n, dtype=torch.long, device=device)

    def reset(self, mask):
        for buf in (self.hist.buffer, self.hist.prev, self.offset, self.age):
            buf[mask] = 0

    def step(self, t, actor, obs, cmd, scan, dq, load):
        h = self.hist.push(dq, load)
        self.age.add_(1)
        if t % 5 == 0:
            x = torch.cat([features(actor, obs, cmd, scan, load), h], 1)
            target = self.model(x)
            self.offset.lerp_(target * (self.age > 5), 0.55)
        ref = cmd.clone()
        ref[:, 0] += self.offset * ((cmd[:, 0] - 0.2) / 0.2).clamp(0, 1)
        return ref


def incline(x):
    """Evidence of a supported continuous ascent across BTP lookaheads."""
    b = x[:, 299:374].reshape(-1, 5, 15)
    # Invert the BTP clearance scaling, up to a common height offset.
    # Compare successive horizons along the centerline, never lateral neighbors.
    z = b[:, :, 3] - b[:, :, 7] / 5
    dx = b[:, :, 1].diff(dim=1)
    grade = z.diff(dim=1) / dx.clamp_min(0.03)
    visible = (b[:, :, 12] > 0.5) & (b[:, :, 7].abs() < 3.99)
    ok = (
        visible[:, 1:] & visible[:, :-1] & (dx > 0.03) & (grade > 0.32) & (grade < 0.85)
    )
    consistent = ok[:, 1:] & ok[:, :-1] & (grade.diff(dim=1).abs() < 0.18)
    return consistent.any(1).float()


class Selective(Progress):
    """M7.22. Require stronger undertracking evidence and a non-ramp preview."""

    def forward(self, x):
        confidence = self.need(x).flatten().sigmoid()
        amplitude = self.amount(x).flatten().clamp(0, 1.2) * 0.1
        return ((confidence - 0.55) / 0.25).clamp(0, 1) * amplitude * (1 - incline(x))


def upward_edge(x):
    """Two lateral tracks must agree on a sharp rise at the same horizon."""
    b = x[:, 299:374].reshape(-1, 5, 15)
    dx = b[:, :, 1:2].diff(dim=1)
    clearance = b[:, :, 5:10]
    visible = (b[:, :, 10:] > 0.25) & (clearance.abs() < 3.99)
    rise = (b[:, :, 3:4] - clearance / 5).diff(dim=1)
    support = (
        visible[:, 1:]
        & visible[:, :-1]
        & (dx > 0.02)
        & (rise > dx)
        & (rise > 0.135)
        & (rise < 0.52)
    )
    return (support.sum(2) >= 2).any(1)


class EdgeProgress(Progress):
    """M7.23. Positive geometric evidence is required before increasing drive."""

    def forward(self, x):
        return super().forward(x) * upward_edge(x)


class Guarded(Progress):
    def __init__(self, brake):
        super().__init__()
        self.risk = SplitHead(1)
        self.register_buffer("threshold", torch.zeros(()))
        self.brake = brake

    def forward(self, x):
        slope = incline(x)
        safe = ((self.threshold - self.risk(x).flatten()) / 1.5).clamp(0, 1)
        return super().forward(x) * safe * (1 - slope) - self.brake * slope


def load_progress(root, device, version):
    if version == "m720":
        m = Progress().to(device)
    elif version == "m723":
        m = EdgeProgress().to(device)
    elif version == "m722":
        m = Selective().to(device)
    elif version in ("veto", "brake"):
        m = Guarded(0.08 if version == "brake" else 0.0).to(device)
        data = torch.load(root / "risk.pt", map_location=device, weights_only=True)
        m.risk.load_state_dict(data["risk"])
        m.threshold.copy_(data["threshold"])
    else:
        raise ValueError(version)
    state = torch.load(root / "progress.pt", map_location=device, weights_only=True)
    m.need.load_state_dict(
        {k[5:]: v for k, v in state.items() if k.startswith("need.")}
    )
    m.amount.load_state_dict(
        {k[7:]: v for k, v in state.items() if k.startswith("amount.")}
    )
    return m.eval()


class Locomotion:
    """Inference state for one batch. Supply the original command to PSTM."""

    def __init__(self, snapshot, n, device):
        from research_a.online.btp import BodyTrajectory
        from research_a.online.low_step import StepActor

        if snapshot["version"] not in ("m722", "m723"):
            raise ValueError("Expected an M7.22 or M7.23 inference bundle")
        self.config = snapshot["config"]
        self.actor = StepActor(self.config).to(device).eval()
        self.actor.load_state_dict(snapshot["actor"])
        self.btp = BodyTrajectory().to(device).eval()
        self.btp.load_state_dict(snapshot["btp"])
        self.fpm = snapshot["fpm"]
        model = (
            (EdgeProgress() if snapshot["version"] == "m723" else Selective())
            .to(device)
            .eval()
        )
        model.load_state_dict(snapshot["progress"])
        self.tracker = Tracker(model, n, device)

    @torch.no_grad()
    def step(self, t, obs, cmd, scan, dq, load):
        ref = self.tracker.step(t, self.actor, obs, cmd, scan, dq, load)
        return self.actor.transform(
            self.actor.mean(obs[:, None], None, ref, scan)
        ).clamp(-10, 10)

    def reset(self, mask):
        self.tracker.reset(mask)
