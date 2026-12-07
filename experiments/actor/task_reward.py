"""Offline FPM event geometry for the fixed-query reward experiment.

Only the trainer reads this privileged information. Event timing and footprint
heading are held at the logged values for short counterfactual rollouts.
"""

import numpy as np
import torch
from torch.nn.functional import grid_sample

from experiments.world_model.return_gradient import reward
from research_a.models.rollout import heading, unpack
from research_a.replay.fpm import labels
from scripts.collect_world_model import ROOT, digest

RADIUS = 0.12
N = 25
WEIGHTS = dict(legacy=0.65, progress=0.35, support=1.5, edge=0.75)


def event_data(record, ticks, horizon=4):
    tid = record["id"]
    path = ROOT / tid.split("_")[0] / "logs" / f"g1_walk_0deg_{tid}.npz"
    assert digest(path) == record["log_sha256"]
    with np.load(path) as f:
        feet = f["foot_center_world"]
        a = labels(
            f["foot_load"],
            f["truth_pose"],
            feet,
            terminated=str(f["status"]) == "lost upright posture",
        )
    hit = a["next_tick"][ticks]
    dt = hit - 10 * ticks[:, None]
    ok = a["valid"][ticks] & (dt > 0) & (dt <= 10 * horizon)
    i, k = np.nonzero(ok)
    t = hit[i, k]
    return i, k, dt[i, k], feet[t, k, :2]


def quality(z, valid):
    # 15 sole points and a second footprint with a 4 cm safety margin.
    good = valid & valid[..., 7:8] & ((z - z[..., 7:8]).abs() <= 0.04)
    return torch.stack(
        [good[..., :15].float().mean(-1), good[..., 15:].float().mean(-1)], -1
    )


@torch.no_grad()
def build(b, records):
    geo = b["geo"]
    device = b["step"].device
    ids = b["ids"].cpu().numpy()
    ticks = b["step"].cpu().numpy()
    rows = []
    for j, name in enumerate(geo.names):
        ix = np.flatnonzero(ids == j)
        i, k, dt, xy = event_data(records[name], ticks[ix], b.get("horizon", 4))
        rows.append((ix[i], k, dt, xy))
    ix, k, dt, xy = [
        torch.as_tensor(np.concatenate(a), device=device) for a in zip(*rows)
    ]
    xy = xy.float()
    # Sparse event table indexed by anchor, control interval and foot.
    table = torch.zeros(
        (len(ids), b.get("horizon", 4), 2), device=device, dtype=torch.long
    )
    table[ix, (dt - 1) // 10, k] = torch.arange(1, len(ix) + 1, device=device)
    assert table.count_nonzero() == len(ix)
    field = make_fields(geo, b["state"][ix], b["ids"][ix], k, xy)
    b["events"] = table
    b["xy"] = torch.cat([xy.new_zeros(1, 2), xy])
    b["frac"] = torch.cat([xy.new_zeros(1), ((dt - 1) % 10 + 1).float() / 10])
    b["field"] = field
    center = field[1:, :, N // 2, N // 2]
    return dict(
        events=len(ix),
        partial=int((center[:, 0] < 0.999).sum()),
        edge=int((center[:, 1] < 0.999).sum()),
    )


def centers(geo, s):
    foot, rot = geo.feet(s)
    return (foot + 0.008 * rot[..., 2])[..., :2]


def costs(b, event, before, after):
    e = event.flatten()
    # Dummy events are suppressed and cannot influence the actor.
    xy = torch.lerp(before.flatten(0, 1), after.flatten(0, 1), b["frac"][e, None])
    grid = (xy - b["xy"][e]) / RADIUS
    safe = grid_sample(b["field"][e], grid[:, None, None], align_corners=True)[
        :, :, 0, 0
    ]
    risk = (1 - safe) * (e != 0)[:, None]
    return risk.reshape(-1, 2, 2).sum(1)


def task_step(s, nxt, failed, risk):
    old, done = reward(s, nxt, failed)
    progress = ((nxt[0][:, 0] - s[0][:, 0]) / 0.011).clamp(-1.6, 1.6)
    w = WEIGHTS
    score = (
        w["legacy"] * old
        + w["progress"] * progress
        - w["support"] * risk[:, 0]
        - w["edge"] * risk[:, 1]
    )
    return torch.where(done, -2.0, score), done


@torch.no_grad()
def make_fields(geo, state, ids, k, xy):
    device = xy.device
    axis = torch.linspace(-RADIUS, RADIUS, N, device=device)
    offsets = torch.stack(torch.meshgrid(axis, axis, indexing="xy"), -1).reshape(-1, 2)
    sole = torch.cat([geo.sg, geo.sg + 0.04 * geo.sg.sign()])
    fields = [xy.new_zeros((1, 2, N, N))]
    for sl in torch.arange(len(xy), device=device).split(32):
        idx = sl
        _, rot = geo.feet(unpack(state[idx]))
        basis = heading(rot[torch.arange(len(sl), device=device), k[sl]])[:, :2, :2]
        coords = (
            xy[sl, None, None] + offsets[None, :, None] + (sole @ basis.mT)[:, None]
        )
        z, v = geo.height(ids[idx], coords.flatten(1, 2))
        values = quality(z.reshape(-1, N, N, 30), v.reshape(-1, N, N, 30))
        fields.append(values.permute(0, 3, 1, 2))
    field = torch.cat(fields)
    # Smooth discontinuities at 1 cm resolution without filling missing terrain.
    pad = torch.nn.functional.pad(field, (2, 2, 2, 2), mode="replicate")
    field = torch.nn.functional.avg_pool2d(pad, 5, stride=1)
    return field
