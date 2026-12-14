"""Recover exact D8500 actor query locations plus independent dense PSTM transects."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from scripts.online.tri_factor import SHA, course_environment, load
from scripts.online.tri_neighborhood import EDITS, FORK, parameters, scene, validate


def refine(xy, z, read):
    """Bisect the first observed rise in each actor column. No geometry labels."""
    n = len(z)
    points = xy.reshape(n, 2, 7, 7, 2).transpose(2, 3).reshape(n, 14, 7, 2)
    heights = z.reshape(n, 2, 7, 7).transpose(2, 3).reshape(n, 14, 7)
    rise = heights.diff(dim=2) > 0.05
    rise &= heights[:, :, 1:].isfinite() & heights[:, :, :-1].isfinite()
    idx = rise.int().argmax(-1)
    rows = torch.arange(n, device=z.device)[:, None]
    cols = torch.arange(14, device=z.device)[None, :]
    low = points[rows, cols, idx]
    high = points[rows, cols, idx + 1]
    threshold = (heights[rows, cols, idx] + heights[rows, cols, idx + 1]) / 2
    active = rise.any(-1)
    records = [((high + low) / 2).masked_fill(~active[..., None], float("nan"))]
    for _ in range(2):
        mid = (high + low) / 2
        sample = read(mid)
        active = active & sample.isfinite()
        above = sample >= threshold
        low = torch.where(above[..., None], low, mid)
        high = torch.where(above[..., None], mid, high)
        records.append(((high + low) / 2).masked_fill(~active[..., None], float("nan")))
    return torch.stack(records, 1)


@torch.no_grad()
def replay(cp, root, out, split):
    folder = root / split
    meta = json.loads((folder / "protocol.json").read_text())
    if meta["sha256"] != SHA or meta["split"] != split or meta["fork"] != FORK:
        raise ValueError("Unexpected prefix")
    with np.load(folder / "prefix.npz") as f:
        photos = torch.as_tensor(f["photos"], device="cuda")
        keep = f["keep"]
    n = len(keep)
    out.mkdir(exist_ok=True, parents=True)
    for edit in EDITS:
        params = parameters(split, edit)
        np.testing.assert_allclose(params, meta["geometries"][edit])
        e, geo, sensor = course_environment(
            cp, scene(split, edit), n, meta["seed"], True
        )
        validate(e, geo, params)
        if sensor.truth_map is not None:
            raise ValueError("Expected PSTM")
        details = {}
        for tick, raw in zip(range(FORK - 70, FORK + 1, 5), photos, strict=True):
            e.steps.fill_(tick)
            scan = sensor.observe(raw, e.steps, e.episode, tick, details=details)
        with np.load(folder / f"{edit}.npz") as f:
            np.testing.assert_allclose(scan.cpu().numpy(), f["scan"], rtol=0, atol=2e-6)
        refs = (
            sensor.rows[:, None] * sensor.capacity
            + (sensor.sequence[:, None] - sensor.lag) % sensor.capacity
        ).int()
        refs = refs.masked_fill(details["stamps"] < 0, -1).contiguous()
        z, _ = sensor.surfaces.read(refs, details["xy"])
        torch.testing.assert_close(z, details["z"], equal_nan=True, atol=0, rtol=0)
        origins = e.origins[:, None, :2]
        geom = scan.new_tensor(params).repeat(n // 6, 1)
        # Three interior lines, avoiding side and back edges. Never exposed to actor.
        dy, dx = torch.meshgrid(
            scan.new_tensor([-0.05, 0, 0.05]),
            torch.arange(-15, 16, device="cuda") / 100,
            indexing="ij",
        )
        center = torch.stack([geom[:, 0], 4 + geom[:, 2]], 1)
        pts = origins + center[:, None] + torch.stack([dx, dy], -1).reshape(1, -1, 2)
        lines, _ = sensor.surfaces.read(refs, pts.contiguous())
        edge = refine(
            details["xy"],
            z,
            lambda mid, sensor=sensor, refs=refs: sensor.surfaces.read(
                refs, mid.contiguous()
            )[0],
        )
        np.savez_compressed(
            out / f"{edit}.npz",
            keep=keep,
            edge=(edge - origins[:, None]).cpu().numpy(),
            xy=(details["xy"] - origins).cpu().numpy(),
            z=z.cpu().numpy(),
            lines=lines.cpu().numpy().reshape(n, 3, 31),
            geom=geom.cpu().numpy(),
            scan=scan.cpu().numpy(),
        )
        print(
            split,
            edit,
            z.isfinite().float().mean().item(),
            lines.isfinite().float().mean().item(),
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    cp, _ = load(args.checkpoint)
    for split in ("dev", "test"):
        replay(cp, args.root, args.out / split, split)
