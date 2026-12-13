"""Compare full and query-local ray reconstruction. Restricted slots expire after that window."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import warp as wp

from research_a.online.terrain_course import TerrainCourse, course_specs
from research_a.perception.gpu_depth import GpuDepthSurfaces


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--repeats", type=int, default=25)
    args = parser.parse_args()
    torch.manual_seed(108)
    device = "cuda:0"
    atlas = TerrainCourse(course_specs("validation", [6]))
    n, k = 24, 15
    count = n * k
    surface = GpuDepthSurfaces(atlas, count, device)
    slots = torch.arange(count, device=device, dtype=torch.int32)
    refs = slots.view(n, k)
    origin = torch.tensor(atlas.origins, device=device).repeat(4, 1)
    age = (
        torch.arange(k, device=device) * 5 + torch.arange(n, device=device)[:, None] % 5
    )
    p = origin[:, None].expand(-1, k, -1).clone()
    p[..., 0] += torch.linspace(2.0, 6.0, n, device=device)[:, None] - 0.019 * age
    p[..., 1] += 4.0 + 0.12 * torch.sin(age * 0.12)
    p[..., 2] += 0.86
    rotation = torch.eye(3, device=device).repeat(count, 1, 1)
    active = torch.ones_like(slots, dtype=torch.bool)
    axis = torch.arange(-3, 4, device=device) * 0.05
    patch = torch.cartesian_prod(axis, axis)
    foot = p[:, 0, None, :2] + p.new_tensor([[0.18, 0.1], [0.22, -0.1]])
    result = dict(
        device=torch.cuda.get_device_name(), seed=108, rows=n, frames=k, steps=32
    )
    totals = dict(valid=0, veto=0, unknown=0, queries=0, full_hits=0, local_hits=0)
    timings = [[], [], []]
    depth = wp.to_torch(surface.frames.depth)
    for t in range(32):
        # Vary the query and camera poses over a static scene.
        xy = (foot[:, :, None] + patch).flatten(1, 2)
        xy[..., 0] += 0.018 * t
        xy[..., 1] += 0.1 * np.sin(t * 0.3)
        if t == 16:
            p[::2, :3, 2] += 0.12
            p[::2, :3, 1] += 0.25

        def query(mode, xy=xy):
            if mode != 2:
                roi = None
                if mode == 1:
                    roi = torch.cat((xy.amin(1), xy.amax(1)), 1).repeat_interleave(k, 0)
                surface.write_masked(slots, p.flatten(0, 1), rotation, active, roi=roi)
            return surface.read(refs, xy, report_veto=True)

        # Full once, reuse for all points. Separately measure read-only cost.
        for mode in (0, 2, 1):
            torch.cuda.synchronize()
            begin = perf_counter()
            z, rank = query(mode)
            torch.cuda.synchronize()
            timings[mode].append(perf_counter() - begin)
            if mode == 0:
                expected = z, rank
                totals["full_hits"] += int(depth.isfinite().sum())
                totals["queries"] += z.numel()
                totals["valid"] += int((rank >= 0).sum())
                totals["unknown"] += int((rank == -1).sum())
                totals["veto"] += int((rank == -2).sum())
            if mode == 1:
                totals["local_hits"] += int(depth.isfinite().sum())
                torch.testing.assert_close(
                    z, expected[0], rtol=0, atol=0, equal_nan=True
                )
                torch.testing.assert_close(rank, expected[1], rtol=0, atol=0)
                for r in (rank, expected[1]):
                    assert (age.gather(1, r.long().clamp_min(0)) < 75).all()
    assert (
        totals["valid"]
        and totals["unknown"]
        and totals["local_hits"] < totals["full_hits"]
    )
    result.update(
        totals,
        max_height_error=0,
        source_mismatches=0,
        note="Static scene. Changing windows require rebuilding restricted slots. No training switch.",
    )
    for name, samples in zip(
        ("full_build_read", "local_build_read", "resident_read"), timings, strict=True
    ):
        samples = samples[-min(args.repeats, 31) :]
        result[name] = dict(
            p50_ms=1000 * float(np.median(samples)),
            p95_ms=1000 * float(np.percentile(samples, 95)),
        )
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(result)


if __name__ == "__main__":
    main()
