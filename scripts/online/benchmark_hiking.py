"""Time just the rim lookup and its position derivative on 2048 x 200 points."""

import json

import numpy as np
import torch

from research_a.online.hiking_edges import EdgeIndex, exposed_rims
from research_a.online.terrain_course import TerrainCourse, course_specs


def main():
    torch.manual_seed(108)
    atlas = TerrainCourse(course_specs("validation", [5]))
    lines = np.concatenate(
        [
            exposed_rims(p) + o
            for (p, _), o in zip(atlas.tiles, atlas.origins, strict=True)
        ]
    )
    index = EdgeIndex(lines, "cuda")
    p = torch.tensor(lines[:, 0], device="cuda", dtype=torch.float32)
    p = p[torch.randint(len(p), (2048, 200), device="cuda")] + 0.05 * torch.randn(
        2048, 200, 3, device="cuda"
    )
    p.requires_grad_()
    for _ in range(3):
        torch.autograd.grad(index.depth(p).sum(), p)
    torch.cuda.synchronize()
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    events = []
    for _ in range(100):
        t = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
        t[0].record()
        d = index.depth(p)
        t[1].record()
        (g,) = torch.autograd.grad(d.sum(), p)
        t[2].record()
        events.append(t)
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - baseline
    ms = np.median(
        [[a.elapsed_time(b), b.elapsed_time(c)] for a, b, c in events], axis=0
    )
    ref = index.reference_depth(p)
    (grad,) = torch.autograd.grad(ref.sum(), p)
    torch.testing.assert_close(d, ref, atol=2e-6, rtol=1e-5)
    torch.testing.assert_close(g, grad, atol=1e-4, rtol=1e-4)
    print(
        json.dumps(
            dict(
                device=torch.cuda.get_device_name(),
                points=d.numel(),
                repeats=len(events),
                forward_ms=ms[0],
                backward_ms=ms[1],
                extra_peak_bytes=peak,
                max_depth_error=float((d - ref).detach().abs().max()),
                max_gradient_error=float((g - grad).abs().max()),
            )
        )
    )


if __name__ == "__main__":
    main()
