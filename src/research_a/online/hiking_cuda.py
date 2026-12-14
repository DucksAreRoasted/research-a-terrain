"""One thread per volume point, retaining only its winning depth derivative."""

import torch
import warp as wp

wp.init()


@wp.kernel
def _query(
    points: wp.array(dtype=wp.vec3),
    bins: wp.array3d(dtype=wp.int32),
    cylinders: wp.array2d(dtype=float),
    x0: int,
    y0: int,
    cell: float,
    radius: float,
    out: wp.array(dtype=float),
    gradient: wp.array(dtype=wp.vec3),
):
    i = wp.tid()
    p = points[i]
    x = int(wp.floor(p[0] / cell)) - x0
    y = int(wp.floor(p[1] / cell)) - y0
    best = float(0.0)
    normal = wp.vec3(0.0, 0.0, 0.0)
    if x >= 0 and y >= 0 and x < bins.shape[0] and y < bins.shape[1]:
        for k in range(bins.shape[2]):
            j = bins[x, y, k]
            if j == 0:
                break
            delta = p - wp.vec3(cylinders[j, 0], cylinders[j, 1], cylinders[j, 2])
            axis = wp.vec3(cylinders[j, 3], cylinders[j, 4], cylinders[j, 5])
            along = wp.dot(delta, axis)
            cap = cylinders[j, 6] - wp.abs(along)
            if cap <= best:
                continue
            v = delta - along * axis
            side = radius - wp.length(v)
            depth = wp.min(side, cap)
            if depth > best:
                best = depth
                end_grad = wp.vec3(0.0, 0.0, 0.0)
                if along > 0.0:
                    end_grad = -axis
                elif along < 0.0:
                    end_grad = axis
                side_grad = wp.dot(v, axis) * axis - v
                if wp.length(v) > 0.0:
                    side_grad = side_grad / wp.length(v)
                normal = side_grad
                if cap < side:
                    normal = end_grad
                elif cap == side:
                    normal = (side_grad + end_grad) * 0.5
    out[i] = best
    gradient[i] = normal


@torch.library.custom_op("research_a::rim_depth", mutates_args=())
def rim_depth(
    points: torch.Tensor,
    bins: torch.Tensor,
    cylinders: torch.Tensor,
    x0: int,
    y0: int,
    cell: float,
    radius: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    p = points.contiguous().view(-1, 3)
    d = p.new_empty(len(p))
    g = torch.empty_like(p)
    if len(p):
        wp.launch(
            _query,
            dim=len(p),
            inputs=[
                wp.from_torch(p, dtype=wp.vec3, requires_grad=False),
                wp.from_torch(bins),
                wp.from_torch(cylinders),
                x0,
                y0,
                cell,
                radius,
            ],
            outputs=[wp.from_torch(d), wp.from_torch(g, dtype=wp.vec3)],
            stream=wp.stream_from_torch(torch.cuda.current_stream(p.device)),
        )
    return d.view(points.shape[:-1]), g.view(points.shape)


@rim_depth.register_fake
def _fake(points, bins, cylinders, x0, y0, cell, radius):
    return points.new_empty(points.shape[:-1]), points.new_empty(points.shape)


def _save(ctx, inputs, output):
    ctx.mark_non_differentiable(output[1])
    ctx.save_for_backward(output[1])


def _backward(ctx, d_depth, d_normal):
    (normal,) = ctx.saved_tensors
    return d_depth.unsqueeze(-1) * normal, None, None, None, None, None, None


rim_depth.register_autograd(_backward, setup_context=_save)
