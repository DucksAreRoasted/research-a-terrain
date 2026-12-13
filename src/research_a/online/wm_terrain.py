"""Versioned G1 world-model geometry. Actor scans and reward maps stay independent."""

import torch
import warp as wp

from research_a.perception.gpu_depth import terrain_ray_mesh

WIDTH = {"legacy": 136, "g1": 68}
RESOLUTION = 0.04


@wp.kernel
def _height(
    mesh: wp.uint64, result: wp.array2d(dtype=float), hit: wp.array2d(dtype=wp.bool)
):
    i, j = wp.tid()
    origin = wp.vec3(float(i) * 0.04, float(j) * 0.04, 10.0)
    q = wp.mesh_query_ray(mesh, origin, wp.vec3(0.0, 0.0, -1.0), 20.0)
    hit[i, j] = q.result
    result[i, j] = 10.0 - q.t if q.result else 0.0


class G1Terrain:
    def __init__(self, heights, origin=(0.0, 0.0), hit=None):
        self.h = heights
        self.hit = hit
        self.origin = origin

        def grid(x, y):
            return torch.cartesian_prod(
                torch.linspace(*x, device=heights.device, dtype=heights.dtype),
                torch.linspace(*y, device=heights.device, dtype=heights.dtype),
            )

        self.base = grid((-0.3, 0.9, 7), (-0.4, 0.4, 5))
        self.sole = grid((-0.1, 0.1, 5), (-0.04, 0.04, 3))

    @classmethod
    def from_course(cls, atlas, device):
        # Global lattice, including the empty space separating finite course tiles.
        mesh = terrain_ray_mesh(atlas, device)
        shape = tuple(
            round(float(v + 8) / RESOLUTION) + 1 for v in atlas.origins[:, :2].max(0)
        )
        h = torch.empty(shape, device=device)
        hit = torch.empty_like(h, dtype=torch.bool)
        stream = (
            wp.stream_from_torch(torch.cuda.current_stream(device))
            if h.is_cuda
            else None
        )
        wp.launch(
            _height,
            shape,
            [mesh.id, wp.from_torch(h), wp.from_torch(hit)],
            device=str(device),
            stream=stream,
        )
        # One-time build. Keep mesh alive until the last ray has completed.
        if stream is not None:
            wp.synchronize_stream(stream)
        return cls(h, hit=hit)

    def query(self, xy):
        u, v = xy.unbind(-1)
        u = ((u - self.origin[0]) / RESOLUTION).clamp(0, self.h.shape[0] - 1.001)
        v = ((v - self.origin[1]) / RESOLUTION).clamp(0, self.h.shape[1] - 1.001)
        i, j = u.long(), v.long()
        x, y = u - i, v - j
        low = self.h[i, j] * (1 - x) + self.h[i + 1, j] * x
        high = self.h[i, j + 1] * (1 - x) + self.h[i + 1, j + 1] * x
        return low * (1 - y) + high * y

    def patch(self, p, rotation, grid):
        angle = torch.atan2(rotation[..., 1, 0], rotation[..., 0, 0])
        c, s = angle.cos(), angle.sin()
        yaw = torch.stack((c, -s, s, c), -1).unflatten(-1, (2, 2))
        xy = p[..., None, :2] + (yaw.unsqueeze(-3) @ grid[..., None]).squeeze(-1)
        return self.query(xy)

    def features(self, p, rotation, foot, orient):
        center = self.query(p[:, :2])
        base = self.patch(p, rotation, self.base)
        sole = self.patch(foot, orient, self.sole)
        middle = sole[..., 7]
        return torch.cat(
            (
                (p[:, 2] - center)[:, None],
                (base - center[:, None]).clamp(-1, 1),
                foot[..., 2] - middle,
                (sole - middle[..., None]).clamp(-1, 1).flatten(1),
            ),
            1,
        )

    def gap(self, foot, orient):
        h = self.patch(foot, orient, self.sole)
        # At a tie, only the first selected sample contributes its derivative.
        index = h.detach().argmax(-1, keepdim=True)
        return foot[..., 2] - h.gather(-1, index).squeeze(-1)


def versions(config):
    encoding = config.get("wm_encoding", "legacy")
    contact = config.get("wm_contact", "legacy")
    if encoding not in WIDTH or contact not in WIDTH:
        raise ValueError(f"Unknown WM geometry {encoding}/{contact}")
    return encoding, contact


@torch.no_grad()
def load_world(model, target, checkpoint, *, reset_terrain=False):
    """Only an explicit migration may change either interface. Keep the shared trunk."""
    old, new = versions(checkpoint["config"]), versions(target)
    source = checkpoint["model"]
    for key in ("x_mean", "x_scale", "net.0.weight"):
        if source[key].shape[-1] != 128 + WIDTH[old[0]]:
            raise ValueError(f"Checkpoint WM geometry disagrees with {key}")
    if model.x_mean.numel() != 128 + WIDTH[new[0]]:
        raise ValueError("Target WM input width disagrees with configuration")
    if old != new and not reset_terrain:
        raise ValueError(
            f"WM geometry changed {old} -> {new}. Use --reset-wm-terrain to migrate"
        )
    if not reset_terrain:
        model.load_state_dict(source, strict=True)
        return
    migrated = dict(source)
    for key in ("x_mean", "x_scale", "net.0.weight"):
        value = model.state_dict()[key].clone()
        value[..., :128].copy_(source[key][..., :128])
        # Both arms begin with identical predictions independent of terrain.
        value[..., 128:] = 1 if key == "x_scale" else 0
        migrated[key] = value
    model.load_state_dict(migrated, strict=True)


@torch.no_grad()
def fit_terrain(model, geo, batch):
    from research_a.models.rollout import unpack

    state = unpack(batch["state"][:, :-1].flatten(0, 1))
    x = geo.features(
        state, batch["target"].flatten(0, 1), batch["previous"].flatten(0, 1)
    )[:, 128:196]
    model.x_mean[128:196].copy_(x.mean(0))
    model.x_scale[128:196].copy_(x.std(0, correction=0).clamp_min(0.01))
