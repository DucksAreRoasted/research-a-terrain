"""Compare geometry against an installed official TGI checkout on the same device."""

import argparse
import hashlib
import inspect
import json
from pathlib import Path

import torch
import trimesh
import warp as wp

from research_a.online.terrain_course import TerrainCourse, course_specs
from research_a.online.wm_terrain import G1Terrain


def rot(yaw):
    c, s = yaw.cos(), yaw.sin()
    z = torch.zeros_like(c)
    return torch.stack((c, -s, z, s, c, z, z, z, z + 1), -1).unflatten(-1, (3, 3))


def args_for(x):
    p, a, f, b = x.split((3, 1, 6, 2), -1)
    return p, rot(a[:, 0]), f.reshape(-1, 2, 3), rot(b)


def compare(ours, reference, samples, tolerance):
    def evaluate(x, official):
        args = args_for(x)
        if official:
            features = reference.wm_features(*args)[0]
            gap = reference.foot_contact_geometry(*args[2:])["phi"]
        else:
            features = ours.features(*args)
            gap = ours.gap(*args[2:])
        return torch.cat((features, gap), 1)

    def run(official):
        x = samples.detach().requires_grad_()
        y = evaluate(x, official)
        # Each output row depends only on the corresponding input row.
        jac = torch.stack(
            [
                torch.autograd.grad(v.sum(), x, retain_graph=True)[0]
                for v in y.unbind(1)
            ],
            1,
        )
        return y.detach(), jac

    report = {}
    for key, a, b in zip(("value", "jacobian"), run(False), run(True), strict=True):
        diff = (a - b).abs()
        where = [int(i) for i in torch.unravel_index(diff.argmax(), diff.shape)]
        report[key] = dict(
            max_abs=float(diff.max()), index=where, input=samples[where[0]].tolist()
        )
        torch.testing.assert_close(a, b, atol=tolerance, rtol=0, msg=str(report[key]))
    return report


def main():
    from tgi.mdp.heightmap import HeightMap
    from tgi.mdp.rotations import yaw_mat
    from tgi.mdp.terrain import TerrainFeatures

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    device = args.device
    torch.manual_seed(108)
    torch.set_float32_matmul_precision("highest")
    wp.init()
    result = dict(
        seed=108,
        device=device,
        torch=str(torch.__version__),
        warp=wp.__version__,
        tolerance_abs=2e-5,
        rtol=0,
        upstream={},
    )
    for obj in (HeightMap, TerrainFeatures, yaw_mat):
        path = Path(inspect.getfile(obj))
        result["upstream"][path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    axis = torch.arange(101, device=device) * 0.04 - 2
    x, y = torch.meshgrid(axis, axis, indexing="ij")
    tests = dict(
        flat=x * 0,
        slope=0.2 * x - 0.1 * y,
        step=(x > 0.17).float() * 0.19,
        pit=torch.where((x > 0.07) & (x < 0.53), -0.6, 0.0),
        clipped=(y > 0.08).float() * 1.3,
    )
    samples = torch.rand(40, 12, device=device) * 2 - 1
    samples[:, 2] = 0.8
    samples[:, 3::8] *= 3
    samples[:2, 0] = samples.new_tensor([-2.4, 2.4])
    for name, h in tests.items():
        hm = HeightMap(h, (-2.0, -2.0), 0.04)
        hm.build_support_field()
        result[name] = compare(
            G1Terrain(h, (-2.0, -2.0)),
            TerrainFeatures(hm, device),
            samples,
            result["tolerance_abs"],
        )
    atlas = TerrainCourse(course_specs("validation", [4]))
    meshes = []
    for (parts, _), origin in zip(atlas.tiles, atlas.origins, strict=True):
        meshes.extend(part.mesh().apply_translation(origin) for part in parts)
    hm = HeightMap.from_trimesh(trimesh.util.concatenate(meshes), device)
    local = G1Terrain.from_course(atlas, device)
    torch.testing.assert_close(local.h, hm.h, atol=1e-6, rtol=0)
    assert (local.hit & (local.h < -0.59)).any() and (~local.hit).any()
    result["atlas"] = dict(
        shape=list(hm.h.shape),
        max_abs=float((local.h - hm.h).abs().max()),
        pit_nodes=int((local.hit & (local.h < -0.59)).sum()),
        no_hit_nodes=int((~local.hit).sum()),
        **atlas.replay_geometry(),
    )
    hm.build_support_field()
    poses = samples.clone()
    origins = poses.new_tensor(atlas.origins)[
        torch.arange(len(poses), device=device) % 6, :2
    ]
    poses[:, :2] = origins + 4 + poses[:, :2] * 2
    poses[:4, 0] = poses.new_tensor([7.999, 8.001, 9.999, 10.001])
    poses[:, 4:6] = poses[:, :2] + 0.25 * poses[:, 4:6]
    poses[:, 7:9] = poses[:, :2] + 0.25 * poses[:, 7:9]
    result["course"] = compare(
        local, TerrainFeatures(hm, device), poses, result["tolerance_abs"]
    )
    result["poses"] = 240
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(
        {
            k: v["jacobian"]["max_abs"]
            for k, v in result.items()
            if isinstance(v, dict) and "jacobian" in v
        }
    )


if __name__ == "__main__":
    main()
