"""Check every local spawn against the compiled G1 collision scene."""

import json
import mujoco
import numpy as np
import torch
from research_a.online.actions import JointTargets
from research_a.online.continuous_course import expand_specs, local_starts
from research_a.online.env import flat_model
from research_a.online.terrain_course import TerrainCourse, stage_specs
from research_a.online.continuous_course import capsule_probes


def main():
    atlas = TerrainCourse(
        expand_specs(stage_specs("D", "train", [11], 1)), pit_floor=True
    )
    device = torch.device("cuda:0")
    origins = torch.as_tensor(atlas.origins, device=device, dtype=torch.float32)
    surface = atlas.lookup(device)
    model = flat_model(terrain=atlas, ground_plane=False)
    data = mujoco.MjData(model)
    data.qpos[:] = model.key("init_state").qpos
    data.qpos[:3] = [0.0, 0.0, 0.78]
    data.qpos[7:] = JointTargets(model, device, tgi_pose=True).default.cpu().numpy()
    mujoco.mj_fwdPosition(model, data)
    probes = capsule_probes(model, data.qpos)
    candidates = (
        local_starts(surface, origins, origins.new_tensor(probes)) + origins[:, None]
    )
    points = candidates.flatten(0, 1)[:, None] + origins.new_tensor(np.asarray(probes))
    clearance = []
    unsupported = 0
    for chunk in points.split(64):
        h, valid = surface.walkable(chunk[..., :2])
        unsupported += int((~valid.all(1)).sum())
        clearance.append(chunk[..., 2] - h)
    gap = torch.cat(clearance).reshape(len(points), 2, -1).amin(-1)
    deepest = 0.0
    touching = penetrating = 0
    for start in candidates.flatten(0, 1).cpu().numpy():
        data.qpos[:3] = start + [0.0, 0.0, 0.78]
        mujoco.mj_fwdPosition(model, data)
        c = data.contact
        world = (model.geom_bodyid[c.geom] == 0).any(1)
        touching += int(world.any())
        dist = float(c.dist[world].min(initial=0.0))
        deepest = min(deepest, dist)
        penetrating += int(dist < 0.0)
    print(
        json.dumps(
            dict(
                tiles=len(origins),
                starts=len(points),
                world_contact_starts=touching,
                penetrating_starts=penetrating,
                deepest_m=deepest,
                unsupported_starts=unsupported,
                min_foot_gap_m=float(gap.min()),
                max_foot_gap_m=float(gap.max()),
            ),
            indent=2,
        )
    )
    if penetrating or unsupported:
        raise RuntimeError("Unsafe local start")


if __name__ == "__main__":
    main()
