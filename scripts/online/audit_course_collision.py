"""Match all contact pairs and distances before and after indexing the atlas."""

import json
import numpy as np
import torch
import warp as wp
from research_a.online.course_collision import capture
from research_a.online.continuous_course import expand_specs
from research_a.online.terrain_course import TerrainCourse, TerrainG1, stage_specs


def main():
    atlas = TerrainCourse(expand_specs(stage_specs("D", "train", [11], 1)))
    cfg = dict(
        continuous_course=True,
        tgi_pose=True,
        tgi_recipe=True,
        transfer_stage="D",
        checked_starts=True,
        force_head=True,
    )
    e = TerrainG1(len(atlas.tiles), cfg, atlas, max_steps=250, training=True)
    d = e.sim.wp_data

    def contacts():
        rows = []
        for j in range(64):
            e.qpos[:] = e.initial
            e.qpos[:, :3] += e.tile_origins + e.local_starts[:, j]
            e.qpos[:, 2] -= 0.03
            e.qpos[:, 0] += (j % 5 - 2) * 0.045
            torch.cuda.synchronize()
            e.sim.forward()
            wp.synchronize()
            n = int(d.nacon.numpy()[0])
            assert n < d.naconmax
            a = np.column_stack(
                [
                    np.full(n, j),
                    d.contact.worldid.numpy()[:n],
                    d.contact.geom.numpy()[:n],
                    d.contact.dist.numpy()[:n],
                ]
            )
            rows.append(a)
        all_rows = np.concatenate(rows)
        return all_rows[np.lexsort(all_rows.T[::-1])]

    ref = contacts()
    capture(e.sim, e.model)
    actual = contacts()
    assert len(ref) > 0
    np.testing.assert_array_equal(ref[:, :4], actual[:, :4])
    np.testing.assert_allclose(ref[:, 4], actual[:, 4], atol=1e-6, rtol=0)
    print(
        json.dumps(
            dict(
                poses=len(atlas.tiles) * 64,
                contacts=len(ref),
                max_distance_delta_m=float(abs(ref[:, 4] - actual[:, 4]).max()),
            )
        )
    )


if __name__ == "__main__":
    main()
