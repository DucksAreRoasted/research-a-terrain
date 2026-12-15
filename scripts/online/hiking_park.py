"""Original hiking lines for the interactive park. Dimensions in metres."""

import math

import numpy as np

from research_a.terrains.geometry import Patch, slab


def rock(x, y, rx, ry, z, phase, tilt):
    a = phase + np.arange(7) * (2 * np.pi / 7)
    dx, dy = rx * np.cos(a), ry * np.sin(a)
    return Patch(np.column_stack((x + dx, y + dy, z + tilt * (dx - dy))))


def hiking_tile(lane, tier):
    rng = np.random.default_rng(271 + lane + tier * 6)
    # Full-width flat staging areas, including space to choose a different line.
    parts = [slab(0, 1.3, 0, 8), slab(6.7, 8, 0, 8)]
    add = parts.append
    if lane == 0:
        # A winding bed of small rubble, flanked by slanted basalt outcrops.
        for i in range(12):
            x = 1.3 + 0.45 * i
            center = 4 + (0.35 + tier * 0.35) * math.sin(2 * np.pi * i / 11)
            for j in range(15):
                y = (j + 0.5) * 8 / 15
                h = (0.04, 0.075, 0.10)[tier] * rng.uniform(-0.6, 1)
                add(slab(x, x + 0.45, y - 4 / 15, y + 4 / 15, h))
                if abs(y - center) > (1.1, 0.8, 0.55)[tier] and rng.random() < 0.58:
                    add(
                        rock(
                            x + 0.225,
                            y,
                            0.218,
                            0.25,
                            rng.uniform(0.12, 0.26 + 0.08 * tier),
                            rng.random(),
                            rng.uniform(-0.24, 0.24),
                        )
                    )
    elif lane == 1:
        # Paired flights, separated by a landing. The upper gates shift sideways.
        rise = (0.08, 0.16, 0.23)[tier]
        shift = (0, 0.7, 1.35)[tier]
        parts = [slab(0, 1.6, 0, 8), slab(6.4, 8, 0, 8)]
        add = parts.append
        for j in range(3):
            y = (0, 2.75, 6.15, 8)
            a, b = y[j : j + 2]
            step = rise * (1, 1, 0.72)[j]
            for k in range(6):
                x = 1.6 + k * 0.30
                add(slab(x, x + 0.30, a, b, step * (k + 1)))
                add(slab(8 - x - 0.30, 8 - x, a, b, step * (k + 1)))
            add(slab(3.4, 4.6, a, b, step * 6))
        if shift:
            # Leave a continuous walking surface at the seam between flights.
            for x, low, high in [
                (3.4, 0, 4 + shift - 0.64),
                (4.1, 4 + shift + 0.64, 8),
            ]:
                add(slab(x, x + 0.46, low, high, 6 * rise + 0.37))
    elif lane == 2:
        # Two concentric square trenches with offset crossing stones on one side.
        gap = (0.20, 0.36, 0.55)[tier]
        for a, b in [(0, 0.42), (0.42 + gap, 1.16), (1.16 + gap, 2.7)]:
            u, v = 1.3 + a, 6.7 - a
            if b == 2.7:
                add(slab(u, v, a, 8 - a, 0.05 * tier))
            else:
                add(slab(u, 1.3 + b, a, 8 - a))
                add(slab(6.7 - b, v, a, 8 - a))
                add(slab(1.3 + b, 6.7 - b, a, b))
                add(slab(1.3 + b, 6.7 - b, 8 - b, 8 - a))
                for x in (1.3 + b, 6.7 - b - gap):
                    add(slab(x, x + gap, 5.1, 6.1, 0.06))
    elif lane == 3:
        # Staggered stone islands. A wider line skirts the central channel.
        for i in range(9):
            x = 1.6 + 0.6 * i
            for j in range(9):
                y = 4 + (j - 4) * 0.83 + (0.08 + 0.07 * tier) * (-1) ** i
                if j in (1, 7):
                    add(slab(x - 0.26, x + 0.26, y - 0.34, y + 0.34, 0.06 * (i % 2)))
                else:
                    r = (0.29, 0.25, 0.205)[tier]
                    add(
                        rock(
                            x,
                            y,
                            r,
                            r + 0.065,
                            rng.uniform(0, 0.05 + 0.055 * tier),
                            rng.random(),
                            0.04 * (-1) ** j,
                        )
                    )
    elif lane == 4:
        # Offset boxes with a stepped detour and a direct high ledge.
        add(slab(1.3, 6.7, 0, 8))
        for i in range(4):
            x = 1.42 + 1.34 * i
            for j in range(7):
                if j == (3, 4, 4, 3)[i]:
                    continue
                h = (
                    (0.18, 0.31, 0.45)[tier]
                    if j == 3
                    else rng.uniform(0.08, 0.22 + 0.115 * tier)
                )
                add(
                    slab(
                        x,
                        x + rng.uniform(0.84, 1.2),
                        0.1 + 1.12 * j,
                        1.12 + 1.12 * j,
                        h,
                    )
                )
        add(slab(1.4, 2.4, 3.5, 4.5, (0.10, 0.16, 0.22)[tier]))
    else:
        for j in range(5):
            a, b = j * 1.6, (j + 1) * 1.6
            slope = (0.23, 0.41, 0.60)[tier] * (0.58, 0.83, 1, 0.7, 0.48)[j]
            peak = 1.85 * math.tan(slope)
            start = 1.3 + 0.23 * (j % 3)
            add(slab(1.3, start + 0.15, a, b))
            add(slab(start + 0.15, start + 2, a, b, 0, peak))
            add(slab(start + 2, start + 2.85, a, b, peak))
            add(slab(start + 2.85, start + 4.7, a, b, peak, 0))
            add(slab(start + 4.7, 6.7, a, b))
    return parts


def backdrop(spec):
    """Decorative landscape beyond the playable boundary, hidden in map mode."""
    import mujoco as mj
    import trimesh

    rng = np.random.default_rng(785)
    opts = {"group": 4, "contype": 0, "conaffinity": 0}

    def mountain(name, radius, height, lean):
        mesh = trimesh.creation.cone(radius=radius, height=height, sections=9)
        mesh.vertices[:, 0] += lean * mesh.vertices[:, 2]
        spec.add_mesh(
            name=name, uservert=mesh.vertices.ravel(), userface=mesh.faces.ravel()
        )

    def place(name, xy, z, color):
        spec.worldbody.add_geom(
            type=mj.mjtGeom.mjGEOM_MESH,
            meshname=name,
            pos=[*xy, z],
            rgba=[*color, 1],
            **opts,
        )

    for i in range(5):
        mountain(f"ridge{i}", 11 + i, 8 + 2 * i, (-1) ** i * 0.24)
        mountain(f"fir{i}", 0.6 + i * 0.09, 1.8 + 0.52 * i, 0)

    for axis, edge, length, sign in [
        (0, 0, 62, -1),
        (0, 44, 62, 1),
        (1, 0, 44, -1),
        (1, 62, 44, 1),
    ]:

        def point(s, t, edge=edge, sign=sign, axis=axis):
            xy = [edge + sign * t, s]
            return xy if axis == 0 else xy[::-1]

        spec.worldbody.add_geom(
            type=mj.mjtGeom.mjGEOM_BOX,
            pos=[*point(length / 2, 9), -0.44],
            size=[9, length / 2 + 17, 0.40]
            if axis == 0
            else [length / 2 + 17, 9, 0.40],
            rgba=[0.26, 0.39, 0.26, 1],
            **opts,
        )
        for s in np.arange(-7, length + 10, 6):
            i = rng.integers(5)
            place(f"ridge{i}", point(s, rng.uniform(16, 20)), -1, [0.32, 0.42, 0.49])
        for s in np.arange(0.4, length, 1.65):
            i = rng.integers(5)
            xy = point(s, rng.uniform(1.3, 5))
            place(f"fir{i}", xy, -0.15, [0.09, 0.26 + 0.025 * i, 0.21])
            place(
                f"fir{max(0, i - 1)}",
                xy,
                0.68 + 0.18 * i,
                [0.13, 0.32 + 0.025 * i, 0.25],
            )
