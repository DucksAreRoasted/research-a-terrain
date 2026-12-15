"""Indexed 8 m training terrain, with level zero reserved for omni starts."""

import math

import numpy as np

from research_a.terrains.geometry import slab


def terrain(cfg, d):
    rng = np.random.default_rng(cfg.seed)
    spawn = np.array([0.3, 4.0, 0.0])
    if d == 0:
        return [slab(0, 8, 0, 8)], spawn
    parts = [slab(0, 1.6, 0, 8), slab(6.4, 8, 0, 8)]
    add = parts.append
    if cfg.kind == "random_rough":
        # A curved shallow trail through broken ground.
        for i in range(12):
            x = 1.6 + i * 0.4
            center = 4 + 0.6 * math.sin(i * 0.6)
            for j in range(15):
                y = j * 8 / 15
                h = d * rng.uniform(-0.08, 0.1)
                if abs(y + 4 / 15 - center) > 0.8 and rng.random() < 0.25:
                    h += 0.15 * d
                add(slab(x, x + 0.4, y, y + 8 / 15, h))
    elif cfg.kind == "stairs":
        rise = 0.045 + 0.185 * d
        for a, b, mul in [(0, 2.9, 0.75), (2.9, 5.1, 1), (5.1, 8, 0.65)]:
            for k in range(6):
                x = 1.6 + 0.30 * k
                z = rise * mul * (k + 1)
                add(slab(x, x + 0.3, a, b, z))
                add(slab(7.7 - x, 8 - x, a, b, z))
            add(slab(3.4, 4.6, a, b, 6 * rise * mul))
    elif cfg.kind == "gaps":
        gap = 0.05 + 0.45 * d
        side = rng.choice([-1, 1])
        for a, b in [(0, 0.42), (0.42 + gap, 1.24)]:
            add(slab(1.6 + a, 1.6 + b, a, 8 - a))
            add(slab(6.4 - b, 6.4 - a, a, 8 - a))
            for y in (a, 8 - b):
                add(slab(1.6 + b, 6.4 - b, y, y + b - a))
            for x in (1.6 + b, 6.4 - b - gap):
                c = 4 + side * (0.45 + 0.4 * d)
                add(slab(x, x + gap, c - 0.4, c + 0.4, 0.07 * d))
        add(slab(2.84 + gap, 5.16 - gap, 1.24 + gap, 6.76 - gap, 0.12 * d))
    elif cfg.kind == "stepping_stones":
        # Independent phase per strip; trim the end stones to the boundaries.
        gap = (0.02 + 0.18 * d) * rng.uniform(0.90, 1.08)
        width = 0.60 - 0.30 * d
        n = round(8 / (width + gap))
        for j in range(n):
            y = j * 8 / n + gap / 2
            x = 1.6 - rng.random() * width
            while x < 6.4:
                w = width * rng.uniform(0.9, 1.1)
                lo, hi = max(1.6, x), min(6.4, x + w)
                if hi - lo > 0.045:
                    add(slab(lo, hi, y, y + 8 / n - gap, rng.uniform(-0.05, 0.05) * d))
                x += w + gap
    elif cfg.kind == "random_boxes":
        add(slab(1.6, 6.4, 0, 8))
        side = rng.choice([-1, 1])
        for i in range(4):
            x = 1.65 + 1.2 * i
            for j in range(7):
                if j == 3 + side * (1 if i in (1, 2) else 0):
                    continue
                h = 0.04 + d * (0.41 if j == 3 else rng.uniform(0.05, 0.35))
                add(
                    slab(
                        x,
                        x + rng.uniform(0.80, 1.10),
                        0.1 + 1.12 * j,
                        1.12 + 1.12 * j,
                        h,
                    )
                )
    elif cfg.kind == "slopes_ridges":
        for j in range(5):
            a, b = 1.6 * j, 1.6 * (j + 1)
            z = 1.8 * math.tan((0.06 + 0.54 * d) * (0.6, 0.8, 1, 0.72, 0.52)[j])
            x = 3.4 + 0.25 * (j % 3)
            add(slab(1.6, x, a, b, 0, z))
            add(slab(x, x + 0.60, a, b, z))
            add(slab(x + 0.60, 6.4, a, b, z, 0))
    else:
        raise ValueError(cfg.kind)
    return parts, spawn
