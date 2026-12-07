"""Seeded G1 terrain tiles shared by MJCF and Isaac Lab's mesh callback."""

import argparse
from dataclasses import dataclass
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

KINDS = ("random_rough", "stairs", "gaps", "stepping_stones", "random_boxes", "slopes_ridges")
SIZE = (6.0, 3.0)
BOTTOM = -0.60


@dataclass(frozen=True)
class CourseConfig:
    kind: str
    difficulty: float = 0.5
    seed: int = 7
    size: tuple[float, float] = SIZE
    profile: str = "baseline"


@dataclass
class Patch:
    """Convex CCW footprint with a planar top and vertical sides."""

    top: np.ndarray
    box: bool = False

    def mesh(self):
        import trimesh

        n = len(self.top)
        base = self.top.copy()
        base[:, 2] = BOTTOM
        faces = []
        for i in range(1, n - 1):
            faces.extend([(0, i, i + 1), (n, n + i + 1, n + i)])
        for i in range(n):
            j = (i + 1) % n
            faces.extend([(i, i + n, j + n), (i, j + n, j)])
        return trimesh.Trimesh(np.vstack((self.top, base)), faces, process=False)


def slab(x0, x1, y0, y1, h0=0.0, h1=None):
    h1 = h0 if h1 is None else h1
    return Patch(np.array([(x0, y0, h0), (x1, y0, h1), (x1, y1, h1), (x0, y1, h0)]), h0 == h1)


def generate(cfg):
    """Return patches in Isaac Lab tile coordinates, and a flat reset origin."""
    length, width = cfg.size
    d = cfg.difficulty
    if cfg.kind not in KINDS or not 0 <= d <= 1:
        raise ValueError("Unknown terrain kind or difficulty outside [0, 1]")
    if not np.all(np.isfinite(cfg.size)) or length < 4 or width < 1.6:
        raise ValueError("Course size must be at least 4.0 by 1.6 metres")
    if cfg.profile == "library_v1":
        from terrain_library import generate_patch
        return generate_patch(cfg)
    if cfg.profile != "baseline":
        raise ValueError(f"Unknown terrain profile {cfg.profile}")
    rng = np.random.default_rng(cfg.seed)
    start, end = 1.4, length - 0.8
    spawn = np.array([0.65, width / 2, 0.0])
    parts = [slab(0, start, 0, width), slab(end, length, 0, width)]
    if cfg.kind == "random_rough":
        x = np.linspace(start, end, 1 + int(np.ceil((end - start) / 0.24)))
        y = np.linspace(0, width, 1 + int(np.ceil(width / 0.24)))
        z = rng.uniform(-1.0, 1.0, (len(x), len(y))) * (0.018 + 0.082 * d)
        z[[0, -1]] = 0
        nodes = np.dstack((*np.meshgrid(x, y, indexing="ij"), z))
        for i in range(len(x) - 1):
            for j in range(len(y) - 1):
                a, b, c, e = nodes[i, j], nodes[i + 1, j], nodes[i + 1, j + 1], nodes[i, j + 1]
                parts.extend([Patch(np.array([a, b, c])), Patch(np.array([a, c, e]))])
    elif cfg.kind == "stairs":
        n = max(1, int((end - start) / 0.72))
        bounds = np.linspace(start, end, 2 * n + 1)
        for i, (x0, x1) in enumerate(zip(bounds[:-1], bounds[1:])):
            h = min(i + 1, 2 * n - i) * (0.04 + 0.12 * d)
            parts.append(slab(x0, x1, 0, width, h))
    elif cfg.kind == "gaps":
        n = max(1, round((end - start) / 1.25))
        bounds = np.linspace(start, end, n + 1)
        gap = 0.10 + 0.32 * d
        for x0, x1 in zip(bounds[:-1], bounds[1:]):
            mid = (x0 + x1) / 2
            parts.extend([slab(x0, mid - gap / 2, 0, width), slab(mid + gap / 2, x1, 0, width)])
    elif cfg.kind == "stepping_stones":
        nx = max(2, round((end - start) / 0.46))
        ny = max(3, 2 * int(width / 0.9) + 1)
        dx, dy = (end - start) / nx, width / ny
        gap = 0.065 + 0.14 * d
        for i in range(nx):
            for j in range(ny):
                x = start + (i + 0.5) * dx + rng.uniform(-0.12, 0.12) * gap
                y = (j + 0.5) * dy + rng.uniform(-0.12, 0.12) * gap
                hx, hy = (dx - gap) / 2, (dy - gap) / 2
                parts.append(slab(x - hx, x + hx, y - hy, y + hy, rng.uniform(-0.03, 0.06) * d))
    elif cfg.kind == "random_boxes":
        parts.append(slab(start, end, 0, width))
        nx, ny = max(2, int((end - start) / 0.60)), max(2, int(width / 0.62))
        dx, dy = (end - start) / nx, width / ny
        for i in range(nx):
            for j in range(ny):
                if rng.random() < 0.25:
                    continue
                x = start + (i + rng.uniform(0.4, 0.6)) * dx
                y = (j + rng.uniform(0.4, 0.6)) * dy
                hx, hy = rng.uniform(0.18, 0.37, 2) * [dx, dy]
                parts.append(slab(x - hx, x + hx, y - hy, y + hy, rng.uniform(0.4, 1.0) * (0.05 + 0.22 * d)))
    else:
        bounds = np.linspace(start, end, 5)
        height = (bounds[1] - start) * np.tan(np.deg2rad(6 + 18 * d))
        levels = [0, height, 0, 0.72 * height, 0]
        for i in range(4):
            parts.append(slab(bounds[i], bounds[i + 1], 0, width, levels[i], levels[i + 1]))
    return parts, spawn


def numbers(values):
    return " ".join(format(v, ".10g") for v in np.ravel(values))


def atlas_tiles(cfg):
    """Six parallel lanes with three consecutive difficulty levels along +x."""
    length, width = cfg.size
    for row, factor in enumerate((0.0, 0.5, 1.0)):
        for lane, kind in enumerate(KINDS):
            tile = CourseConfig(kind, cfg.difficulty * factor, cfg.seed, cfg.size)
            yield tile, row, np.array([row * length, lane * width, 0.])


def append_course(root, cfg, *, offset=(0., 0., 0.), prefix="terrain"):
    """Place a tile or the combined atlas with its first spawn at the origin."""
    if cfg.kind == "atlas":
        names = []
        for tile, row, origin in atlas_tiles(cfg):
            names.extend(append_course(root, tile, offset=origin, prefix=f"terrain_{tile.kind}_{row}"))
            ET.SubElement(root.find("worldbody"), "site", name=f"spawn_{tile.kind}_{row}",
                          pos=numbers(origin), size="0.015", group="4", rgba="0 0 0 0")
        return names
    parts, spawn = generate(cfg)
    return append_patches(root, parts, spawn - offset, prefix)


def append_patches(root, parts, spawn, prefix):
    asset = root.find("asset")
    if asset is None:
        asset = ET.SubElement(root, "asset")
    world = root.find("worldbody")
    names = []
    for i, part in enumerate(parts):
        name = f"{prefix}_{i:04}"
        names.append(name)
        top = part.top - spawn
        shade = np.clip(0.48 + top[:, 2].mean() * 0.75, 0.32, 0.84)
        attrs = dict(name=name, rgba=numbers([shade * 0.82, shade, shade * 0.92, 1]))
        if part.box:
            lo, hi = top.min(axis=0), top.max(axis=0)
            lo[2] = BOTTOM
            attrs.update(type="box", pos=numbers((lo + hi) / 2), size=numbers((hi - lo) / 2))
        else:
            mesh = part.mesh()
            center = mesh.vertices.mean(axis=0)
            ET.SubElement(
                asset, "mesh", name=name, vertex=numbers(mesh.vertices - center), face=numbers(mesh.faces)
            )
            attrs.update(type="mesh", mesh=name, pos=numbers(center - spawn))
        ET.SubElement(world, "geom", attrs)
    return names


def terrain_xml(cfg):
    root = ET.Element("mujoco", model=cfg.kind)
    ET.SubElement(root, "worldbody")
    append_course(root, cfg)
    return ET.tostring(root, encoding="unicode")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/terrains"))
    parser.add_argument("--atlas", action="store_true", help="Export one map with six lanes and three levels")
    parser.add_argument("--difficulty", type=float, help="Tile difficulty, or maximum difficulty for an atlas")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    difficulty = args.difficulty if args.difficulty is not None else (1.0 if args.atlas else 0.5)
    for kind in (("atlas",) if args.atlas else KINDS):
        cfg = CourseConfig(kind, difficulty, args.seed)
        (args.output / f"{kind}.xml").write_text(terrain_xml(cfg))
