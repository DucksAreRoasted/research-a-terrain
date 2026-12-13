"""Shared terrain primitives and MJCF serialization."""
import xml.etree.ElementTree as ET
from dataclasses import dataclass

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
    bottom: float = BOTTOM

    def mesh(self):
        import trimesh

        n = len(self.top)
        base = self.top.copy()
        base[:, 2] = self.bottom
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


def numbers(values):
    return " ".join(format(v, ".10g") for v in np.ravel(values))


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
            lo[2] = part.bottom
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
