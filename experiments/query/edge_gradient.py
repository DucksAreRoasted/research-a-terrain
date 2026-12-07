"""Paired 10 Hz edge audit. Run with python -m experiments.query.edge_gradient."""

import itertools
import json
import platform
from time import perf_counter_ns

import numpy as np
import warp as wp
from scipy.ndimage import gaussian_filter

from experiments.query.verify import metrics
from research_a.perception.frames import heading
from research_a.replay.snapshots import OUT
from research_a.terrain_query.query import GRID, PITCH, Terrain, patch_offsets
from research_a.terrains.geometry import KINDS, CourseConfig
from research_a.terrains.surface import Surface

THRESHOLD = 0.05
MIN_MASS = 0.05
CENTERS = np.array([[0.34, 0.12], [0.34, -0.12], [0.567, 0.127], [0.567, -0.113]])
OFF = patch_offsets().reshape(-1, 2)
# Hard source, surrogate source. A-prefixed controls keep the protected forward.
GROUPS = {
    "A": "AA",
    "B": "BB",
    "C": "NB",
    "D": "ND",
    "E": "NE",
    "AC": "AB",
    "AD": "AD",
    "AE": "AE",
}
BINS = [0, 0.02, 0.06, 0.12, 0.18, np.inf]


def maps(z, valid):
    valid = valid & np.isfinite(z)
    clean = np.where(valid, z, 0.0).astype(float)
    layers, masks = [], []
    for sigma in (1, 3, 6):
        mass = gaussian_filter(valid.astype(float), sigma, mode="constant")
        layers.append(gaussian_filter(clean, sigma, mode="constant") / (mass + 1e-12))
        masks.append(mass >= MIN_MASS)
    count = np.sum(masks, axis=0)
    mean = np.sum(np.where(masks, layers, 0.0), axis=0) / np.maximum(1, count)
    return {
        "A": Terrain(z, valid),
        "B": Terrain(z, valid, max_jump_m=1e6),
        "D": Terrain(layers[1], masks[1], max_jump_m=1e6),
        "E": Terrain(mean, count > 0, max_jump_m=1e6),
    }


def nearest(m, xy):
    # Ties go to the larger index. Never search past a missing nearest node.
    inside = ((xy >= GRID[0, 0]) & (xy <= GRID[-1, -1])).all(1)
    ij = np.floor((xy - GRID[0, 0]) / PITCH + 0.5 + 1e-10).astype(int)
    idx = tuple(ij.clip(0, np.array(GRID.shape[:2]) - 1).T)
    return np.where(inside & m.mask.numpy()[idx], m.z.numpy()[idx], np.nan)


def evaluate(ms, xy, group, window=False):
    """VJP of the proxy seeded only where both hard and proxy queries exist."""
    hard, soft = GROUPS[group]
    start = perf_counter_ns()
    q = wp.array(xy, dtype=wp.vec2, device="cpu", requires_grad=True)
    with wp.Tape() as tape:
        z, ok = ms[soft].query_wp(q)
    if hard == "N":
        h = nearest(ms["A"], xy)
    elif hard == soft:
        h = z.numpy().copy()
    else:
        h = ms[hard].query_wp(q)[0].numpy().copy()
    use = np.isfinite(h) & ok.numpy()
    seed = wp.array(use.astype("f"), dtype=float, device="cpu")
    mid = perf_counter_ns()
    tape.backward(grads={z: seed})
    g = q.grad.numpy().copy()
    if window:
        g = g.reshape(-1, 49, 2).sum(1)
    end = perf_counter_ns()
    if not window and (np.any(g[~use]) or not np.isfinite(g).all()):
        raise ArithmeticError("Gradient leakage or non-finite gradient")
    return h, g, use, np.array([mid - start, end - mid]) / 1000


def edges(surface):
    """Unique top polygon segments, excluding coplanar seams and outer walls."""
    segments = set()
    for part in surface.parts:
        v = part.top[:, :2] - surface.spawn[:2]
        for a, b in zip(v, np.roll(v, -1, axis=0)):
            segments.add(tuple(sorted([tuple(a), tuple(b)])))
    ab = np.array(sorted(segments))
    a, b = ab[:, 0], ab[:, 1]
    mid = (a + b) / 2
    normal = (b - a)[:, ::-1] * [1, -1]
    normal /= np.linalg.norm(normal, axis=1)[:, None]
    z = surface.sample(
        mid[:, None, :]
        + normal[:, None, :] * np.array([-0.002, -0.001, 0.001, 0.002])[None, :, None]
    )
    jump = z[:, 2] - z[:, 1]
    hole = np.isnan(z[:, 1]) ^ np.isnan(z[:, 2])
    step = abs(jump) > 0.005
    crease = abs(z[:, 3] - z[:, 2] - z[:, 1] + z[:, 0]) > 1e-8
    keep = (hole | step | crease) & surface.zone(mid)
    sign = np.where(hole, np.where(np.isfinite(z[:, 2]), 1, -1), np.sign(jump))
    # No unique ascent normal at a continuous crease or at a void.
    return (
        a[keep],
        b[keep],
        normal[keep] * np.where(step[keep], sign[keep], 1)[:, None],
        step[keep],
        hole[keep],
    )


def probes(edge, pose, basis, fixed):
    a, b, n, step, hole = edge
    near = (
        np.linalg.norm(
            np.maximum(
                np.minimum(a, b) - pose[:2],
                np.maximum(pose[:2] - np.maximum(a, b), 0),
            ),
            axis=1,
        )
        < 2.2
    )
    a, b, n, step, hole = (x[near] for x in edge)
    if not len(a):
        return (
            fixed,
            np.full(len(fixed), np.inf),
            np.zeros_like(fixed),
            np.zeros(len(fixed), int),
        )
    delta = b - a
    # Project a point 45 cm ahead onto each segment, keeping clear of corners.
    t = ((pose[:2] + 0.45 * basis[0] - a) * delta).sum(1) / (delta**2).sum(1)
    base = a + delta * t.clip(0.15, 0.85)[:, None]
    sweep = (
        base[:, None, :]
        + n[:, None, :] * np.arange(-18, 19)[None, :, None] * 0.01
        - pose[:2]
    ) @ basis.T
    sweep = sweep[((sweep >= GRID[0, 0]) & (sweep <= GRID[-1, -1])).all(2)]
    xy = np.vstack([fixed, sweep])
    r = xy @ basis + pose[:2]
    # Cull distant segments for the distance matrix, using the query box.
    close = (
        (np.maximum(a, b) >= r.min(0) - 0.20) & (np.minimum(a, b) <= r.max(0) + 0.20)
    ).all(1)
    if not close.any():
        return xy, np.full(len(xy), np.inf), np.zeros_like(xy), np.zeros(len(xy), int)
    a, delta, n, step, hole = (x[close] for x in (a, delta, n, step, hole))
    v = r[:, None, :] - a
    f = (v * delta).sum(2) / (delta**2).sum(1)
    dist2 = ((v - f.clip(0, 1)[:, :, None] * delta) ** 2).sum(2)
    j = dist2.argmin(1)
    d = np.sqrt(dist2[np.arange(len(xy)), j])
    ref = (n[j] @ basis.T) * step[j, None]
    return xy, d, ref, np.where(step[j], 1, np.where(hole[j], 2, 3))


def summarize(h, g, use, truth, ref, distance):
    stats = metrics(h, truth)
    valid = np.isfinite(h)
    norm = np.linalg.norm(g, axis=1)
    active = norm > THRESHOLD
    direction = (norm > 0) & (np.linalg.norm(ref, axis=1) > 0)
    cos = (g[direction] * ref[direction]).sum(1) / norm[direction]
    on_surface = active & np.isfinite(truth)
    directed = direction & active
    stats.update(
        active_pct=100 * int(on_surface.sum()) / stats["solid"]
        if stats["solid"]
        else None,
        active_cosine=float(cos[active[direction]].mean()) if directed.any() else None,
        directed=int(directed.sum()),
        active_distance_p90_cm=float(np.percentile(distance[on_surface], 90) * 100)
        if on_surface.any() and np.isfinite(distance[on_surface]).all()
        else None,
        over5_pct=100 * stats["over5"] / stats["paired"] if stats["paired"] else None,
        false_pct=100 * stats["false_height"] / stats["void"]
        if stats["void"]
        else None,
        valid=int(valid.sum()),
        proxy_missing=int((valid & ~use).sum()),
        zero=int((valid & (norm == 0)).sum()),
        active=int(active.sum()),
        active_solid=int((active & np.isfinite(truth)).sum()),
        nonfinite=int((~np.isfinite(norm)).sum()),
        directions=len(cos),
        cosine=float(cos.mean()) if len(cos) else None,
        norm_p95_p99_max=np.percentile(norm[valid], [95, 99, 100]).tolist()
        if valid.any()
        else None,
    )
    return stats


def run(kind):
    data = dict(np.load(OUT / f"{kind}.npz"))
    surface = Surface(CourseConfig(**json.loads(str(data["course"]))))
    edge = edges(surface)
    rows, pre, times = [], [], {k: [] for k in GROUPS}
    for i, pose in enumerate(data["truth_pose"]):
        basis = heading(pose)[1]
        start = perf_counter_ns()
        ms = maps(data["height"][i], data["valid"][i])
        pre.append((perf_counter_ns() - start) / 1000)
        m = ms["A"]
        windows = (CENTERS[:, None, :] + OFF).reshape(-1, 2)
        fixed = np.vstack(
            [
                m.query_pelvis().xy.reshape(-1, 2),
                m.query_feet(data["feet"][i], data["yaw"][i]).xy.reshape(-1, 2),
                windows,
            ]
        )
        assert len(fixed) == 261
        xy, d, ref, etype = probes(edge, pose, basis, fixed)
        world = xy @ basis + pose[:2]
        result = {}
        for k in GROUPS:
            h, g, use, _ = evaluate(ms, xy, k)
            result[k] = (h, g, use)
            times[k].append(evaluate(ms, windows, k, True)[3])
        for k, base in [("D", "C"), ("E", "C"), ("AC", "A"), ("AD", "A"), ("AE", "A")]:
            np.testing.assert_array_equal(result[k][0], result[base][0])
        rows.append(
            (
                world,
                np.full(len(xy), pose[2]),
                d,
                ref,
                etype,
                np.arange(len(xy)),
                result,
            )
        )
    world, z, d, ref, etype, index = [np.concatenate(x) for x in list(zip(*rows))[:-1]]
    truth = surface.sample(world) - z
    zone = surface.zone(world)
    sweep = zone & (index >= 261)
    selections = {
        "all_fixed": index < 261,
        "fixed": zone & (index < 261),
        "aligned": zone & (index >= 65) & (index < 163),
        "shifted": zone & (index >= 163) & (index < 261),
        "sweep": sweep,
        "jump": sweep & (etype == 1),
        "void_edge": sweep & (etype == 2),
        "crease": sweep & (etype == 3),
    }
    for lo, hi in itertools.pairwise(BINS):
        selections[f"cm_{round(lo * 100)}"] = sweep & (d >= lo - 1e-9) & (d < hi - 1e-9)
    report = {
        "frames": len(rows),
        "precompute_us_median": float(np.median(pre)),
        "groups": {},
    }
    for k in GROUPS:
        h, g, use = map(np.concatenate, zip(*(row[-1][k] for row in rows)))
        stats = {
            name: summarize(h[s], g[s], use[s], truth[s], ref[s], d[s])
            for name, s in selections.items()
        }
        base = np.concatenate([row[-1]["A"][0] for row in rows])
        for label, sel in selections.items():
            stats[label]["new_false_vs_A"] = int(
                (sel & ~np.isfinite(truth) & np.isfinite(h) & ~np.isfinite(base)).sum()
            )
        stats["window_us_median"] = np.median(times[k], axis=0).tolist()
        report["groups"][k] = stats
    print(kind, len(rows), int(sweep.sum()), flush=True)
    return report


def synthetic():
    x, y = GRID.transpose(2, 0, 1)
    plane = 0.2 * x - 0.1 * y
    scenes = {
        "plane": plane,
        "step": np.where(x >= 0, 0.15, 0.0),
        "trench": np.where(abs(x) < 0.04, np.nan, 0.0),
        "missing": np.where((x >= 0) & (y >= 0), np.nan, plane),
    }
    audit = {}
    eps = 0.001
    for name, z in scenes.items():
        ms = maps(z, np.isfinite(z))
        centers = np.array([[-0.053, 0.047], [0.007, 0.047], [0.087, -0.053]])
        points = (centers[:, None, :] + OFF).reshape(-1, 2)
        knots = np.array([[0.0, 0.04], [-0.02, 0.04], [-0.04, 0.04], [0.04, 0.04]])
        audit[name] = {}
        for k, (hard, soft) in GROUPS.items():
            _h, g, use, _ = evaluate(ms, points, k)
            # Each window uses a fixed loss mask for the central difference.
            m = ms[soft]
            plus, minus = [
                m.query(points[:, None, :] + s * eps * np.eye(2)).height
                for s in (1, -1)
            ]
            fd = np.where(use[:, None], (plus - minus) / (2 * eps), 0.0)
            np.testing.assert_allclose(g, fd, atol=3e-4, rtol=0)
            c = wp.array(centers, dtype=wp.vec2, device="cpu", requires_grad=True)
            yaw = wp.zeros(len(centers), dtype=float, device="cpu")
            with wp.Tape() as tape:
                out, ok = m.query_patch_wp(c, yaw)
            assert np.all(ok.numpy()[use])
            tape.backward(
                grads={out: wp.array(use.astype("f") / 49, dtype=float, device="cpu")}
            )
            center_fd = fd.reshape(-1, 49, 2).mean(1)
            np.testing.assert_allclose(c.grad.numpy(), center_fd, atol=3e-4, rtol=0)
            # One-sided derivatives at knots, including undefined sides.
            kh, kg, _, _ = evaluate(ms, knots, k)
            kz = m.query(knots).height
            sides = []
            for sign in (-1, 1):
                shifted = knots + [sign * eps, 0.0]
                diff = (m.query(shifted).height - kz) / (sign * eps)
                other = evaluate(ms, shifted, k)[0]
                sides.append(
                    {
                        "proxy_dx": [
                            float(v) if np.isfinite(v) else None for v in diff
                        ],
                        "hard_dx": [
                            float(v) if np.isfinite(v) else None
                            for v in (other - kh) / (sign * eps)
                        ],
                        "mask_switches": int(
                            (np.isfinite(other) != np.isfinite(kh)).sum()
                        ),
                    }
                )
            audit[name][k] = {
                "points": int(use.sum()),
                "point_max": float(abs(g - fd).max()),
                "center_max": float(abs(c.grad.numpy() - center_fd).max()),
                "knot_ad_dx": kg[:, 0].tolist(),
                "sides": sides,
            }
    return audit


def main():
    audit = synthetic()
    report = {
        "threshold": THRESHOLD,
        "min_mass": MIN_MASS,
        "device": "Warp CPU synchronous",
        "cpu": platform.processor() or platform.machine(),
        "warp": wp.__version__,
        "window_batch": 196,
        "centers": CENTERS.tolist(),
        "synthetic": audit,
        "terrains": {kind: run(kind) for kind in KINDS},
    }
    (OUT / "edge_gradient.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
