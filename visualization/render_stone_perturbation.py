"""Render first certified voids against the true MuJoCo pose and collision geometry."""

import csv
import json

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from experiments.edges.stone_edge_audit import DepthView
from experiments.edges.stone_perturbation import (
    OUT,
    YAW_DEG_PER_MM,
    recorded_trajectory,
)
from experiments.mapping.hover_audit import upper_scene
from research_a.simulation.sensors import MOUNT, camera_rays, yaw_rotation
from research_a.terrains.generator import terrain_xml
from research_a.terrains.library import patch_config
from research_a.terrains.surface import Surface

FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
INK = "#203841"
DARK = (33, 47, 62)
STONE = (95, 149, 132)
RED = (218, 56, 69)
GOLD = (244, 187, 65)


def supporting_views(s, event, surface):
    ranges = np.load(OUT / "clean_ranges.npy", mmap_mode="r")
    t, xyz, yaw = recorded_trajectory()
    rate, sigma = s["rate_mm_s"], s["range_sigma_mm"]
    rng = np.random.default_rng(s["noise_seed"])
    p = np.r_[event["estimated_xy_m"], event["assigned_height_m"]]
    rays = camera_rays()
    hits = []
    for j in range(event["frame"] + 1):
        im = ranges[j]
        if sigma:
            im = im + sigma * 0.001 * rng.standard_normal(im.shape)
        step = int(np.floor(t[j] * 50 + 1e-8))
        if step < event["step"] - 100:
            continue
        rot = yaw_rotation(yaw[j] + np.deg2rad(t[j] * rate * YAW_DEG_PER_MM))
        pos = xyz[j] + np.array([0.0, t[j] * rate * 0.001, 0.0])
        local = MOUNT + rays * im[..., None]
        world = local @ rot.T + pos
        planar = (world[..., :2] - pos[:2]) @ rot[:2, :2]
        ok = (
            (im > 0.05)
            & (im < 4)
            & (planar[..., 0] >= 0)
            & (planar[..., 0] < 3)
            & (abs(planar[..., 1]) < 1.5)
        )
        view = DepthView(local, ok, rot, pos, step, 0.003, 0.05)
        if view.padded_evidence(p[None, :])[0]:
            physical = ((p - pos) @ rot) @ yaw_rotation(yaw[j]).T + xyz[j]
            hits.append(
                {
                    "time_s": float(t[j]),
                    "step": step,
                    "true_world_xy_m": physical[:2].tolist(),
                    "query_offset_mm": float(
                        np.linalg.norm(physical[:2] - event["true_xy_m"]) * 1000
                    ),
                    "on_stone": bool(
                        np.isfinite(surface.sample(physical[None, :2])[0])
                    ),
                }
            )
    assert hits
    return hits


def first_map(s, kind, dest, title):
    rate, sigma, seed = s["rate_mm_s"], s["range_sigma_mm"], s["noise_seed"]
    stem = f"d{rate:g}_n{sigma:g}_s{seed}"
    event = s["first"][kind]
    with np.load(OUT / f"{stem}_{kind}.npz") as a:
        data = dict(a)
    j, step = int(data["frame"]), event["step"]
    side, i, k = data["index"]
    point = data["gt_xy"][side, i, k]
    height = data["height"][side, i, k]
    assert data["allowed"][side, i, k] and np.isnan(data["truth"][side, i, k])
    cfg = patch_config("test", 9, 3)
    model = mujoco.MjModel.from_xml_string(terrain_xml(cfg))
    state = mujoco.MjData(model)
    mujoco.mj_forward(model, state)
    ray = mujoco.mj_ray(
        model,
        state,
        np.r_[point, 1.0],
        np.array([0.0, 0.0, -1.0]),
        None,
        True,
        -1,
        np.zeros(1, np.int32),
    )
    assert ray < 0
    surface = Surface(cfg)
    nearest = []
    for p in surface.parts:
        top = p.top[:, :2] - surface.spawn[:2]
        nearest.append(point.clip(top.min(axis=0), top.max(axis=0)))
    edge = min(nearest, key=lambda p: np.linalg.norm(p - point))
    dist = np.linalg.norm(edge - point)
    # Symmetric close-up aligned to foot-window axes, with continuous collision truth.
    size = 220
    span = max(0.0005, dist * 6)
    center = (edge + point) / 2
    v = (size / 2 - np.arange(size) - 0.5) * span / size
    lv = np.stack(np.meshgrid(v, v, indexing="ij"), axis=-1)
    basis = yaw_rotation(data["yaw"])[:2, :2].T
    zoom = np.isfinite(surface.sample(center + lv @ basis))

    def pix(p):
        f, l = (p - center) @ basis.T
        return (size / 2 - l * size / span, size / 2 - f * size / span)

    robot = mujoco.MjModel.from_xml_string(upper_scene(cfg))
    state = mujoco.MjData(robot)
    pos, angle = data["xyz"], data["yaw"]
    state.qpos[:7] = [*pos, np.cos(angle / 2), 0, 0, np.sin(angle / 2)]
    mujoco.mj_forward(robot, state)
    camera = mujoco.MjvCamera()
    camera.distance, camera.elevation, camera.azimuth = 3.25, -36, 115
    camera.lookat[:] = [pos[0] + 0.15, pos[1], 0.5]
    robot.vis.headlight.ambient[:] = 0.45
    with mujoco.Renderer(robot, height=320, width=418) as renderer:
        renderer.update_scene(state, camera=camera)
        scene = renderer.scene
        dot = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(
            dot,
            mujoco.mjtGeom.mjGEOM_SPHERE,
            np.array([0.018] * 3),
            np.r_[point, height],
            np.eye(3).ravel(),
            np.array([1, 0.1, 0.15, 1], np.float32),
        )
        scene.ngeom += 1
        scene_image = Image.fromarray(renderer.render())
    fig = Image.new("RGB", (1208, 520), "#f6f5ef")
    draw = ImageDraw.Draw(fig)
    fonts = {s: ImageFont.truetype(FONT, s) for s in (16, 18, 20, 24, 27)}

    def label(x, y, txt, size=18):
        draw.text((x, y), txt, font=fonts[size], fill=INK)

    label(18, 10, title, 27)
    label(
        18,
        54,
        f"{float(data['t']):.2f} s    第 {j + 1} 帧（索引 {j}）    控制步 {step}    {'左' if side == 0 else '右'}脚窗    横漂 {rate:g} mm/s    航向漂移 {rate * 0.025:g}°/s    深度 σ {sigma:g} mm",
        20,
    )
    label(18, 96, "MuJoCo 真值位姿", 20)
    fig.paste(scene_image, (18, 132))
    xx = [458, 710, 962]
    for x, text in zip(xx, ("自适应规则放行区", "石面真值", "误判点处的石边放大")):
        label(x, 96, text, 20)
    ok = data["allowed"][side]
    truth = np.isfinite(data["truth"][side])
    bad = ok & ~truth & data["zone"][side]
    for idx, mask in enumerate((ok, truth)):
        colors = np.where(mask[..., None], STONE, DARK).astype("uint8")
        if idx == 0:
            colors[bad] = RED
        tile = Image.fromarray(colors[::-1, ::-1]).resize(
            (size, size), Image.Resampling.NEAREST
        )
        td = ImageDraw.Draw(tile)
        if kind == "sole":
            candidates = np.argwhere(data["sole"][side] & ~data["true_sole"][side])
            rect = next(
                (a, b) for a, b in candidates if a <= i < a + 10 and b <= k < b + 4
            )
            a, b = rect
            td.rectangle(
                (
                    (40 - b - 4) * size / 40,
                    (40 - a - 10) * size / 40,
                    (40 - b) * size / 40 - 1,
                    (40 - a) * size / 40 - 1,
                ),
                outline=GOLD,
                width=2,
            )
        cx = (39.5 - k) * size / 40
        cy = (39.5 - i) * size / 40
        td.ellipse((cx - 7, cy - 7, cx + 7, cy + 7), outline="#ffffff", width=2)
        fig.paste(tile, (xx[idx], 150))
    tile = Image.fromarray(np.where(zoom[..., None], STONE, DARK).astype("uint8"))
    td = ImageDraw.Draw(tile)
    q, b = pix(point), pix(edge)
    td.line([q, b], fill=GOLD, width=2)
    for (x, y), color in ((q, RED), (b, GOLD)):
        td.ellipse((x - 4, y - 4, x + 4, y + 4), fill=color)
    fig.paste(tile, (xx[2], 150))
    label(xx[0], 383, "白圈为同一查询点；深绿为放行或真实石面。", 18)
    label(xx[2], 383, f"图宽 {span * 1000:.2f} mm", 18)
    label(xx[0], 417, f"红点在石边外 {dist * 1000:.3f} mm；真值竖直射线无碰撞。", 20)
    label(18, 465, "场景红点标在地图给出的高度。", 16)
    label(
        xx[0],
        462,
        f"当前累计横漂 {event['drift_mm']:.2f} mm，航向偏差 {event['yaw_drift_deg']:.3f}°。",
        16,
    )
    label(
        xx[0],
        488,
        "脚窗边长 0.8 m，图上为前。放大图中黄色为最近石边。"
        + (" 金框为误放行足底。" if kind == "sole" else ""),
        16,
    )
    fig.save(OUT / (dest + ".png"))
    return dict(
        source=stem,
        kind=kind,
        **event,
        distance_to_edge_mm=dist * 1000,
        supporting_views=supporting_views(s, event, surface),
    )


def summarize():
    rows = [json.loads(p.read_text()) for p in OUT.glob("d*_n*_s*.json")]
    rows.sort(key=lambda s: (s["range_sigma_mm"], s["rate_mm_s"], s["noise_seed"]))
    with (OUT / "sweep.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            (
                "drift_mm_s",
                "yaw_deg_s",
                "depth_sigma_mm",
                "seed",
                "true_void_queries",
                "false_point_queries",
                "true_sole_queries",
                "correct_sole_queries",
                "false_sole_queries",
                "retained_pct",
                "mean_correct_unique_m2",
                "mean_true_unique_m2",
                "active_frames",
                "first_point_s",
                "first_false_sole_s",
            )
        )
        for s in rows:
            c = s["counts"]
            w.writerow(
                [
                    s["rate_mm_s"],
                    s["yaw_rate_deg_s"],
                    s["range_sigma_mm"],
                    s["noise_seed"],
                    c["void"],
                    c["false_point"],
                    c["true_sole"],
                    c["ok_sole"],
                    c["false_sole"],
                    s["sole_retained_pct"],
                    s["mean_unique_area_m2"],
                    s["mean_true_area_m2"],
                    c["area_frames"],
                    s["first"].get("point", {}).get("t"),
                    s["first"].get("sole", {}).get("t"),
                ]
            )
    report = {}
    for sigma, kind, filename, title in [
        (0, "point", "first_drift", "仅位姿漂移  /  首次放行空洞点"),
        (
            0.25,
            "point",
            "first_joint_light",
            "位姿漂移 + 0.25 mm 深度噪声  /  首次放行空洞点",
        ),
        (0.5, "point", "first_joint", "位姿漂移 + 0.5 mm 深度噪声  /  首次放行空洞点"),
        (0, "sole", "first_sole", "仅位姿漂移  /  首次整脚跨空仍被放行"),
    ]:
        matches = [
            s for s in rows if s["range_sigma_mm"] == sigma and kind in s["first"]
        ]
        sel = min(
            matches,
            key=lambda s: (s["rate_mm_s"], s["first"][kind]["t"], s["noise_seed"]),
        )
        report[filename] = first_map(sel, kind, filename, title)
    earliest = min(
        (s for s in rows if "point" in s["first"]),
        key=lambda s: (
            s["first"]["point"]["t"],
            s["rate_mm_s"],
            s["range_sigma_mm"],
            s["noise_seed"],
        ),
    )
    report["earliest_time"] = first_map(
        earliest, "point", "earliest_time", "全部扫描工况  /  按回放时间最早的空洞放行"
    )
    (OUT / "visualized_events.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    summarize()
