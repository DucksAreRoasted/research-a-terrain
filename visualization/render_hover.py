"""Render time-aligned views of the upper-body S-curve perception experiment."""

import argparse
import subprocess
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from experiments.mapping.hover_audit import OUTPUT, upper_scene
from research_a.terrains.geometry import KINDS
from research_a.terrains.library import patch_config
from visualization.render_walking_audit import FALSE, NAMES, UNKNOWN, VOID, panels


def render(kind, out, font):
    folder = out / kind
    d = dict(np.load(folder / "s_curve.npz"))
    cfg = patch_config("test", 9, KINDS.index(kind))
    model = mujoco.MjModel.from_xml_string(upper_scene(cfg))
    state = mujoco.MjData(model)
    cam = mujoco.MjvCamera()
    cam.distance = 4.8
    cam.azimuth = 126
    cam.elevation = -28
    model.vis.headlight.ambient[:] = 0.40
    fonts = {s: ImageFont.truetype(str(font), s) for s in (16, 18, 20, 27)}

    def label(draw, x, y, text, size=18):
        draw.text((x, y), text, font=fonts[size], fill="#223d45")

    cols = (682, 886, 1090)
    rows = (98, 287, 476)
    base = Image.new("RGB", (1296, 744), "#f6f6f1")
    draw = ImageDraw.Draw(base)
    label(draw, 24, 12, "G1 上半身飞越  /  " + NAMES[kind], 27)
    label(draw, 24, 62, "MuJoCo  ·  已知位姿  ·  实际深度射线  ·  2 倍速回放", 18)
    for x, title in zip(cols, ["前方  3 × 3 m", "虚拟左脚  0.8 m", "虚拟右脚  0.8 m"]):
        label(draw, x, 58, title, 18)
    for y, title in zip(rows, ["建图", "真值", "误差"]):
        label(draw, 620, y + 75, title, 20)
    label(draw, 24, 521, "轨迹俯视图　　x 向右，y 向上", 18)
    xy = np.column_stack([32 + d["xyz"][:, 0] * 77, 602 - d["xyz"][:, 1] * 77])
    draw.line(list(map(tuple, xy)), fill="#bec9c9", width=3)
    label(draw, 24, 670, "骨盆高度 1 m   /   横摆 ±0.60 m   /   航向沿切线", 18)
    label(draw, 620, 665, "误差", 18)
    for k, (word, color) in enumerate(
        [
            ("≤2 cm", (85, 139, 125)),
            ("2–5 cm", (230, 184, 92)),
            (">5 cm", (220, 100, 42)),
            ("空洞报高", FALSE),
            ("空洞", VOID),
            ("无观测", UNKNOWN),
        ]
    ):
        x = 676 + 99 * k
        draw.rectangle((x, 674, x + 13, 687), fill=color)
        label(draw, x + 16, 667, word, 16)
    label(draw, 620, 706, "地图向上为前方；虚拟脚窗固定在骨盆水平投影两侧。", 16)
    dest = folder / "s_curve.mp4"
    proc = subprocess.Popen(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            "1296x744",
            "-r",
            str(round(1 / np.median(np.diff(d["t"])))),
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-crf",
            "19",
            "-preset",
            "veryfast",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(dest),
        ],
        stdin=subprocess.PIPE,
    )
    try:
        with mujoco.Renderer(model, height=402, width=566) as r:
            for j in range(0, len(xy), 2):
                pos = d["xyz"][j]
                yaw = d["yaw"][j]
                state.qpos[:7] = [*pos, np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
                mujoco.mj_forward(model, state)
                cam.lookat[:] = [pos[0] + 0.55, pos[1] * 0.55, 0.63]
                r.update_scene(state, camera=cam)
                frame = base.copy()
                frame.paste(Image.fromarray(r.render()), (24, 104))
                draw = ImageDraw.Draw(frame)
                label(
                    draw,
                    653,
                    16,
                    f"t = {d['t'][j]:.2f} s      航向 {np.rad2deg(yaw):+.1f}°      控制步 {d['control_step'][j]}",
                    20,
                )
                if j:
                    draw.line(list(map(tuple, xy[: j + 1])), fill="#267c79", width=4)
                x, y = xy[j]
                draw.ellipse((x - 5, y - 5, x + 5, y + 5), fill="#d45938")
                draw.line((x, y, x + 21 * np.cos(yaw), y - 21 * np.sin(yaw)), fill="#d45938", width=3)
                for k, (field, side) in enumerate([("front", None), ("feet", 0), ("feet", 1)]):
                    origin_z = d["front_origin_z"][j] if field == "front" and "front_origin_z" in d else pos[2]
                    obs = d[field + "_height"][j] + origin_z
                    truth = d[field + "_truth_world"][j]
                    if side is not None:
                        obs, truth = obs[side], truth[side]
                    for y0, img in zip(rows, panels(obs, truth)):
                        frame.paste(img, (cols[k], y0))
                proc.stdin.write(frame.tobytes())
                if j == 98:
                    frame.save(folder / "preview.jpg", quality=91)
    finally:
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("ffmpeg failed")
    print(dest, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--kind", choices=KINDS, nargs="+", default=KINDS)
    p.add_argument("--output", type=Path, default=OUTPUT)
    p.add_argument(
        "--font", type=Path, default=Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    )
    args = p.parse_args()
    for k in args.kind:
        render(k, args.output, args.font)
