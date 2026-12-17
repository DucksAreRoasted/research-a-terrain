"""Six real-time five-second segments from the highest validation row."""

import argparse
import json
import subprocess
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw
from roam_view import CYAN, DIM, TEXT, label, style

NAMES = {
    "random_rough": "碎石路",
    "stairs": "楼梯",
    "gaps": "沟壑",
    "stepping_stones": "梅花桩",
    "random_boxes": "箱体",
    "slopes_ridges": "坡脊",
}
NAVY = (10, 28, 42, 235)
WARNING = "#ffb676"


def decorate(img, k, names, step, row, x, load, tick):
    overlay = Image.new("RGBA", img.size)
    draw = ImageDraw.Draw(overlay)

    def card(x, y, w, h):
        draw.rounded_rectangle((x, y, x + w, y + h), 14, fill=NAVY)

    card(26, 24, 310, 90)
    label(draw, 46, 49, f"G1    /    {step:,} 轮    ·    实时回放", 17, DIM, True)
    label(draw, 46, 85, names[k // 125], 26, TEXT, True)
    label(draw, 316, 85, "难度 1.0", 18, CYAN, True, "rm")
    card(989, 24, 265, 90)
    label(
        draw,
        1009,
        49,
        (
            {"curve": "曲线路线", "strafe": "横移指令", "pivot": "转向指令"}[
                row["task"]
            ]
            + "    /    第 9 行"
        ),
        17,
        DIM,
    )
    label(draw, 1009, 85, "回合结果", 17, TEXT)
    outcome = (
        "通过"
        if row["passed"]
        else "跌倒"
        if row["fell"]
        else "出界"
        if row["exited"]
        else "超时"
    )
    label(draw, 1234, 85, outcome, 21, CYAN if row["passed"] else WARNING, True, "rm")
    card(26, 528, 274, 108)
    label(draw, 44, 549, "足部载荷", 16, DIM)
    label(draw, 280, 549, f"回合 {tick * 0.02:.2f} s", 15, DIM, False, "rm")
    for j, (name, val) in enumerate(zip(("左", "右"), load)):
        y = 580 + 30 * j
        label(draw, 44, y, name, 17, TEXT, True)
        draw.rounded_rectangle((77, y - 5, 198, y + 5), 4, fill="#385567")
        if val > 0:
            draw.rounded_rectangle(
                (77, y - 5, 77 + 121 * min(val / 600, 1), y + 5),
                4,
                fill=(CYAN, WARNING)[j],
            )
        label(draw, 280, y, f"{val:.0f} N", 16, TEXT, True, "rm")
    card(1036, 584, 218, 52)
    label(draw, 1053, 610, "地块坐标 X", 15, DIM)
    label(draw, 1235, 610, f"{x:.2f} m", 20, TEXT, True, "rm")
    draw.rectangle((0, 661, 1280, 720), fill=NAVY)
    for j, title in enumerate(names):
        xx = 26 + 176 * j
        draw.rectangle((xx, 673, xx + 166, 677), fill="#385567")
        if k >= 125 * j:
            draw.rectangle(
                (xx, 673, xx + 166 * min(1, (k - 125 * j + 1) / 125), 677), fill=CYAN
            )
        label(
            draw,
            xx + 83,
            696,
            title,
            16,
            TEXT if j == k // 125 else DIM,
            j == k // 125,
            "mm",
        )
    label(draw, 1254, 691, f"00:{k // 25:02d}  /  00:30", 18, TEXT, True, "rm")
    img.paste(overlay, mask=overlay)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--preview", action="store_true")
    parser.add_argument(
        "--failures",
        action="store_true",
        help="M7.2 first repeat, selected failed trials",
    )
    a = parser.parse_args()
    p = a.directory
    result = json.loads((p / "evaluation.json").read_text())
    lanes = [13, 14, 16, 18, 19, 21] if a.failures else list(range(6))
    rows = [result["outcomes"][96 + i] for i in lanes]
    if a.failures:
        assert all(not row["passed"] for row in rows)
    names = [NAMES[r["kind"]] for r in rows]
    m = mj.MjModel.from_binary_path(str(p / "course.mjb"))
    style(m, False)
    m.vis.global_.offwidth = 1280
    m.vis.global_.offheight = 720
    m.vis.quality.offsamples = 4
    d = mj.MjData(m)
    cam = mj.MjvCamera()
    opt = mj.MjvOption()
    opt.geomgroup[3:] = 0
    opt.geomgroup[4] = 1
    opt.sitegroup[:] = 0
    montage = Image.new("RGB", (960, 810))
    with np.load(p / "motion.npz") as data:
        pos, load, qpos = (data[k] for k in ("pos", "load", "qpos"))
    with mj.Renderer(m, 720, 1280, max_geom=m.ngeom + 500) as renderer:
        if not a.preview:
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
                    "1280x720",
                    "-r",
                    "25",
                    "-i",
                    "-",
                    "-an",
                    "-c:v",
                    "libx264",
                    "-crf",
                    "17",
                    "-preset",
                    "fast",
                    "-pix_fmt",
                    "yuv420p",
                    "-movflags",
                    "+faststart",
                    str(p / ("failures.mp4" if a.failures else "six_terrains.mp4")),
                ],
                stdin=subprocess.PIPE,
            )
        for chapter, row in enumerate(rows):
            j = lanes[chapter]
            n = row["duration_steps"]
            assert row["difficulty"] == 1 and n >= 250
            center = int(np.argmin(np.abs(pos[:n, j, 0] - 4)))
            start = min(n - 250, max(0, center - 125)) if row["passed"] else n - 250
            for frame in [62] if a.preview else range(125):
                i = start + frame * 2 + 1
                d.qpos[:] = qpos[i, j]
                mj.mj_forward(m, d)
                cam.lookat[:] = qpos[max(0, i - 6) : min(n, i + 7), j, :3].mean(0) + [
                    0.27,
                    0,
                    -0.11,
                ]
                cam.distance = 3.45
                cam.azimuth = 112
                cam.elevation = -17
                renderer.update_scene(d, camera=cam, scene_option=opt)
                img = Image.fromarray(renderer.render())
                decorate(
                    img,
                    chapter * 125 + frame,
                    names,
                    result["round"],
                    row,
                    pos[i, j, 0],
                    load[i, j],
                    i + 1,
                )
                if frame == 62:
                    montage.paste(
                        img.resize((480, 270)), (chapter % 2 * 480, chapter // 2 * 270)
                    )
                if not a.preview:
                    proc.stdin.write(img.tobytes())
        if not a.preview:
            proc.stdin.close()
            if proc.wait():
                raise RuntimeError("ffmpeg failed")
        montage.save(p / ("failures.jpg" if a.failures else "preview.jpg"), quality=94)


if __name__ == "__main__":
    main()
