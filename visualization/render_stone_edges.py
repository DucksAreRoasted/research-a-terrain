"""Render the combined stepping-stone replay with synchronized virtual-foot decisions."""

import subprocess

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from experiments.edges.stone_edge_audit import OUTPUT
from experiments.mapping.hover_audit import upper_scene
from research_a.terrains.library import patch_config


def render():
    data = dict(np.load(OUTPUT / "test_9_combined.npz"))
    with np.load(OUTPUT.parent / "stepping_stones" / "s_curve_speed_bob.npz") as maps:
        np.testing.assert_array_equal(data["xyz"], maps["xyz"])
        np.testing.assert_array_equal(data["t"], maps["t"])
        origin_z = maps.get("front_origin_z", data["xyz"][:, 2])
        front = maps["front_height"] + origin_z[:, None, None]
        reference = maps["front_truth_world"]
    model = mujoco.MjModel.from_xml_string(upper_scene(patch_config("test", 9, 3)))
    state = mujoco.MjData(model)
    camera = mujoco.MjvCamera()
    camera.distance, camera.elevation, camera.azimuth = 3.8, -31, 115
    model.vis.headlight.ambient[:] = 0.42
    fonts = {
        k: ImageFont.truetype(
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", k
        )
        for k in (16, 18, 22, 28)
    }
    base = Image.new("RGB", (1280, 646), "#f7f6ef")

    def label(canvas, where, title, size=18):
        ImageDraw.Draw(canvas).text(where, title, font=fonts[size], fill="#203841")

    label(base, (20, 12), "踏脚石  /  变速与上下摆动", 28)
    label(base, (20, 61), "MuJoCo  ·  G1 上半身沿 S 形轨迹飞越", 18)
    cols = (584, 757, 930, 1103)
    for x, title in zip(cols, ("原始高度读数", "固定 4 cm", "自适应禁踩", "地形真值")):
        label(base, (x, 77), title)
    for y, side in ((166, "左"), (351, "右")):
        label(base, (547, y), side, 22)
    label(base, (20, 473), "轨迹俯视图", 18)
    track = np.column_stack((26 + data["xyz"][:, 0] * 33, 555 - data["xyz"][:, 1] * 33))
    ImageDraw.Draw(base).line(list(map(tuple, track)), fill="#becac7", width=3)
    label(base, (285, 477), "前方短时图", 16)
    label(base, (417, 477), "前方真值", 16)
    label(base, (20, 602), "前方 3 × 3 m，格距 5 cm。低处为蓝，高处为黄。", 16)
    label(base, (20, 622), "色阶 −3 至 +3 cm；短时图灰色为未知，真值深色为空洞。", 16)
    scale = np.array([[49, 91, 150], [69, 154, 134], [244, 196, 91]])
    colors = np.array(
        [[30, 42, 58], [212, 215, 209], [40, 123, 105], [221, 54, 76], [237, 173, 65]],
        dtype="uint8",
    )
    for i, title in enumerate(
        ("真空洞", "石面未选中", "石面选中／有高度", "空洞误报", "自适应新增石面")
    ):
        x = 584 + (i % 3) * 219
        y = 505 + (i // 3) * 31
        ImageDraw.Draw(base).rectangle(
            (x, y + 8, x + 15, y + 23), fill=tuple(colors[i])
        )
        label(base, (x + 21, y), title, 16)
    label(
        base,
        (584, 585),
        "每窗 0.8 × 0.8 m，格距 2 cm。图上为前，图左为机器人左侧。",
        16,
    )
    label(
        base,
        (584, 611),
        "真值取自碰撞几何；石间误报和新增可用区以逐点对齐结果着色。",
        16,
    )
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
            "1280x646",
            "-r",
            str(round(1 / np.median(np.diff(data["t"])))),
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(OUTPUT / "combined.mp4"),
        ],
        stdin=subprocess.PIPE,
    )
    try:
        with mujoco.Renderer(model, height=362, width=514) as renderer:
            for j, (t, pos, yaw) in enumerate(zip(data["t"], data["xyz"], data["yaw"])):
                state.qpos[:7] = [*pos, np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
                mujoco.mj_forward(model, state)
                camera.lookat[:] = [pos[0] + 0.42, pos[1], 0.53]
                renderer.update_scene(state, camera=camera)
                frame = base.copy()
                frame.paste(Image.fromarray(renderer.render()), (20, 101))
                vx = 0.60 + 0.30 * np.cos(t * np.pi / 2)
                label(
                    frame,
                    (584, 20),
                    f"{t:5.2f} s     控制步 {int(np.floor(t * 50 + 1e-8)):03d}     x 向速度 {vx:.2f} m/s     骨盆高 {pos[2]:.2f} m",
                    22,
                )
                if j:
                    ImageDraw.Draw(frame).line(
                        list(map(tuple, track[: j + 1])), fill="#287b69", width=4
                    )
                x, y = track[j]
                ImageDraw.Draw(frame).ellipse(
                    (x - 5, y - 5, x + 5, y + 5), fill="#dd364c"
                )
                for k, grid in enumerate((front[j], reference[j])):
                    z = np.nan_to_num(grid)
                    rgb = np.stack(
                        [np.interp(z, [-0.03, 0, 0.03], scale[:, c]) for c in range(3)],
                        axis=-1,
                    ).astype("uint8")
                    rgb[~np.isfinite(grid)] = colors[1 if k == 0 else 0]
                    tile = Image.fromarray(rgb[::-1, ::-1]).resize(
                        (96, 96), Image.Resampling.NEAREST
                    )
                    frame.paste(tile, (285 + 132 * k, 502))
                truth = np.isfinite(data["truth"][j])
                fixed, adapt = data["fixed4"][j], data["adaptive"][j]
                for ix, mask in enumerate(
                    (np.isfinite(data["raw"][j]), fixed, adapt, truth)
                ):
                    code = truth.astype("uint8")
                    code[mask & truth] = 2
                    code[mask & ~truth] = 3
                    if ix == 2:
                        code[adapt & ~fixed & truth] = 4
                    for side in (0, 1):
                        tile = Image.fromarray(colors[code[side, ::-1, ::-1]]).resize(
                            (160, 160), Image.Resampling.NEAREST
                        )
                        frame.paste(tile, (cols[ix], 114 + side * 185))
                proc.stdin.write(frame.tobytes())
                if j == 114:
                    frame.save(OUTPUT / "combined_preview.png")
    finally:
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("ffmpeg failed")


if __name__ == "__main__":
    render()
