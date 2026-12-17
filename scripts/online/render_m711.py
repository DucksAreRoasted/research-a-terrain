"""Physical branch replays. Each side starts in the same pose with the same command."""

import subprocess
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw
from roam_view import CYAN, DIM, TEXT, label, style

P = Path("results/btp/m711")
LANES = [14, 136, 77, 103, 63]
NAMES = ["碎石路", "楼梯", "沟壑", "梅花桩", "箱体", "坡脊"]


def main():
    model = mj.MjModel.from_binary_path(str(P / "video.mjb"))
    style(model, False)
    model.vis.quality.shadowsize = 1024
    model.vis.quality.offsamples = 2
    model.vis.global_.offwidth = 640
    model.vis.global_.offheight = 536
    data = mj.MjData(model)
    opt = mj.MjvOption()
    opt.geomgroup[3:] = 0
    opt.geomgroup[4] = 1
    opt.sitegroup[:] = 0
    cam = mj.MjvCamera()
    cam.distance = 3.25
    cam.azimuth = 65
    cam.elevation = -17
    z = np.load(P / "video.npz")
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
            "18",
            "-preset",
            "fast",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(P / "paired.mp4"),
        ],
        stdin=subprocess.PIPE,
    )
    with mj.Renderer(model, 536, 640, max_geom=model.ngeom + 500) as renderer:
        for section, lane in enumerate(LANES):
            j = list(z["lanes"]).index(lane)
            q = z["q"][:, j]
            stop = z["duration"][j]
            np.testing.assert_array_equal(q[0, 0], q[0, 1])
            for f in range(150):
                t = min(145, f)
                img = Image.new("RGB", (1280, 720), "#0c1e2b")
                draw = ImageDraw.Draw(img)
                label(
                    draw,
                    28,
                    26,
                    "M7.11    /    MUJOCO     "
                    + str(section + 1).zfill(2)
                    + "   "
                    + NAMES[lane % 6],
                    20,
                    CYAN,
                    True,
                )
                label(
                    draw,
                    1250,
                    26,
                    f"离线干预示例    ·    半速回放    ·    +{t * 0.02:.2f} 秒",
                    18,
                    DIM,
                    False,
                    "rm",
                )
                for side in range(2):
                    last = min(t, int(stop[side]) + 16)
                    data.qpos[:] = q[last, side]
                    mj.mj_forward(model, data)
                    cam.lookat[:] = q[
                        max(last - 5, 0) : min(last + 6, 146), side, :3
                    ].mean(0) + [0.15, 0, -0.12]
                    renderer.update_scene(data, camera=cam, scene_option=opt)
                    img.paste(Image.fromarray(renderer.render()), (640 * side, 98))
                    x = 640 * side + 28
                    label(
                        draw,
                        x,
                        71,
                        ["原动作", "沿回放梯度调整  0.16 秒"][side],
                        22,
                        TEXT,
                        True,
                    )
                    tag = "调整中" if side and t < 8 else "执行原策略"
                    if last >= stop[side]:
                        tag = (
                            "窗口结束"
                            if last == 145
                            else f"失稳于   {stop[side] * 0.02:.2f} 秒"
                        )
                    color = "#ffc080" if last >= stop[side] and last < 145 else CYAN
                    label(draw, x + 580, 71, tag, 19, color, True, "rm")
                draw.rectangle((638, 98, 641, 634), fill="#0c1e2b")
                draw.rectangle((28, 656, 1252, 660), fill="#3b5364")
                draw.rectangle((28, 656, 28 + 1224 * t / 145, 660), fill=CYAN)
                label(
                    draw,
                    28,
                    688,
                    "相同初态和指令   /   右侧仅前 8 拍调整，之后由同一策略控制",
                    18,
                    DIM,
                )
                label(
                    draw,
                    1250,
                    688,
                    "观察窗 2.90 秒   ·   不代表全程通关",
                    17,
                    DIM,
                    False,
                    "rm",
                )
                proc.stdin.write(img.tobytes())
                if f == 58:
                    img.resize((640, 360)).save(P / f"view_{section}.jpg")
    proc.stdin.close()
    assert proc.wait() == 0


if __name__ == "__main__":
    main()
