"""One paired five-second excerpt per terrain from autonomous held-out trajectories."""

import subprocess
from pathlib import Path

import mujoco as mj
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from roam_view import CYAN, DIM, TEXT, label, style

P = Path("results/btp/m713")

NAMES = ["碎石路", "楼梯", "沟壑", "梅花桩", "箱体", "坡脊"]


def choose(model_id, prefix):
    if model_id == "repeat711":
        df = pd.read_csv(P / "repeat_pairs.csv").rename(
            columns={"m6": "original6", "repeat6": "m6"}
        )
    else:
        df = pd.read_csv(P / "blind_pairs.csv")
    selected = []
    for i in range(6):
        group = df[df.lane % 6 == i]
        changed = group[(group.m6 == "pass") != (group[model_id] == "pass")]
        if model_id == "repeat711":
            stable = changed[
                (changed.original6 == changed.m6) & (changed.m711 == changed.repeat711)
            ]
            if len(stable):
                changed = stable
        preferred = changed[changed[model_id].eq("pass") == bool(i % 2)]
        pool = preferred if len(preferred) else changed if len(changed) else group
        selected.append(pool.iloc[0])
    cases = pd.DataFrame(selected)
    cases.to_csv(P / (prefix + "video_cases.csv"), index=False)
    return cases


def main(recovery=False):
    prefix = "m711_" if recovery else ""
    model_id = "repeat711" if recovery else "m713"
    title = "M7.11" if recovery else "M7.13"
    subtitle = "防跌蒸馏" if recovery else "双头策略"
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
            str(P / (prefix + "paired.mp4")),
        ],
        stdin=subprocess.PIPE,
    )

    for section, row in enumerate(choose(model_id, prefix).itertuples()):
        seed, lane = row.seed, row.lane
        tracks = []
        stop = []
        for tag in ["recheck6", "recheck711"] if recovery else ["baseline", "routed"]:
            path = (
                P.parent
                / "m711"
                / f"{'' if tag == 'baseline' else tag + '_'}{seed}.npz"
            )
            with np.load(path) as z:
                stop.append(int(z["active"][:, lane].sum()) - 1)
            tracks.append(np.load(P / f"{tag}_{seed}.npy", mmap_mode="r")[:, lane])
        q = np.stack(tracks, axis=1)
        start = (
            max(0, min(stop) - 210)
            if row.m6 != getattr(row, model_id)
            else max(0, min(stop) // 2 - 125)
        )
        result = [
            {"pass": "通过", "timeout": "超时", "fail": "失稳或出界"}[value]
            for value in [row.m6, getattr(row, model_id)]
        ]
        model = mj.MjModel.from_binary_path(str(P / f"{seed}.mjb"))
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
        with mj.Renderer(model, 536, 640, max_geom=model.ngeom + 500) as renderer:
            np.testing.assert_array_equal(q[0, 0], q[0, 1])
            for f in range(125):
                t = start + 2 * f
                img = Image.new("RGB", (1280, 720), "#0c1e2b")
                draw = ImageDraw.Draw(img)
                label(
                    draw,
                    28,
                    26,
                    title
                    + "    /    MUJOCO     "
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
                    f"自主实测    ·    原速回放    ·    {t * 0.02:.2f} 秒",
                    18,
                    DIM,
                    False,
                    "rm",
                )
                for side in range(2):
                    last = min(t, stop[side])
                    data.qpos[:] = q[last, side]
                    mj.mj_forward(model, data)
                    cam.lookat[:] = q[
                        max(last - 5, 0) : min(last + 6, stop[side] + 1), side, :3
                    ].mean(0) + [0.15, 0, -0.12]
                    renderer.update_scene(data, camera=cam, scene_option=opt)
                    img.paste(Image.fromarray(renderer.render()), (640 * side, 98))
                    x = 640 * side + 28
                    label(
                        draw,
                        x,
                        71,
                        ["M6   ·   16000 轮", title + "   ·   " + subtitle][side],
                        22,
                        TEXT,
                        True,
                    )
                    tag = "全程结果   " + result[side]
                    color = CYAN if result[side] == "通过" else "#ffc080"
                    label(draw, x + 580, 71, tag, 19, color, True, "rm")
                draw.rectangle((638, 98, 641, 634), fill="#0c1e2b")
                draw.rectangle((28, 656, 1252, 660), fill="#3b5364")
                draw.rectangle((28, 656, 28 + 1224 * f / 124, 660), fill=CYAN)
                label(
                    draw,
                    28,
                    688,
                    "相同初态和路线   /   优先展示结果不同的回合   /   终止后定格",
                    18,
                    DIM,
                )
                label(
                    draw,
                    1250,
                    688,
                    f"地图 {seed}   ·   回合 {lane}",
                    17,
                    DIM,
                    False,
                    "rm",
                )
                proc.stdin.write(img.tobytes())
                if f == 58:
                    img.resize((640, 360)).save(P / f"{prefix}view_{section}.jpg")
    proc.stdin.close()
    assert proc.wait() == 0


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--recovery", action="store_true")
    main(parser.parse_args().recovery)
