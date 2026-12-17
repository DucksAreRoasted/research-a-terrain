"""Render measured first edge contacts and paired, synchronized locomotion clips."""

import subprocess
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw
from roam_view import CYAN, DIM, TEXT, label, style

P = Path("results/btp/m720/demo")


def model(tag):
    m = mj.MjModel.from_binary_path(str(P / f"{tag}.mjb"))
    style(m, False)
    m.vis.quality.shadowsize = 1536
    m.vis.quality.offsamples = 2
    m.vis.global_.offwidth = 1280
    m.vis.global_.offheight = 560
    return m


def contacts(m, q):
    d = mj.MjData(m)
    for i, row in enumerate(q):
        d.qpos[:] = row[:36]
        mj.mj_fwdPosition(m, d)
        for a, b in d.contact.geom:
            g, h = m.geom(min(a, b)), m.geom(max(a, b))
            if (
                "foot" in h.name
                and g.name.startswith("course_")
                and g.pos[2] + g.size[2] > 0.1
            ):
                return i, ("左" if "left" in h.name else "右"), g.name
    return None


def inspect():
    m = model("course")
    z = np.load(P / "course.npz")["z"]
    for l in range(144):
        if l % 6 not in (1, 4):
            continue
        b = z[:, l + 144]
        ids = np.where((b[:, 39] > 0.005) & (b[:, 40] > 0))[0]
        if not len(ids):
            continue
        c = contacts(m, b[:600])
        if c and c[0] > ids[0] and (b[:, 40] * b[:, 42]).any():
            print(
                l,
                int(ids[0]),
                c,
                int(c[0] - ids[0]),
                int(z[:, l, 40].sum()),
                int(b[:, 40].sum()),
                int((z[:, l, 40] * z[:, l, 42]).sum()),
            )


def render():
    path = P / "M7.23.mp4"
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
            "veryfast",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(path),
        ],
        stdin=subprocess.PIPE,
    )
    for tag in ("flat", "course"):
        flat = tag == "flat"
        m = model(tag)
        d = mj.MjData(m)
        opt = mj.MjvOption()
        opt.geomgroup[3:] = 0
        opt.geomgroup[4] = 1
        opt.sitegroup[:] = 0
        cam = mj.MjvCamera()
        cam.distance = 3.1 if flat else 3.42
        cam.azimuth = 139 if flat else 75
        cam.elevation = -23 if flat else -14
        w = 1280 if flat else 640
        z = np.load(P / f"{tag}.npz")["z"]
        with mj.Renderer(m, 540, w, max_geom=m.ngeom + 500) as r:
            for lane, start, length, title in (
                [(0, 0, 300, "01    多向连续行走")]
                if flat
                else [
                    (79, 0, 300, "02    楼梯   /   同初态对照"),
                    (130, 142, 150, "03    箱体   /   同初态对照"),
                ]
            ):
                if not flat:
                    a = z[:, lane + 144]
                    hit, foot, _ = contacts(m, a[:500])
                    onset = int(np.flatnonzero(a[:, 39] > 0.005)[0])
                    assert np.array_equal(a[0, :36], z[0, lane, :36])
                    print(lane, hit, foot, onset, flush=True)
                for f in range(length):
                    t = start + 2 * f
                    im = Image.new("RGB", (1280, 720), "#0a1926")
                    draw = ImageDraw.Draw(im)

                    def txt(x, y, st, size=20, col=TEXT, right=False, draw=draw):
                        label(draw, x, y, st, size, col, True, "rm" if right else "lm")

                    txt(26, 26, "M7.23    /    " + title, 23, CYAN)
                    txt(
                        1252,
                        26,
                        f"MuJoCo    ·    1×     /     {t * 0.02:05.2f} s",
                        18,
                        DIM,
                        True,
                    )
                    for side in range(1 if flat else 2):
                        q = z[:, lane + 144 * side]
                        stop = int(q[:, 40].sum())
                        i = min(t, stop - 1)
                        d.qpos[:] = q[i, :36]
                        mj.mj_forward(m, d)
                        cam.lookat[:] = (
                            [4.45, 4.24, 0.69]
                            if flat
                            else q[max(0, i - 6) : min(i + 7, stop), :3].mean(0)
                            + [0.18, 0, -0.07]
                        )
                        r.update_scene(d, camera=cam, scene_option=opt)
                        im.paste(Image.fromarray(r.render()), (w * side, 92))
                        if flat:
                            txt(
                                26,
                                66,
                                "指令    "
                                + [
                                    "前进",
                                    "左移",
                                    "后退",
                                    "右移",
                                    "左前方转弯",
                                    "右前方转弯",
                                ][t // 100],
                                23,
                            )
                            txt(
                                1252,
                                66,
                                f"前向  {q[t, 36]:+.2f} m/s       侧向  {q[t, 37]:+.2f} m/s       转向  {q[t, 38]:+.2f} rad/s",
                                19,
                                TEXT,
                                True,
                            )
                            draw.rounded_rectangle(
                                (42, 387, 276, 604), 15, fill="#142d40"
                            )
                            txt(58, 410, "俯视轨迹    ↑ 前", 17, CYAN)
                            pts = [
                                (166 - (y - 4) * 159, 570 - (x - 4) * 152)
                                for x, y in q[: t + 1, :2]
                            ]
                            if len(pts) > 1:
                                draw.line(pts, fill=CYAN, width=3)
                            u, v = pts[-1]
                            draw.ellipse((u - 6, v - 6, u + 6, v + 6), fill="#ffbc55")
                        else:
                            x = side * w
                            col = CYAN if side else "#f9c27d"
                            txt(
                                x + 25,
                                67,
                                "M7.23   提前补偿" if side else "M7.11   原版",
                                22,
                                col,
                            )
                            status = f"前进  {q[i, 0] - q[0, 0]:.2f} m"
                            if t >= stop:
                                status = "失稳终止  ·  定格"
                            txt(x + w - 24, 67, status, 19, col, True)
                    if not flat:
                        draw.rectangle((638, 92, 641, 631), fill="#0a1926")
                        txt(26, 663, f"右侧前向补偿   +{a[t, 39]:.3f} m/s", 20, CYAN)
                        draw.rounded_rectangle((323, 656, 529, 670), 6, fill="#284156")
                        if a[t, 39] > 0.001:
                            draw.rectangle(
                                (323, 656, 323 + 206 * a[t, 39] / 0.12, 670), fill=CYAN
                            )
                        phase = (
                            "接近障碍"
                            if t < onset
                            else (
                                "接触前已调整"
                                if t < hit
                                else (foot + "脚首次接触" if t < hit + 31 else "接触后")
                            )
                        )
                        txt(
                            1253,
                            663,
                            phase
                            + f"     /     首次接触前 {(hit - onset) * 0.02:.2f} s 开始补偿",
                            20,
                            "#f9c27d",
                            True,
                        )
                        txt(
                            26,
                            697,
                            "精选回放    ·    "
                            + (
                                "本回合结果    /    原版超时，M7.23 通过"
                                if lane == 79
                                else "本回合结果    /    原版失稳，M7.23 通过"
                            ),
                            16,
                            DIM,
                        )
                    else:
                        txt(26, 666, "同一连续回合    /    每 2 秒切换运动指令", 21)
                        txt(
                            26,
                            698,
                            "固定机位    ·    左下角显示骨盆水平轨迹，箭头对应初始朝向",
                            16,
                            DIM,
                        )
                    draw.rectangle((0, 716, 1280 * (f + 1) / length, 719), fill=CYAN)
                    proc.stdin.write(im.tobytes())
                    if f in (84, 192):
                        im.resize((640, 360)).save(P / f"{lane}_{f}.jpg")
    proc.stdin.close()
    assert proc.wait() == 0


if __name__ == "__main__":
    render()
