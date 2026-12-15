"""Render three selected unprompted stair retreats at half speed, 10 s each."""

import json
import subprocess as sp
import sys
import xml.etree.ElementTree as E

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont


from research_a.robots.g1 import DEFAULT_MODEL as path

w, h = 1440, 810


def setup(raw):
    root = E.parse(path).getroot()
    root.find("compiler").set("meshdir", str(path.parent / "assets"))
    scene = E.fromstring(raw)
    for a in scene.find("asset"):
        root.find("asset").append(a)
    body = root.find("worldbody")
    for light in body.iter("light"):
        light.set("diffuse", ".18 .18 .18")
        light.set("specular", "0 0 0")
    for j, g in enumerate(scene.find("worldbody")):
        if g.tag != "geom":
            continue
        shade = float(g.get("rgba").split()[1])
        c = np.array([0.42, 0.55, 0.62]) + (shade - 0.48) * 0.93 + (j % 2) * 0.045
        if shade <= 0.321:
            c = np.array([0.095, 0.14, 0.20])
        g.set("rgba", " ".join(map(str, np.clip(c, 0, 1))) + " 1")
        body.append(g)
    root.find("asset").append(
        E.fromstring(
            '<texture type="skybox" builtin="gradient" rgb1=".12 .23 .36" rgb2=".77 .84 .9" width="512" height="3072"/>'
        )
    )
    body.append(
        E.fromstring(
            '<light pos="3 2 6" dir="0.45 0.42 -1" type="directional" diffuse=".58 .56 .52" specular=".06 .06 .06" castshadow="true"/>'
        )
    )
    root.append(
        E.fromstring(
            '<visual><global offwidth="1440" offheight="810" fovy="35"/><quality shadowsize="4096" offsamples="4"/><headlight ambient=".33 .34 .37" diffuse=".26 .27 .28" specular=".04 .04 .04"/></visual>'
        )
    )
    for m in root.findall("asset/material"):
        m.set(
            "rgba", ".84 .87 .9 1" if m.get("name") == "silver" else ".075 .095 .125 1"
        )
    return mj.MjModel.from_xml_string(E.tostring(root, encoding="unicode"))


def font(size, bold=False):
    return ImageFont.truetype(
        "/usr/share/fonts/opentype/noto/NotoSansCJK-"
        + ("Bold" if bold else "Medium")
        + ".ttc",
        size,
        index=2,
    )


f20, f24, f28, f35 = font(20), font(24), font(28, True), font(35, True)
white = "#f7fbff"
aqua = "#69e6d3"
dim = "#b2c6d9"


def main():
    if len(sys.argv) != 5:
        raise SystemExit("Usage: render_m5_retreat.py TRACE.npz INDEX1 INDEX2 INDEX3")
    a = np.load(sys.argv[1])
    assert bool(a["autonomous"])
    n = int(a["step"])
    rows = json.loads(str(a["outcomes"]))
    proc = sp.Popen(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-s",
            "1440x810",
            "-pix_fmt",
            "rgb24",
            "-r",
            "25",
            "-i",
            "-",
            "-an",
            "-c:v",
            "libx264",
            "-threads",
            "4",
            "-preset",
            "veryfast",
            "-crf",
            "17",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            f"free_retreat_{n}.mp4",
        ],
        stdin=sp.PIPE,
    )
    for section, i in enumerate(map(int, sys.argv[2:]), 1):
        r = rows[i]
        t = r["trigger"]
        j = i % 5
        v = a["trace"][:, i]
        assert r["short_retreat"] and v[: r["end"] + 1, 36].min() > 0
        m = setup(a["xml"][j])
        assert list(a["joints"][1:]) == [m.joint(k).name for k in range(1, m.njnt)]
        data = mj.MjData(m)
        opt = mj.MjvOption()
        opt.geomgroup[3:] = 0
        opt.sitegroup[:] = 0
        cam = mj.MjvCamera()
        cam.azimuth = 82
        cam.elevation = -11
        cam.distance = 3.72
        cam.lookat[:] = v[t, :3] + [0.10, 0, 0.04]
        first = t - 56
        minat = t + int(np.argmin(v[t : t + 96, 0]))
        edge = r["edge_x"]
        lv = r["level"]
        m.geom(f"course_{j:02}_{lv + 1:04}").rgba[:3] = [0.18, 0.57, 0.58]
        print(i, t, minat, flush=True)
        with mj.Renderer(m, height=h, width=w) as renderer:
            for frame in range(250):
                k = min(first + frame, r["end"])
                data.qpos[:] = v[k, :36]
                mj.mj_forward(m, data)
                renderer.update_scene(data, camera=cam, scene_option=opt)
                img = Image.fromarray(renderer.render())
                d = ImageDraw.Draw(img)

                def label(x, y, text, c=white, f=f24, anchor="lm"):
                    d.text((x, y), text, font=f, fill=c, anchor=anchor)

                d.rectangle((0, 0, w, 76), fill="#0b1a2c")
                d.rectangle((0, 696, w, h), fill="#0b1a2c")
                label(32, 37, f"0{section}  /  03", aqua)
                label(180, 36, f"楼梯受阻   ·   第 {lv} 级", white, f35)
                label(
                    w - 36,
                    37,
                    f"M5   /   {n} 轮      验证行 {r['row']:02}     ·     仅前进指令      0.5× 回放",
                    dim,
                    f24,
                    "rm",
                )
                delta = v[k, 0] - v[t, 0]
                desc = (
                    "接近台阶"
                    if k < t
                    else "立面受阻"
                    if k < t + 6
                    else "后移调整"
                    if k <= minat
                    else "重新向前"
                )
                if k > minat and v[k, 0] >= edge + 0.1 and r["recross"]:
                    desc = "越过原级"
                if k >= r["end"] and r["fell"]:
                    desc = "失稳跌倒"
                d.rounded_rectangle((32, 104, 348, 196), 12, fill="#10253b")
                label(
                    52,
                    130,
                    desc,
                    "#ffc47a" if desc in ("立面受阻", "失稳跌倒") else aqua,
                    f28,
                )
                label(
                    52,
                    171,
                    "受阻前" if k < t else f"骨盆位移   {100 * delta:+.1f} cm",
                    white,
                    f24,
                )
                label(32, 725, f"前进指令   +{v[k, 36]:.2f} m/s", aqua)
                label(401, 725, f"左脚   {v[k, 39]:.0f} N", white)
                label(657, 725, f"右脚   {v[k, 40]:.0f} N", white)
                label(920, 725, f"原级承重   {v[k, 41 + lv]:.0f} N", aqua)
                label(1402, 725, f"{(k - t) * 0.02:+.2f} s", dim, f24, "rm")
                label(32, 776, "受阻后最大后移", dim, f20)
                label(
                    233,
                    776,
                    "—"
                    if k < t
                    else f"{100 * (v[t, 0] - v[t : k + 1, 0].min()):.1f} cm",
                    white,
                    f24,
                )
                d.rounded_rectangle((401, 772, 1402, 780), 4, fill="#394e64")
                d.rounded_rectangle(
                    (401, 772, 405 + int(frame / 249 * 997), 780), 4, fill=aqua
                )
                mark = 401 + int(56 / 249 * 1001)
                d.line((mark, 761, mark, 790), fill="#ffb566", width=4)
                proc.stdin.write(img.tobytes())
                if frame == 86:
                    img.save(f"stair{n}_{section}.jpg", quality=92)
    proc.stdin.close()
    assert proc.wait() == 0


if __name__ == "__main__":
    main()
