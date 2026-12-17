"""GLFW controls, free camera and map for the G1 simulator."""

import math
import time
from functools import lru_cache
from pathlib import Path

import glfw as g
import mujoco as mj
import numpy as np
from OpenGL import GL
from PIL import Image, ImageDraw, ImageFont

from research_a.robots.g1 import CONTROL_DT
from scripts.online.roam_g1 import (
    COLORS,
    HEIGHT,
    LANES,
    LEVELS,
    WIDTH,
    X,
    Y,
    closest,
    yaw_of,
)

NAVY = "#102333"
CYAN = "#65e5cb"
TEXT = "#f2f8ff"
DIM = "#b0c8d6"
KEYS = "WASDQE"


@lru_cache
def font(size, bold=False):
    prefix = Path("/usr/share/fonts/opentype/noto")
    return ImageFont.truetype(
        str(prefix / ("NotoSansCJK-Bold.ttc" if bold else "NotoSansCJK-Medium.ttc")),
        size,
        index=2,
    )


def label(draw, x, y, text, size=16, color=TEXT, bold=False, anchor="lm"):
    draw.text((x, y), text, fill=color, font=font(size, bold), anchor=anchor)


def panel(w, h):
    im = Image.new("RGBA", (w, h))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle(
        (0, 0, w - 1, h - 1), 14, fill=(12, 30, 45, 239), outline=(128, 164, 184, 120)
    )
    return im, d


def blit(image, x, y):
    GL.glWindowPos2i(int(x), int(y))
    GL.glDrawPixels(
        *image.size,
        GL.GL_RGBA,
        GL.GL_UNSIGNED_BYTE,
        image.tobytes("raw", "RGBA", 0, -1),
    )


@lru_cache
def keyboard():
    im, d = panel(946, 52)
    x = 20
    for key, desc in [
        ("W S", "前进 / 后退"),
        ("A D", "横移"),
        ("Q E", "转向"),
        ("− +", "调速"),
        ("R", "复位"),
        ("C", "镜头"),
        ("M", "地图"),
        ("空格", "暂停 / 继续"),
    ]:
        width = int(d.textlength(key, font=font(15, True))) + 18
        d.rounded_rectangle((x, 12, x + width, 40), 5, fill="#28465b")
        label(d, x + width // 2, 25, key, 15, CYAN, True, "mm")
        x += width + 7
        label(d, x, 25, desc, 15)
        x += int(d.textlength(desc, font=font(15))) + 19
    return im


@lru_cache
def map_card():
    im, d = panel(267, 356)
    label(d, 16, 22, "场地导航", 17, TEXT, True)
    label(d, 249, 22, "44 × 62 m", 14, DIM, False, "rm")
    for i, name in enumerate(LEVELS):
        label(d, 13, 68 + 44 * (2 - i), name, 13, DIM)
    for i, c in enumerate(COLORS):
        cx = 63 + i * 33
        for j in range(3):
            cy = 68 + j * 44
            d.rounded_rectangle((cx - 13, cy - 15, cx + 13, cy + 15), 4, fill=c)
            label(d, cx, cy, str(i + 1), 15, NAVY, True, "mm")
    d.line((14, 198, 251, 198), fill="#344f61")
    label(d, 16, 218, "1–6   直达地形     7–9   选难度", 14)
    label(d, 16, 243, "0   返回广场       滚轮   缩放", 14, DIM)
    label(d, 16, 265, "Tab   全景     拖动视角    Esc   退出", 14, DIM)
    for i, name in enumerate(LANES):
        x, y = 16 + 121 * (i % 2), 288 + 24 * (i // 2)
        label(d, x, y, str(i + 1), 14, COLORS[i], True)
        label(d, x + 19, y, name, 14)
    return im


def map_scale(w, h):
    return min((w - 64) / HEIGHT, (h - 200) / WIDTH)


def overview_tile(x, y, w, h):
    scale = map_scale(w, h)
    u = WIDTH / 2 + (h / 2 - y) / scale
    v = HEIGHT / 2 + (w / 2 - x) / scale
    i, j = closest(u, v)
    if 0 <= u - X[j] < 8 and 0 <= v - Y[i] < 8:
        return i, j


@lru_cache
def map_tag(text, color):
    im, d = panel(102, 30)
    label(d, 51, 14, text, 15, color, True, "mm")
    return im


def overview_hud(sim, w, h):
    scale = map_scale(w, h)
    for i, y in enumerate(Y):
        x = w / 2 + (HEIGHT / 2 - y - 4) * scale
        blit(
            map_tag(f"{i + 1}  {LANES[i]}", COLORS[i]),
            x - 51,
            h / 2 + WIDTH / 2 * scale + 9,
        )
    angle = yaw_of(sim.data.qpos)
    im = Image.new("RGBA", (44, 44))
    draw = ImageDraw.Draw(im)
    draw.ellipse((2, 2, 41, 41), fill=NAVY, outline=TEXT, width=3)
    draw.polygon(
        [
            (22 - 15 * math.sin(angle + b), 22 - 15 * math.cos(angle + b))
            for b in (0, 2.35, -2.35)
        ],
        fill=CYAN,
    )
    u, v = sim.data.qpos[:2]
    blit(
        im, w / 2 + (HEIGHT / 2 - v) * scale - 22, h / 2 + (u - WIDTH / 2) * scale - 22
    )
    im, d = panel(490, 40)
    label(
        d,
        245,
        19,
        "从下到上    基础  /  进阶  /  挑战     ·     点击地块直达     Tab 返回",
        15,
        TEXT,
        True,
        "mm",
    )
    blit(im, (w - 490) / 2, 24)


def hud(sim, w, h, show_map, keys, overview):
    GL.glPushAttrib(GL.GL_ALL_ATTRIB_BITS)
    GL.glDisable(GL.GL_DEPTH_TEST)
    GL.glDisable(GL.GL_LIGHTING)
    GL.glDisable(GL.GL_SCISSOR_TEST)
    GL.glEnable(GL.GL_BLEND)
    GL.glBlendFunc(GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA)
    if overview:
        overview_hud(sim, w, h)
        GL.glPopAttrib()
        return
    x, y = sim.data.qpos[:2]
    lane, tier = closest(x, y)
    inside = 0 <= x - X[tier] < 8 and 0 <= y - Y[lane] < 8
    title = (LANES[lane] + "   /   " + LEVELS[tier]) if inside else "自由广场"
    im, d = panel(302, 160)
    scene_name = "TERRAIN" if sim.classic else "M6 山地" if sim.m6_map else "HIKING"
    view_name = {"memory": "记忆", "latest": "单帧", "blind": "全盲"}[sim.vision]
    label(
        d,
        16,
        23,
        f"{scene_name}   /   {view_name}",
        17,
        CYAN,
        True,
    )
    label(d, 284, 23, f"{sim.version}    {sim.step} 轮", 14, DIM, False, "rm")
    label(d, 16, 59, title, 22, TEXT, True)
    status = (
        "已跌倒"
        if sim.fallen
        else "已暂停"
        if sim.paused
        else " ".join(sorted(keys)) or "运行中"
    )
    label(d, 284, 59, status, 16, "#ffae7a" if sim.fallen else CYAN, True, "rm")
    d.line((16, 82, 284, 82), fill="#385367")
    for i, (key, val) in enumerate(
        (
            ("设定 m/s", f"{sim.speed:.2f}"),
            ("实速 m/s", f"{sim.actual:.2f}"),
            ("里程 m", f"{sim.distance:.1f}"),
        )
    ):
        label(d, 16 + 94 * i, 101, key, 14, DIM)
        label(d, 16 + 94 * i, 132, val, 23, TEXT, True)
    blit(im, 20, h - im.height - 20)
    if show_map:
        im = map_card().copy()
        d = ImageDraw.Draw(im)
        cx = 63 + (56 - y) * 3.3
        cy = 156 - (x - 10) * 44 / 12
        angle = yaw_of(sim.data.qpos)

        def point(phi, r):
            return (cx - r * math.sin(angle + phi), cy - r * math.cos(angle + phi))

        d.ellipse(
            (cx - 11, cy - 11, cx + 11, cy + 11), fill=NAVY, outline=TEXT, width=2
        )
        d.polygon([point(0, 9), point(2.3, 7), point(-2.3, 7)], fill=CYAN)
        blit(im, w - 287, h - 376)
    im = keyboard()
    blit(im, (w - im.width) // 2, 15)
    if sim.fallen or sim.paused:
        im, d = panel(380, 49)
        msg = (
            "跌倒或出界    按 R 回到当前地形入口"
            if sim.fallen
            else "按住 WASD 或 QE 移动    空格继续"
        )
        label(d, 190, 23, msg, 17, "#ffb783" if sim.fallen else TEXT, True, "mm")
        blit(im, (w - 380) // 2, 82)
    GL.glPopAttrib()


def style(m, classic):
    for i in range(m.ngeom):
        name = m.geom(i).name
        if not name.startswith("course_"):
            continue
        tile, j = map(int, name.split("_")[1:])
        if tile == 18:
            c = np.array([0.48, 0.565, 0.605])
        elif m.geom_pos[i, 2] < -0.6:
            c = np.array([0.12, 0.18, 0.23])
        else:
            rgb = np.array(list(bytes.fromhex(COLORS[tile % 6][1:]))) / 255.0
            c = 0.54 * np.array([0.65, 0.71, 0.74]) + 0.46 * rgb
            if tile % 6 in (1, 3, 4):
                c += 0.065 * (j % 2)
            if not classic and tile % 6 == 1:
                c += 0.10 * ((j // 2) % 2) - 0.06
            if (
                not classic
                and tile % 6 == 0
                and m.geom_type[i] == mj.mjtGeom.mjGEOM_MESH
            ):
                c = np.array([0.34, 0.40, 0.43]) + 0.04 * (j % 4)
            if tile % 6 == 4 and j > 2:
                c -= 0.16
        m.geom_rgba[i, :3] = c
    if m.nlight > 1:
        m.light_diffuse[1] = 0.12
        m.light_castshadow[1] = False
    m.vis.headlight.ambient[:] = 0.36
    m.vis.headlight.diffuse[:] = 0.37
    m.vis.headlight.specular[:] = 0.04
    m.vis.map.znear = 0.002
    m.vis.map.zfar = 5.0
    m.vis.map.fogstart = 0.10
    m.vis.map.fogend = 0.52
    m.vis.rgba.fog[:] = [0.64, 0.76, 0.85, 1]
    m.vis.global_.fovy = 44
    m.vis.quality.shadowsize = 4096


def markings(scene):
    ident = np.eye(3).ravel()

    def box(x, y, l, w, color, z=0.002):
        geom = scene.geoms[scene.ngeom]
        mj.mjv_initGeom(
            geom,
            mj.mjtGeom.mjGEOM_BOX,
            np.array([l / 2, w / 2, 0.001]),
            np.array([x, y, z]),
            ident,
            np.array(color, dtype=np.float32),
        )
        scene.ngeom += 1

    for x in X:
        for i, y in enumerate(Y):
            color = [v / 255 for v in bytes.fromhex(COLORS[i][1:])] + [1]
            box(x + 0.04, y + 4, 0.08, 8, color)
            box(x + 7.93, y + 4, 0.10, 8, color)
            for yy in (y + 0.28, y + 7.72):
                box(x + 0.83, yy, 1.58, 0.1, color)
    for x in [3, 16, 28, 41]:
        for y in range(1, 62, 2):
            box(x, y, 0.055, 0.78, [0.79, 0.85, 0.87, 1])
    for y in range(1, 62, 10):
        for x in range(6, 38, 2):
            box(x, y, 0.78, 0.05, [0.79, 0.85, 0.87, 1])


class DisplayPose:
    """Interpolate completed 50 Hz steps without changing physics or sensors."""

    def __init__(self, model):
        self.model = model
        self.data = mj.MjData(model)
        self.previous = np.empty(model.nq)
        self.delta = np.empty(model.nv)
        self.last = None

    def before_step(self, data):
        self.previous[:] = data.qpos
        self.last = data.time

    def sample(self, data, fraction):
        if self.last is None or data.time <= self.last:
            return data
        mj.mj_differentiatePos(self.model, self.delta, 1.0, self.previous, data.qpos)
        self.data.qpos[:] = self.previous
        mj.mj_integratePos(self.model, self.data.qpos, self.delta, fraction)
        mj.mj_fwdPosition(self.model, self.data)
        return self.data


def orbit(azimuth, elevation, dx, dy):
    return azimuth - dx * 0.25, float(np.clip(elevation - dy * 0.2, -85, -4))


def run(sim, preview, verify=False):
    if not g.init():
        raise RuntimeError("OpenGL display unavailable")
    g.window_hint(g.SAMPLES, 4)
    if preview or verify:
        g.window_hint(g.VISIBLE, False)
    win = g.create_window(1360, 800, "G1 Terrain   /   MuJoCo", None, None)
    if not win:
        g.terminate()
        raise RuntimeError("GLFW window creation failed")
    g.set_window_size_limits(win, 960, 600, g.DONT_CARE, g.DONT_CARE)
    g.make_context_current(win)
    g.swap_interval(0)
    m, d = sim.model, sim.data
    poses = DisplayPose(m)
    style(m, sim.classic)
    ctx = mj.MjrContext(m, mj.mjtFontScale.mjFONTSCALE_100)
    if preview or verify:
        mj.mjr_resizeOffscreen(1360, 800, ctx)
        mj.mjr_setBuffer(mj.mjtFramebuffer.mjFB_OFFSCREEN, ctx)
    scene = mj.MjvScene(m, maxgeom=m.ngeom + 512)
    opt = mj.MjvOption()
    opt.geomgroup[3:] = 0
    opt.sitegroup[:] = 0
    overview = False
    overhead = mj.MjvCamera()
    overhead.azimuth = 0
    overhead.elevation = -90
    overhead.lookat[:] = [WIDTH / 2, HEIGHT / 2, 0]
    cam = mj.MjvCamera()
    cam.distance = 3.18
    cam.elevation = -15
    cam.azimuth = 18
    offset = 18.0
    mode = 0
    show_map = True
    down = set()
    last = None

    def callback(win, key, scancode, action, mods):
        nonlocal mode, show_map, offset, overview
        if key in [ord(k) for k in KEYS]:
            if action == g.PRESS:
                down.add(chr(key))
                sim.paused = False
            elif action == g.RELEASE:
                down.discard(chr(key))
            return
        if action in (g.PRESS, g.REPEAT) and key in (
            g.KEY_EQUAL,
            g.KEY_KP_ADD,
            g.KEY_MINUS,
            g.KEY_KP_SUBTRACT,
        ):
            delta = 0.05 if key in (g.KEY_EQUAL, g.KEY_KP_ADD) else -0.05
            sim.speed = min(0.8, max(0.1, round(sim.speed + delta, 2)))
        if action != g.PRESS:
            return
        if key == g.KEY_ESCAPE:
            g.set_window_should_close(win, True)
        elif key == g.KEY_TAB:
            overview = not overview
        elif key == g.KEY_M:
            show_map = not show_map
        elif key == g.KEY_C:
            mode = (mode + 1) % 3
            offset, cam.distance, cam.elevation = [
                (18, 3.18, -15),
                (83, 3.85, -12),
                (0, 11, -63),
            ][mode]
        elif key == g.KEY_SPACE:
            down.clear()
            sim.paused = not sim.paused
        elif key == g.KEY_R or g.KEY_0 <= key <= g.KEY_9:
            lane, tier = closest(*d.qpos[:2])
            if g.KEY_1 <= key <= g.KEY_6:
                lane = key - g.KEY_1
            if g.KEY_7 <= key <= g.KEY_9:
                tier = key - g.KEY_7
            down.clear()
            sim.reset(lane, tier, plaza=key == g.KEY_0)
            cam.azimuth = offset

    def mouse(win, x, y):
        nonlocal last, offset
        if not overview and last and g.get_mouse_button(win, g.MOUSE_BUTTON_LEFT):
            offset, cam.elevation = orbit(
                offset, cam.elevation, x - last[0], y - last[1]
            )
        last = (x, y)

    def focus(win, focused):
        if not focused:
            down.clear()
            sim.paused = True

    def jump(win, button, action, mods):
        nonlocal overview, last
        if button == g.MOUSE_BUTTON_LEFT:
            last = g.get_cursor_pos(win) if action == g.PRESS else None
        if (
            (not show_map and not overview)
            or button != g.MOUSE_BUTTON_LEFT
            or action != g.PRESS
        ):
            return
        x, y = g.get_cursor_pos(win)
        w, h = g.get_framebuffer_size(win)
        sw, sh = g.get_window_size(win)
        if min(w, h, sw, sh) <= 0:
            return
        if overview:
            tile = overview_tile(x * w / sw, y * h / sh, w, h)
            if tile is not None:
                down.clear()
                sim.reset(*tile)
                cam.azimuth = offset
                overview = False
            return
        x = x * w / sw - (w - 287)
        y = y * h / sh - 20
        lane = round((x - 63) / 33)
        tier = round((156 - y) / 44)
        if (
            0 <= lane < 6
            and 0 <= tier < 3
            and abs(x - 63 - lane * 33) <= 13
            and abs(y - 156 + tier * 44) <= 15
        ):
            down.clear()
            sim.reset(lane, tier)
            cam.azimuth = offset

    g.set_mouse_button_callback(win, jump)
    g.set_key_callback(win, callback)
    g.set_window_focus_callback(win, focus)
    g.set_cursor_pos_callback(win, mouse)
    g.set_scroll_callback(
        win,
        lambda win, dx, dy: setattr(
            cam, "distance", np.clip(cam.distance * math.exp(-0.1 * dy), 1.45, 22)
        ),
    )
    before = time.perf_counter()
    elapsed = 0.0
    frames = 0
    if verify:
        for key in [
            g.KEY_6,
            g.KEY_8,
            g.KEY_KP_ADD,
            g.KEY_EQUAL,
            g.KEY_MINUS,
            g.KEY_C,
            g.KEY_M,
        ]:
            callback(win, key, 0, g.PRESS, 0)
        assert (sim.lane, sim.tier, sim.speed, mode, show_map) == (5, 1, 0.5, 1, False)
        callback(win, g.KEY_TAB, 0, g.PRESS, 0)
        assert overview
        callback(win, g.KEY_R, 0, g.PRESS, 0)
        callback(win, g.KEY_M, 0, g.PRESS, 0)
        callback(win, g.KEY_W, 0, g.PRESS, 0)
        begin = before = time.perf_counter()
        gaps = []
    try:
        while not g.window_should_close(win):
            g.poll_events()
            if verify and frames in (20, 45, 70, 95):
                callback(win, g.KEY_W, 0, g.RELEASE, 0)
                assert not sim.paused
            if verify and frames in (22, 47, 72, 97):
                callback(win, g.KEY_W, 0, g.PRESS, 0)
            w, h = g.get_framebuffer_size(win)
            now = time.perf_counter()
            if verify:
                gaps.append(now - before)
            dt = min(0.10, now - before)
            before = now
            if min(w, h) <= 0:
                g.wait_events_timeout(0.2)
                continue
            elapsed += dt
            while elapsed >= CONTROL_DT:
                poses.before_step(d)
                sim.advance(down)
                elapsed -= CONTROL_DT
            view = (
                d if sim.paused or sim.fallen else poses.sample(d, elapsed / CONTROL_DT)
            )
            target = math.degrees(yaw_of(view.qpos)) + offset
            cam.azimuth += ((target - cam.azimuth + 180) % 360 - 180) * (
                1 - math.exp(-dt * 7)
            )
            direction = math.radians(cam.azimuth)
            cam.lookat[:] = view.qpos[:3] + [
                0.4 * math.cos(direction),
                0.4 * math.sin(direction),
                0.08,
            ]
            overhead.distance = h / (
                2 * map_scale(w, h) * math.tan(math.radians(m.vis.global_.fovy / 2))
            )
            opt.geomgroup[4] = int(not overview and not sim.classic)
            mj.mjv_updateScene(
                m,
                view,
                opt,
                None,
                overhead if overview else cam,
                mj.mjtCatBit.mjCAT_ALL,
                scene,
            )
            scene.flags[mj.mjtRndFlag.mjRND_SKYBOX] = 1
            scene.flags[mj.mjtRndFlag.mjRND_FOG] = int(not overview)
            markings(scene)
            mj.mjr_render(mj.MjrRect(0, 0, w, h), scene, ctx)
            hud(sim, w, h, show_map, down, overview)
            frames += 1
            if verify and frames == 120:
                callback(win, g.KEY_W, 0, g.RELEASE, 0)
                assert not sim.paused and not down and sim.distance > 0.05
                seconds = time.perf_counter() - begin
                ticks = sim.tick
                for _ in range(25):
                    sim.advance(down)
                assert sim.tick == ticks + 25 and not sim.command.any()
                callback(win, g.KEY_SPACE, 0, g.PRESS, 0)
                sim.advance(down)
                assert sim.paused and sim.tick == ticks + 25
                callback(win, g.KEY_SPACE, 0, g.PRESS, 0)
                assert not sim.paused
                print(
                    "p95/max ms",
                    np.percentile(gaps, [95, 100]) * 1000,
                    "frames/s",
                    frames / seconds,
                    "sim/wall",
                    (sim.data.time - 25 * CONTROL_DT) / seconds,
                    "distance",
                    sim.distance,
                    "fallen",
                    sim.fallen,
                )
                if not preview:
                    break
            if preview and (not verify or frames >= 120):
                image = np.empty((h, w, 3), dtype=np.uint8)
                mj.mjr_readPixels(image, None, mj.MjrRect(0, 0, w, h), ctx)
                Image.fromarray(image[::-1]).save(preview)
                break
            if verify:
                GL.glFinish()
                time.sleep(0.006)
            else:
                g.swap_buffers(win)
                time.sleep(max(0.0, 1 / 75 - (time.perf_counter() - now)))
            if sim.paused or sim.fallen:
                g.wait_events_timeout(0.03)
    finally:
        ctx.free()
        g.destroy_window(win)
        g.terminate()
