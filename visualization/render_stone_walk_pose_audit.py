"""Render one synchronized example from stone_walk_pose_audit.py (MUJOCO_GL=egl)."""
import json

import matplotlib

from research_a.robots.g1 import DEFAULT_MODEL

matplotlib.use("Agg")
import mujoco
import numpy as np
from matplotlib import font_manager
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize

from experiments.edges.stone_walk_pose_audit import OUT, SOURCE, grid_xy, reconstruct
from research_a.perception.memory import window
from research_a.perception.observations import PELVIS_GRID
from research_a.robots.g1 import PLAYGROUND
from research_a.simulation.walking import walking_scene
from research_a.terrains.geometry import CourseConfig
from research_a.terrains.surface import Surface

MESH = DEFAULT_MODEL.parent / "assets"
FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"


def scene_image(cfg, qpos, xy):
    model = mujoco.MjModel.from_xml_string(walking_scene(PLAYGROUND, MESH, course=cfg))
    data = mujoco.MjData(model)
    data.qpos[:] = qpos
    mujoco.mj_forward(model, data)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [qpos[0]+0.33, qpos[1]-0.05, 0.46]
    cam.azimuth, cam.elevation, cam.distance = 115, -34, 2.62
    model.vis.headlight.ambient[:] = .45
    with mujoco.Renderer(model, height=480, width=560) as renderer:
        renderer.update_scene(data, camera=cam)
        rgb = renderer.render().copy()
        cam = mujoco.mjv_averageCamera(renderer.scene.camera[0], renderer.scene.camera[1])
        # Perspective projection of the true query XY onto this image at world z=0.
        pos = np.column_stack([xy, np.zeros(len(xy))]) - cam.pos
        right = np.cross(cam.forward, cam.up)
        fx = 480 * cam.frustum_near / (cam.frustum_top - cam.frustum_bottom)
        uv = np.stack([279.5 + fx * (pos @ right) / (pos @ cam.forward),
                       239.5 - fx * (pos @ cam.up) / (pos @ cam.forward)], axis=-1)
    return rgb, uv


def main():
    rawfile, = SOURCE.glob("g1_walk_*_c??.npz")
    with np.load(rawfile) as f, np.load(rawfile.with_name(rawfile.stem + "_mujoco_maps.npz")) as m:
        t, steps, tp, ep = m["t"], m["control_step"], m["truth_pose"], m["estimated_pose"]
        j, = np.flatnonzero(np.isclose(t, 2.5))
        depth, hist = f["ranges"], int(m["max_age_steps"])
        cfg = CourseConfig(**json.loads(str(f["course_json"])))
        qi = f["camera_index"][j]
        np.testing.assert_equal(t[j], f["t"][qi])
        qpos = np.r_[tp[j], f["q"][qi]]
    # Integer-centimetre centres, including all 35 query coordinates exactly.
    gx, gy = np.arange(-40, 101), np.arange(-50, 51)
    fine = window(gx / 100., gy / 100.)
    surface = Surface(cfg)
    ref = surface.sample(grid_xy(fine, tp[j]))
    dense = [reconstruct(poses, depth, t, steps, hist, j, fine) for poses in (ep, tp)]
    ab = [(5, 0), (5, 2)]
    with np.load(OUT / "paired.npz") as f:
        sparse = [f[n][j] for n in ("estimated_z", "true_pose_z", "truth_z")]
        valid = [np.isfinite(s) for s in sparse]
        assert valid[0][ab[0]] and not valid[1][ab[0]] and not valid[2][ab[0]]
        assert valid[0][ab[1]] and valid[1][ab[1]] and not valid[2][ab[1]]
        for field, obs in zip([*dense, ref], sparse, strict=True):
            ix, iy = (100*PELVIS_GRID).round().astype(int).transpose(2,0,1)
            np.testing.assert_allclose(field[ix - gx[0], iy - gy[0]], obs, atol=1e-6)
        xy = np.array([f["xy_true"][j][idx] for idx in ab])
    rgb, uv = scene_image(cfg, qpos, xy)
    font_manager.fontManager.addfont(FONT)
    plt.rcParams.update({"font.family":font_manager.FontProperties(fname=FONT).get_name(),
                         "font.size":11, "axes.unicode_minus":False, "text.color":"#172d3a"})
    fig = plt.figure(figsize=(14.2, 6.05), facecolor="#fafaf7")
    fig.text(.045,.931,"踏脚石空洞误报",fontsize=22,weight="bold")
    fig.text(.045,.873,f"G1 行走   /   {t[j]:.3f} s   /   控制步 {steps[j]}   /   同一帧 128 × 80 深度",fontsize=12)
    ax = fig.add_axes([.04,.234,.345,.565])
    ax.imshow(rgb)
    ax.set_title("MuJoCo 实际位姿",loc="left",fontsize=14,pad=8)
    ax.set_axis_off()
    colors = ["#ff4b48","#ffbb42"]
    def mark(ax, px, py, k, shift):
        ax.scatter(px, py, s=110, facecolors="none", edgecolors=colors[k], linewidths=2, zorder=6)
        ax.annotate("AB"[k],(px,py),xytext=shift,textcoords="offset points",color="#172533",
                    ha="center",va="center",size=10,weight="bold",
                    bbox=dict(boxstyle="round,pad=0.13",fc=colors[k],ec="none"),zorder=7)
    for k,(u,v) in enumerate(uv):
        mark(ax,u,v,k,(8,11))
    cmap=LinearSegmentedColormap.from_list("terrain",["#265b86","#4da99e","#f4df80"])
    norm=Normalize(-2,3,clip=True)
    unknown, hole = "#bbc1c5", "#232a34"
    ex = (gy[0]-.5,gy[-1]+.5,gx[0]-.5,gx[-1]+.5)
    for i,(field,title) in enumerate(zip([*dense,ref],["估计位姿建图","真值位姿建图","碰撞地形真值"],strict=True)):
        ax = fig.add_axes([.421+i*.193,.235,.155,.54])
        cm = cmap.with_extremes(bad=unknown if i<2 else hole)
        ax.imshow(field*100,origin="lower",extent=ex,cmap=cm,norm=norm,interpolation="nearest")
        ax.invert_xaxis()
        ax.set_xticks([40,0,-40]);ax.set_yticks([-30,10,50,90])
        ax.tick_params(length=2,labelsize=9,pad=2)
        ax.set_title(title,fontsize=13,pad=9)
        ax.set_xlabel("横向（cm，左为正）",fontsize=9,labelpad=2)
        if i==0:
            ax.set_ylabel("前后（cm，前为正）",fontsize=9,labelpad=1)
        for side in ax.spines.values():
            side.set_visible(False)
        x,y=100*PELVIS_GRID.transpose(2,0,1)
        ax.scatter(y,x,s=7,facecolors="white",edgecolors="#1b2734",linewidths=.55)
        for k,idx in enumerate(ab):
            mark(ax,y[idx],x[idx],k,(-9,9))
    fig.text(.044,.167,"A    仅估计位姿报高",fontsize=13,weight="bold",color="#ad3635")
    fig.text(.044,.107,"B    两种位姿均报高",fontsize=13,weight="bold",color="#98601c")
    fig.text(.42,.133,"白点为骨盆 7×5 读数位置",fontsize=10)
    fig.text(.42,.078,"灰色为地图未知，深灰为真实空洞",fontsize=10)
    cax = fig.add_axes([.738,.129,.225,.018])
    bar = fig.colorbar(matplotlib.cm.ScalarMappable(norm=norm,cmap=cmap), cax=cax,
                       orientation="horizontal",ticks=[-2,-1,0,1,2,3],extend="both")
    bar.ax.tick_params(labelsize=9,length=2)
    bar.set_label("世界高度（cm）",fontsize=10,labelpad=1)
    fig.savefig(OUT / "synchronized_2p500.png",dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
