"""Render synchronized MuJoCo, estimated, reference and error panels (Pillow + ffmpeg)."""
import argparse
import json
import subprocess
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from research_a.robots.g1 import DEFAULT_MODEL, PLAYGROUND
from research_a.simulation.walking import walking_scene
from research_a.terrains.geometry import CourseConfig

NAMES = {"random_rough":"随机崎岖","stairs":"上下楼梯","gaps":"沟壑","stepping_stones":"离散踏脚石",
         "random_boxes":"随机方块","slopes_ridges":"斜坡与山脊"}
HEIGHT_CM = [-12,0,5,15,30,60,100]
COLORS = np.array([[36,43,103],[47,103,150],[56,159,154],[136,195,130],[220,215,111],[246,153,74],[181,64,50]])
UNKNOWN=(155,163,168)
VOID=(22,26,40)
FALSE=(219,45,85)
MAP_SIZE=178

def height_colors(h):
    cm = np.nan_to_num(h)*100
    return np.stack([np.interp(cm,HEIGHT_CM,COLORS[:,j]) for j in range(3)],axis=-1).astype('uint8')


def panels(est,truth):
    h=height_colors(est)
    h[~np.isfinite(est)]=UNKNOWN
    ref=height_colors(truth)
    ref[~np.isfinite(truth)]=VOID
    delta=np.abs(est-truth)*100
    err=np.zeros_like(h)
    for maximum,color in [(np.inf,(220,100,42)),(5,(230,184,92)),(2,(85,139,125))]:
        err[delta<=maximum]=color
    err[~np.isfinite(est)]=UNKNOWN
    err[~np.isfinite(truth)]=VOID
    err[~np.isfinite(truth)&np.isfinite(est)]=FALSE
    return [Image.fromarray(a[::-1,::-1]).resize((MAP_SIZE,MAP_SIZE),Image.Resampling.NEAREST) for a in [h,ref,err]]


def render(directory, mesh_dir,font_path):
    raw_path,=directory.glob('g1_walk_*_c??.npz')
    d=dict(np.load(raw_path))
    maps=dict(np.load(raw_path.with_name(raw_path.stem+'_mujoco_maps.npz')))
    truth=dict(np.load(directory/'surface_truth.npz'))
    audit=json.loads((directory/'audit.json').read_text())
    cfg=CourseConfig(**json.loads(str(d['course_json'])))
    ids=d['camera_index']
    np.testing.assert_array_equal(d['t'][ids],truth['t'])
    np.testing.assert_array_equal(maps['t'],truth['t'])
    m=mujoco.MjModel.from_xml_string(walking_scene(PLAYGROUND,mesh_dir,course=cfg))
    data=mujoco.MjData(m)
    cam=mujoco.MjvCamera()
    cam.azimuth=108; cam.elevation=-22;cam.distance=3.35
    m.vis.headlight.ambient[:]=.44
    fonts={s:ImageFont.truetype(str(font_path),s) for s in [16,18,20,22,28]}
    def label(draw,x,y,text,size=18,color='#273e49'):
        draw.text((x,y),text,font=fonts[size],fill=color)
    base=Image.new('RGB',(1280,784),'#f4f5f1')
    b=ImageDraw.Draw(base)
    label(b,24,12,NAMES[cfg.kind]+(' · 补充试验' if directory.name=='stairs_alternate' else ''),28)
    label(b,24,60,f"{str(d['patch_id'])}    |    L{round(11*cfg.difficulty)+1:02}/12    |    速度指令 {float(d['speed']):.2f} m/s",16)
    cols=[669,869,1069];rows=[110,306,502]
    for x,title in zip(cols,['前方  3 × 3 m','左脚  0.8 × 0.8 m','右脚  0.8 × 0.8 m']):
        label(b,x,62,title,18)
    for y,title in zip(rows,['估计','真值','误差']):
        label(b,610,y+73,title,20)
    label(b,24,561,'MuJoCo 动力学   /   实际关节与骨盆位姿',20)
    label(b,24,611,'地图向上为骨盆前方，向左为机器人左侧。',16)
    label(b,24,638,'脚图中心随各自足底移动。灰色表示缺少观测。',16)
    label(b,24,665,'末帧同步到相机曝光，保留到失稳前。',16)
    label(b,621,695,'高度（cm）',16)
    for j,h in enumerate(HEIGHT_CM):
        x=725+73*j;b.rectangle((x,697,x+21,713),fill=tuple(COLORS[j]));label(b,x+24,691,str(h),16)
    for j,(word,color) in enumerate([('≤2 cm',(85,139,125)),('2–5 cm',(230,184,92)),('>5 cm',(220,100,42)),('空洞报高',FALSE),('空洞',VOID),('未知',UNKNOWN)]):
        x=591+109*j;b.rectangle((x,737,x+16,753),fill=color);label(b,x+20,731,word,16)
    out=directory/'synchronized.mp4'
    proc=subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24',
        '-video_size','1280x784','-framerate',str(round(1 / np.median(np.diff(truth['t'])))),'-i','-','-an','-c:v','libx264','-preset','veryfast',
        '-crf','19','-pix_fmt','yuv420p','-movflags','+faststart',str(out)],stdin=subprocess.PIPE)
    try:
        with mujoco.Renderer(m,height=432,width=570) as renderer:
            for j,i in enumerate(ids):
                data.qpos[:7]=d['truth_pose'][i];data.qpos[7:]=d['q'][i]
                mujoco.mj_forward(m,data)
                cam.lookat[:]=[data.qpos[0]+.36,data.qpos[1],max(.44,data.qpos[2]-.23)]
                renderer.update_scene(data,camera=cam)
                canvas=base.copy()
                canvas.paste(Image.fromarray(renderer.render()),(24,111))
                draw=ImageDraw.Draw(canvas)
                label(draw,706,18,f"同步时刻 {truth['t'][j]:.2f} s    |    控制步 {maps['control_step'][j]}    |    前进 {d['truth_pose'][i,0]:.2f} m",20)
                label(draw,24,720,f"本段失稳终止于 {audit['duration_s']:.3f} s",18)
                for k,(field,side) in enumerate([('front',None),('feet',0),('feet',1)]):
                    h=maps['dense_'+field+'_height'][j]
                    z=truth[field][j]
                    if side is not None:h,z=h[side],z[side]
                    origin_z = maps['dense_front_origin_z'][j] if field=='front' and 'dense_front_origin_z' in maps else maps['estimated_pose'][j,2]
                    for y,im in zip(rows,panels(h+origin_z,z)):
                        canvas.paste(im,(cols[k],y))
                proc.stdin.write(canvas.tobytes())
                if j==max(0,len(ids)-10):canvas.save(directory/'snapshot.jpg',quality=92)
    finally:
        proc.stdin.close()
        if proc.wait()!=0:raise RuntimeError('video encoder failed')
    print(out,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('directories',type=Path,nargs='+')
    p.add_argument('--mesh-dir',type=Path,default=DEFAULT_MODEL.parent / "assets")
    p.add_argument('--font',type=Path,default=Path('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'))
    args=p.parse_args()
    for directory in args.directories:render(directory,args.mesh_dir,args.font)
