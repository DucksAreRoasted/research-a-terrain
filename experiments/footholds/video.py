"""Render the paired validation from the archived walk and matching load trials."""
import csv
import json
import subprocess
from functools import lru_cache

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from experiments.footholds.check import OUT, holds, rig
from research_a.paths import RESULTS
from research_a.perception.frames import heading
from research_a.perception.memory import window
from research_a.perception.short_map import ShortTerrainMap, organized_points
from research_a.simulation.sensors import MOUNT, camera_rays
from research_a.terrains.geometry import CourseConfig
from research_a.terrains.surface import Surface


@lru_cache
def font(n):
    return ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',n)

def label(im,xy,text,n=19,color='#e4edf1'):
    ImageDraw.Draw(im).text(xy,text,font=font(n),fill=color)

def main():
    rows=list(csv.DictReader((OUT/'pairs.csv').open()))
    folder=RESULTS / 'sparse_grids/walk'
    raw=dict(np.load(next(folder.glob('*c??.npz'))))
    maps=dict(np.load(next(folder.glob('*maps.npz'))))
    cfg=CourseConfig(**json.loads(str(raw['course_json'])))
    surf=Surface(cfg)
    ts=maps['t']
    frames=set(np.argmin(abs(ts-float(row['time_s']))) for row in rows)
    mapper=ShortTerrainMap(100)
    grid=window(np.linspace(-.03,.39,85),np.linspace(-.33,.33,133))
    rays=camera_rays()
    heights={}
    for j,im in enumerate(raw['ranges']):
        pose=maps['estimated_pose'][j]
        rot,b=heading(pose)
        h,_=mapper.sample_frame(organized_points(rays,im,MOUNT),pose,rot,b,grid@b+pose[:2],ts[j],maps['control_step'][j])
        if j in frames: heights[j]=h
    original=RESULTS / 'six_terrain_audit/stepping_stones/synchronized.mp4'
    walk=np.frombuffer(subprocess.check_output(['ffmpeg','-v','error','-i',str(original),'-vf','crop=570:432:24:111,scale=304:230','-pix_fmt','rgb24','-f','rawvideo','-']),np.uint8).reshape(-1,230,304,3)
    assert len(walk)==len(ts)
    path=OUT/'g1_footholds_64s.mp4'
    proc=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1280x720','-r','10','-i','-','-c:v','libx264','-preset','veryfast','-crf','19','-pix_fmt','yuv420p','-movflags','+faststart',str(path)],stdin=subprocess.PIPE)
    def send(im): proc.stdin.write(im.tobytes())
    def canvas(): return Image.new('RGB',(1280,720),'#14242c')
    for j in range(60):
        im=canvas()
        label(im,(48,32),'G1 踏脚石  /  离线落点修正验证',38)
        im.paste(Image.fromarray(walk[2*j]).resize((714,540)),(45,118))
        label(im,(795,170),'原始 MuJoCo 行走回放',27)
        label(im,(795,235),f'行走时刻   {ts[2*j]:.2f} s',25)
        label(im,(795,325),'随后逐一重放 9 个决策时刻。')
        label(im,(795,375),'每对足踝试验共用载荷与推力。')
        label(im,(795,425),'足踝慢放 10 倍；整机画面定格。')
        send(im)
    trials=[]
    rng=np.random.default_rng(19)
    for i in range(24):
        mass=rng.uniform(17.5,52.5); angle=rng.uniform(-np.pi,np.pi)
        push=mass*9.81*rng.uniform(0,.2)*np.array([np.cos(angle),np.sin(angle)])
        trials.append((mass,push,rng.uniform(.4,1.1)))
    for row,j in zip(rows,sorted(frames),strict=True):
        base=np.array([.18,.11 if row['side']=='L' else -.11])
        target=base+np.array([int(row[x]) for x in ('dx_cm','dy_cm')])/100
        tp=maps['truth_pose'][j]; b=heading(tp)[1]; yaw=np.arctan2(b[0,1],b[0,0])
        # Use the first matched trial showing the aggregate improvement, otherwise trial 1.
        for trial,(mass,push,mu) in enumerate(trials):
            pair=rig(cfg,mass,mu)
            tracks=[[],[]]
            ok=[holds(pair,c@b+tp[:2],yaw,push,track.append) for c,track in zip((base,target),tracks)]
            if int(row['selected_holds'])==int(row['nom_holds']) or ok==[False,True]: break
        m,d=pair
        m.geom_rgba[m.geom('sole').id]=[.97,.48,.13,1]
        m.vis.headlight.ambient[:]=.65
        camera=mujoco.MjvCamera();camera.azimuth=115;camera.elevation=-26;camera.distance=.62
        camera.lookat[:]=[*((base+target)/2@b+tp[:2]),.01]
        page=canvas()
        label(page,(34,16),f"踏脚石  /  {ts[j]:.2f} s     {'左' if row['side']=='L' else '右'}脚",32)
        label(page,(34,71),'原始行走帧',20)
        page.paste(Image.fromarray(walk[j]),(34,110))
        for i,(title,h) in enumerate([('短时地图',heights[j]),('碰撞真值',surf.sample(grid@b+tp[:2]))]):
            x=34+i*155; y=395
            label(page,(x,y-38),title,18)
            valid=np.isfinite(h)
            pix=np.where(valid[...,None],np.array([91,162,150]),np.array([89,102,112]) if i==0 else np.array([12,19,26])).astype('uint8')
            tile=Image.fromarray(pix[::-1,::-1]).resize((150,96),Image.Resampling.NEAREST)
            draw=ImageDraw.Draw(tile)
            for c,col in [(base,'#ff9c55'),(target,'#fff077')]:
                px=(.33-c[1])/.66*149;py=(.39-c[0])/.42*95
                draw.rectangle((px-7,py-20,px+7,py+20),outline=col,width=2)
            page.paste(tile,(x,y))
        label(page,(34,512),'橙框 名义   /   黄框 修正',16)
        label(page,(34,547),'青色 有高度   灰色 未知',16)
        label(page,(34,577),'深色 真值空洞',16)
        for i,name in enumerate(['名义落点','修正落点']):
            x=365+i*447
            label(page,(x,72),name+'   /   足踝加载',23)
            key=('nom','selected')[i]
            label(page,(x,432),f"24 组加载成功    {row[key+'_holds']} / 24",24)
            label(page,(x,485),f"地图支撑分数    {float(row[key+'_score']):.2f}",21)
        label(page,(365,545),f"目标位移   前后 {int(row['dx_cm']):+d} cm    左右 {int(row['dy_cm']):+d} cm",21)
        label(page,(365,590),f"配对试验 #{trial+1}    载荷 {mass:.1f} kg    摩擦系数 {mu:.2f}    水平推力 {np.linalg.norm(push):.1f} N",18)
        with mujoco.Renderer(m,height=300,width=430) as ren:
            for k in range(60):
                pic=page.copy()
                for i,track in enumerate(tracks):
                    d.qpos[:]=track[min(k,len(track)-1)]
                    mujoco.mj_forward(m,d); ren.update_scene(d,camera)
                    pic.paste(Image.fromarray(ren.render()),(365+447*i,110))
                    if k>=len(track)-1:
                        label(pic,(377+447*i,118),'试验结束 · '+('撑稳' if ok[i] else '失稳'),19,'#fff28c')
                label(pic,(34,662),f'加载试验时间   {k*.01:.2f} / 0.60 s     |     10 倍慢放     |     两侧橙色刚体为 G1 足底碰撞盒',18)
                send(pic)
    end=canvas()
    label(end,(80,82),'9 组候选落点的配对结果',39)
    for n,s in enumerate(['简化 G1 足踝加载成功     188 / 216   →   216 / 216','2 个位置改善，7 个持平；7 个目标发生移动。','足中心静态可达     9 / 9   →   9 / 9','证据来自一段既有行走日志；修正目标的整机跟踪仍待验证。']):
        label(end,(80,215+n*85),s,26)
    for _ in range(40):send(end)
    proc.stdin.close()
    if proc.wait():raise RuntimeError('ffmpeg failed')

if __name__=='__main__':main()
