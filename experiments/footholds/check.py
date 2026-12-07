"""Standalone paired foothold audit. Run with the project venv; no training."""
import csv
import json
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from experiments.mapping.walking_audit import touchdowns
from research_a.paths import RESULTS
from research_a.perception.frames import heading
from research_a.perception.memory import window
from research_a.perception.short_map import ShortTerrainMap, organized_points
from research_a.simulation.sensors import MOUNT, camera_rays
from research_a.terrains.generator import terrain_xml
from research_a.terrains.geometry import CourseConfig
from research_a.terrains.surface import Surface

OUT = RESULTS / "stone_footholds"


def rig(cfg, mass, friction):
    root = ET.fromstring(terrain_xml(cfg))
    ET.SubElement(root, 'compiler', angle='radian')
    ET.SubElement(root, 'option', timestep='.002')
    for geom in root.iter('geom'):
        geom.set('friction', f'{friction} .005 .0001')
    body = ET.fromstring(f'''<body name="load"><freejoint/>
    <inertial pos="0 0 .12" mass="{mass}" diaginertia=".35 .35 .2"/>
    <body><joint axis="0 1 0" range="-.85 .52" stiffness="55" damping="3"/>
    <inertial pos="0 0 0" mass=".074" diaginertia=".00002 .00002 .00001"/>
    <body pos="0 0 -.017558"><joint axis="1 0 0" range="-.26 .26" stiffness="55" damping="3"/>
    <geom name="sole" type="box" pos=".04 0 -.029" size=".09 .03 .008" mass=".608" friction="{friction} .005 .0001"/>
    </body></body></body>''')
    root.find('worldbody').append(body)
    m = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'))
    return m, mujoco.MjData(m)


def holds(pair, xy, yaw, push, record=None):
    m,d = pair
    mujoco.mj_resetData(m,d)
    d.qpos[:3] = [*(xy - .04*np.array([np.cos(yaw), np.sin(yaw)])), .145]
    d.qpos[3:7] = [np.cos(yaw/2),0,0,np.sin(yaw/2)]
    sole = m.geom('sole').id
    anchor = None
    drift = 0.
    for k in range(300):
        mujoco.mj_forward(m,d)
        if record is not None and k % 5 == 0:
            record(d.qpos.copy())
        up = d.xmat[1].reshape(3,3)[:,2]
        d.xfrc_applied[1,3:] = 35*np.cross(up,[0,0,1])-2*d.cvel[1,:3]
        d.xfrc_applied[1,:2] = push if 90 <= k < 165 else 0.
        pos = d.geom_xpos[sole]
        touching = any(sole in c.geom for c in d.contact)
        if touching and anchor is None:
            anchor = pos[:2].copy()
        if anchor is not None:
            drift = max(drift, np.linalg.norm(pos[:2]-anchor))
        if pos[2] < -.15:
            return False
        mujoco.mj_step(m,d)
    return bool(touching and drift < .035 and d.geom_xmat[sole,8] > np.cos(np.deg2rad(18)))


def main():
    folder = RESULTS / 'sparse_grids/walk'
    r=np.load(next(folder.glob('*c??.npz')))
    old=np.load(next(folder.glob('*maps.npz')))
    cfg=CourseConfig(**json.loads(str(r['course_json'])))
    surface=Surface(cfg)
    times=old['t']
    events={}
    for idx,side in touchdowns(r['foot_load'],r['t']):
        j=np.searchsorted(times,r['t'][idx]-.12,side='right')-1
        if j>=0 and surface.zone(r['foot_center_world'][idx,side,:2]):
            events[j]=side
    rays=camera_rays()
    mapper=ShortTerrainMap(100)
    offsets=window(np.arange(-4,5)*.02,np.arange(-4,5)*.02).reshape(-1,2)
    footprint=window(np.linspace(-.09,.09,9),np.linspace(-.03,.03,5))
    rng=np.random.default_rng(19)
    trials=[]
    for _ in range(24):
        mass=rng.uniform(17.5,52.5)
        direction=rng.uniform(-np.pi,np.pi)
        push=mass*9.81*rng.uniform(0,.2)*np.array([np.cos(direction),np.sin(direction)])
        trials.append((rig(cfg,mass,rng.uniform(.4,1.1)),push))
    rows=[]
    for j,im in enumerate(r['ranges']):
        pose=old['estimated_pose'][j]
        rot,basis=heading(pose)
        side=events.get(j,0)
        sign=1 if side==0 else -1
        base=np.array([.18,sign*.11])
        candidates=base+offsets
        patches=candidates[:,None,None,:]+footprint
        local=organized_points(rays,im,MOUNT)
        h,_=mapper.sample_frame(local,pose,rot,basis,patches@basis+pose[:2],times[j],old['control_step'][j])
        if j not in events:
            continue
        # Fraction of sole samples within 3 cm of the median observed surface.
        med=np.ma.median(np.ma.masked_invalid(h.reshape(len(h),-1)),axis=1).filled(np.nan)
        scores=(abs(h-med[:,None,None])<=.03).mean(axis=(1,2))
        reachable=(np.linalg.norm(offsets,axis=1)<=.08+1e-8)&(sign*candidates[:,1]>=.05)
        best=np.argmax(np.where(reachable,scores-1.5*np.linalg.norm(offsets,axis=1),-np.inf))
        tp=old['truth_pose'][j]
        tb=heading(tp)[1]
        yaw=np.arctan2(tb[0,1],tb[0,0])
        counts=[]
        for k in (40,best):
            xy=candidates[k]@tb+tp[:2]
            counts.append(sum(holds(pair,xy,yaw,push) for pair,push in trials))
        rows.append(dict(time_s=round(float(times[j]),3),side=('L','R')[side],dx_cm=round(offsets[best,0]*100),
                         dy_cm=round(offsets[best,1]*100),nom_score=scores[40],selected_score=scores[best],
                         nom_holds=counts[0],selected_holds=counts[1],trials=len(trials),
                         within_envelope=int(reachable[best])))
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT/'pairs.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]); w.writeheader(); w.writerows(rows)
    print(rows,flush=True)

if __name__=='__main__':
    main()
