"""Fixed-base, joint-limited swing-leg IK at the decision frame (nominal height)."""
import csv
import json

import mujoco
import numpy as np

from experiments.footholds.check import OUT
from research_a.paths import RESULTS
from research_a.perception.frames import heading
from research_a.robots.g1 import PLAYGROUND
from research_a.simulation.walking import walking_scene
from research_a.terrains.geometry import CourseConfig


def reachable(m,d,q,pose,name,xy,z):
    d.qpos[:7]=pose
    d.qpos[7:]=q
    ids=[i for i in range(m.njnt) if m.joint(i).name.startswith(name+'_') and
         any(v in m.joint(i).name for v in ('hip','knee','ankle'))]
    cols=m.jnt_dofadr[ids]
    addr=m.jnt_qposadr[ids]
    geom=m.geom(name+'_foot').id
    target=np.r_[xy,z]
    for _ in range(60):
        mujoco.mj_forward(m,d)
        err=target-d.geom_xpos[geom]
        if np.linalg.norm(err)<.01:
            return True
        jac=np.zeros((3,m.nv))
        mujoco.mj_jacGeom(m,d,jac,None,geom)
        j=jac[:,cols]
        dq=j.T@np.linalg.solve(j@j.T+.0001*np.eye(3),err)
        d.qpos[addr]=np.clip(d.qpos[addr]+np.clip(dq,-.12,.12),*m.jnt_range[ids].T)
    return False


def main():
    folder=RESULTS / 'sparse_grids/walk'
    raw=np.load(next(folder.glob('*c??.npz')))
    maps=np.load(next(folder.glob('*maps.npz')))
    cfg=CourseConfig(**json.loads(str(raw['course_json'])))
    m=mujoco.MjModel.from_xml_string(walking_scene(PLAYGROUND,course=cfg))
    d=mujoco.MjData(m)
    rows=list(csv.DictReader((OUT/'pairs.csv').open()))
    for row in rows:
        j=np.argmin(abs(maps['t']-float(row['time_s'])))
        pose=maps['truth_pose'][j]
        basis=heading(pose)[1]
        left=row['side']=='L'
        nom=np.array([.18,.11 if left else -.11])
        for key,offset in [('nom',[0,0]),('selected',[float(row['dx_cm'])/100,float(row['dy_cm'])/100])]:
            xy=(nom+offset)@basis+pose[:2]
            row[key+'_ik']=int(reachable(m,d,raw['q'][raw['camera_index'][j]],pose,'left' if left else 'right',xy,.008))
    with (OUT/'reach.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]); w.writeheader(); w.writerows(rows)

if __name__=='__main__':
    main()
