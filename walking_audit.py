"""Compare synchronized dense G1 observations to the continuous collision geometry."""
import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

from contact_odometry import contact_switches
from dense_observations import DenseObservations, PELVIS_GRID, SOLE_GRID, sole_bases
from terrain_course import CourseConfig, generate, terrain_xml
from walking_maps import heading
from walking_trial import PLAYGROUND, FEET_NAMES, walking_scene


class Surface:
    def __init__(self, cfg):
        self.parts, self.spawn = generate(cfg)
        self.start = self.parts[0].top[:, 0].max() - self.spawn[0]
        self.end = self.parts[1].top[:, 0].min() - self.spawn[0]

    def sample(self, xy):
        shape = xy.shape[:-1]
        points = xy.reshape(-1, 2) + self.spawn[:2]
        order = points[:, 0].argsort()
        points = points[order]
        x, y = points.T
        height = np.full(len(x), -np.inf)
        for part in self.parts:
            v = part.top
            i, j = np.searchsorted(x, [v[:,0].min()-1e-10, v[:,0].max()+1e-10])
            selected = i + np.flatnonzero((y[i:j] >= v[:,1].min()-1e-10) & (y[i:j] <= v[:,1].max()+1e-10))
            if not len(selected):
                continue
            edges = np.roll(v, -1, axis=0)-v
            dx = x[selected,None]-v[:,0]
            dy = y[selected,None]-v[:,1]
            selected = selected[np.all(edges[:,0]*dy - edges[:,1]*dx >= -1e-10, axis=1)]
            n = np.cross(edges[0], edges[1])
            z = v[0,2] - (points[selected]-v[0,:2]) @ n[:2]/n[2]
            height[selected] = np.maximum(height[selected],z)
        out = np.empty_like(height)
        out[order] = np.where(np.isfinite(height), height, np.nan)
        return out.reshape(shape)

    def zone(self, xy):
        return ((xy[...,0] >= self.start) & (xy[...,0] <= self.end)
                & (abs(xy[...,1]) < self.spawn[1]))


def score(estimate, truth, zone):
    valid = zone & np.isfinite(truth) & np.isfinite(estimate)
    err = abs(estimate[valid]-truth[valid])*100
    supported = int(np.sum(zone & np.isfinite(truth)))
    void = zone & np.isnan(truth)
    return dict(paired=len(err), supported=supported, coverage_pct=100*len(err)/supported if supported else None,
                mae_cm=float(err.mean()) if err.size else None,
                p95_cm=float(np.percentile(err,95)) if err.size else None,
                over_5cm=int(np.sum(err>5)), void=int(void.sum()),
                finite_over_void=int(np.sum(void & np.isfinite(estimate))))


def touchdowns(loads, times):
    switches = contact_switches(loads)
    for side, active in enumerate(switches.T):
        hits = np.flatnonzero(active)
        for run in np.split(hits, np.flatnonzero(np.diff(times[hits]) > .022001)+1):
            if not len(run):
                continue
            i = run[0]
            prior = np.searchsorted(times,times[i]-.080)
            if times[i]<.080 or active[prior:i].any() or times[run[-1]]-times[i]<.019999:
                continue
            yield i,side


def assess(directory):
    raw_path, = directory.glob('g1_walk_*_c??.npz')
    raw = dict(np.load(raw_path))
    maps = dict(np.load(raw_path.with_name(raw_path.stem+'_mujoco_maps.npz')))
    cfg = CourseConfig(**json.loads(str(raw['course_json'])))
    model = mujoco.MjModel.from_xml_string(walking_scene(PLAYGROUND, course=cfg))
    fk = mujoco.MjData(model)
    grids = DenseObservations(model,100)
    surface = Surface(cfg)
    indices = raw['camera_index']
    np.testing.assert_array_equal(maps['t'],raw['t'][indices])
    axes = np.stack([heading(p)[1] for p in maps['truth_pose']])
    centers = raw['foot_center_world'][indices,:,:2]
    truth_fields = {}
    scores = {}
    for name, grid in (('front', grids.front), ('feet', grids.soles),
                       ('pelvis_grid', PELVIS_GRID), ('sole_grid', SOLE_GRID)):
        if 'dense_' + name + '_height' not in maps:
            continue
        if name == 'sole_grid':
            bases = []
            for j, i in enumerate(indices):
                fk.qpos[:7] = raw['truth_pose'][i]
                fk.qpos[7:] = raw['q'][i]
                mujoco.mj_kinematics(model, fk)
                bases.append(sole_bases(fk.geom_xmat[grids.foot_ids], axes[j]))
            xy = np.einsum('abi,tsij->tsabj', grid, bases) + centers[:,:,None,None,:]
        elif name == 'feet':
            xy = np.einsum('abi,tij->tabj',grid,axes)[:,None] + centers[:,:,None,None,:]
        else:
            xy = np.einsum('abi,tij->tabj',grid,axes) + maps['truth_pose'][:,None,None,:2]
        h = surface.sample(xy)
        zone = surface.zone(xy)
        truth_fields[name] = h.astype('f')
        # Sanity-check actual MJCF vertical rays, including unsupported locations.
        rm = mujoco.MjModel.from_xml_string(terrain_xml(cfg))
        rd = mujoco.MjData(rm)
        mujoco.mj_forward(rm,rd)
        rng = np.random.default_rng(7)
        sample_ids = rng.choice(h.size, size=min(256, h.size), replace=False)
        for idx in sample_ids:
            dist = mujoco.mj_ray(rm,rd,np.r_[xy.reshape(-1,2)[idx],5.],np.array([0.,0.,-1.]),
                                 None,True,-1,np.empty(1,np.int32))
            np.testing.assert_allclose(h.flat[idx],5.-dist if dist>=0 else np.nan,atol=1e-5)
        rel = maps['dense_'+name+'_height']
        shape = (-1,)+(1,)*(rel.ndim-1)
        origin_z = maps['estimated_pose'][:,2]
        if name != 'feet':
            origin_z = maps.get('dense_front_origin_z', origin_z)
        if name in ('pelvis_grid', 'sole_grid'):
            origin_z = maps.get('dense_grid_origin_z', origin_z)
        world = rel + origin_z.reshape(shape)
        scores[name] = score(world,h,zone)
        scores[name]['relative_mae_cm'] = score(rel,h-maps['truth_pose'][:,2].reshape(shape),zone)['mae_cm']
        if name == 'pelvis_grid':
            rear = grid[:, 0, 0] < 0
            scores['pelvis_grid_rear'] = score(world[:, rear], h[:, rear], zone[:, rear])
        if name=='feet':
            for side,label in enumerate(FEET_NAMES):
                scores[label]=score(world[:,side],h[:,side],zone[:,side])

    events=[]
    for i,side in sorted(touchdowns(raw['foot_load'],raw['t'])):
        geom = model.geom(FEET_NAMES[side]).id
        fk.qpos[7:] = raw['q'][i]
        fk.qpos[:7] = maps['pose_500hz'][i]
        mujoco.mj_kinematics(model,fk)
        estimated = fk.geom_xpos[geom].copy()
        fk.qpos[:7] = raw['truth_pose'][i]
        mujoco.mj_kinematics(model,fk)
        actual=fk.geom_xpos[geom].copy()
        np.testing.assert_allclose(actual,raw['foot_center_world'][i,side],atol=1e-8)
        a,b,c=model.geom_size[geom]
        u,v=np.meshgrid(np.linspace(-a,a,19),np.linspace(-b,b,7),indexing='ij')
        sole=np.stack([u,v,np.full_like(u,-c)],axis=-1)@fk.geom_xmat[geom].reshape(3,3).T+actual
        h=surface.sample(sole[...,:2])
        tag = 'risk' if np.isnan(h).any() or np.ptp(h)>.04 else 'level'
        j=np.searchsorted(indices,i)-1
        # Query the previous image at the realized footprint in corresponding local coordinates.
        loc=(sole[...,:2]-centers[j,side])@axes[j].T
        ij=np.floor((loc+.4)/.02).astype(int)
        inside=np.all((ij>=0)&(ij<40),axis=-1)
        obs=np.full(u.shape,np.nan)
        obs[inside]=maps['dense_feet_height'][j,side,ij[...,0][inside],ij[...,1][inside]]
        known=obs[np.isfinite(obs)]
        pred='unknown'
        if known.size and np.ptp(known)>.04:
            pred='risk'
        elif known.size==obs.size:
            pred='level'
        events.append(dict(t_s=float(raw['t'][i]),side=FEET_NAMES[side],in_zone=bool(surface.zone(actual[:2])),
                           truth_xy=actual[:2].tolist(),estimated_xy=estimated[:2].tolist(),
                           xy_error_cm=float(100*np.linalg.norm(estimated[:2]-actual[:2])),
                           truth_footprint=tag,prior_map_footprint=pred,prior_map_t=float(maps['t'][j])))
    scores.update(patch=str(raw['patch_id']),kind=cfg.kind,difficulty=cfg.difficulty,
                  duration_s=float(raw['t'][-1]),last_frame_s=float(maps['t'][-1]),terminal=str(raw['status']),
                  forward_m=float(raw['truth_pose'][-1,0]-raw['truth_pose'][0,0]),events=events)
    np.savez_compressed(directory/'surface_truth.npz',**truth_fields,t=maps['t'])
    (directory/'audit.json').write_text(json.dumps(scores,indent=2)+'\n')
    print(cfg.kind,directory.name,scores['front']['mae_cm'],scores['feet']['mae_cm'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('directories',type=Path,nargs='+')
    for directory in p.parse_args().directories:
        assess(directory)
