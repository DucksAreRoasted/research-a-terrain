import sys,gc,json,torch,numpy as np
from pathlib import Path
from evaluate_flat_pilot import flat_outcomes
from probe_flat_exploration import setup
from research_a.online.continuous_course import scaled_spec
from research_a.online.terrain_course import TerrainCourse, stage_specs
from research_a.terrains.geometry import KINDS
@torch.no_grad()
def replay(n,ema,seed=2617):
    from archive_course_checkpoint import restore
    root=Path('..').resolve()
    p=root/'run'/f'models_{n}.pt'
    record=json.loads((root/'archives'/f'models_{n}.json').read_text())
    if not p.exists():
        p=Path(f'copy{n}.pt')
        restored=restore(root/'snapshots.git',record['ref'],p)
        assert restored['sha256']==record['sha256']
    cp=torch.load(p,weights_only=True,mmap=True,map_location='cpu')
    if p.parent==Path('.'): p.unlink()
    assert cp['round']==n and cp['ppo_optimizer'] is None
    key,cfg=next((k,c) for k,c in stage_specs('D','validation',[9],box_layout=cp['config']['box_layout']) if c.kind==KINDS[0])
    atlas=TerrainCourse([(key,scaled_spec(cfg,0))],pit_floor=cp['config']['pit_floor'])
    c,geo,initial=setup(cp,cp,atlas,seed,128,ema,amplitude=0.,steps=250)
    assert c.env.cold is None
    geo.configure_world(cp['config'],atlas)
    geo.reward=c.env.feedback_reward
    c.collect(250,update_norm=False)
    d=c.replay.data
    outcomes=flat_outcomes(c)
    world=0
    row=outcomes[world]
    t=row['steps']
    q=torch.cat((d['state'][:1,world,:36],d['next_state'][:t,world,:36]),0).cpu().numpy()
    forces=d['foot_force'][:t,world,:,2].cpu().numpy()
    name=('ema' if ema else 'actor')+str(n)
    print(name,initial[:12],row,q[0,:3],q[-1,:3],flush=True)
    np.savez(name+'.npz',q=q,forces=forces)
    Path(name+'.json').write_text(json.dumps(dict(round=n,sha256=record['sha256'],ema=ema,seed=seed,world=world,initial=initial,fallen=bool(d['fallen'][t-1,world]),outcome=row,all_128=outcomes),indent=2))
for n in sys.argv[1:]:
    replay(abs(int(n)),int(n)>0)
    gc.collect()
    torch.cuda.empty_cache()

