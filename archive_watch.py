from archive_course_checkpoint import archive
import os, json, time, signal, sys, traceback
from pathlib import Path

repo=Path.cwd()/'snapshots.git'
index=Path('archives')
out=Path('run')
def scan():
    for p in sorted(out.glob('models_*.pt'),key=lambda x:int(x.stem.split('_')[-1])):
        f=index/(p.stem+'.json')
        if not f.exists():
            record=archive(repo,p,zstd=True)
            record.update(repo=str(repo))
            f.with_suffix('.tmp').write_text(json.dumps(record)+'\n')
            f.with_suffix('.tmp').replace(f)
            print(time.ctime(),record,flush=True)
        # Raw weights remain until a verified duplicate exists on the laptop.
        ack=index/(p.stem+'.ok')
        if ack.exists() and ack.read_text().strip()==json.loads(f.read_text())['sha256']:
            if p.stat().st_nlink==1 and not any(q.exists() and p.samefile(q) for q in [out/'latest.pt',out/'best.pt']):
                p.unlink()
pid=int(sys.argv[1])
index.mkdir(exist_ok=True)
try:
    while not Path('formal.exit').exists() and Path(f'/proc/{pid}').exists():
        scan()
        time.sleep(5)
    scan()
    print('completed',time.ctime(),flush=True)
except Exception:
    traceback.print_exc()
    if Path(f'/proc/{pid}').exists() and b'train_terrain_wm.py' in Path(f'/proc/{pid}/cmdline').read_bytes():
        os.kill(pid,signal.SIGUSR1)
    raise

