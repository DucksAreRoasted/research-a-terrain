"""Secondary endpoint audit from realized 500 Hz contacts. May run alongside evaluation."""

import json
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from experiments.actor.audit_reward import replay
from experiments.actor.stability import OUT, SEEDS
from scripts.collect_world_model import digest


def check(path):
    r = json.loads(path.read_text())
    assert digest(path.with_suffix(".npz")) == r["trace"]
    data = replay((path.parent.parent, r))
    events = data["events"]
    assert events
    return dict(
        tid=r["tid"],
        mode=r["mode"],
        trace=r["trace"],
        seed=r["seed"],
        events=len(events),
        support=float(np.mean([e["support"] for e in events])),
        edge_risk=float(np.mean([e["edge_risk"] for e in events])),
    )


def main():
    tiles = json.loads((OUT / "protocol.json").read_text())["tiles"]
    with ProcessPoolExecutor(6) as pool:
        for seed in SEEDS:
            folder = OUT / str(seed)
            dest = folder / "contacts.json"
            if dest.exists():
                continue
            paths = {
                folder / "runs" / f"{m}_{tid}.json"
                for m in (
                    ["base", "actor", "masked"] if seed == 108 else ["actor", "masked"]
                )
                for tid in tiles
            }
            rows = []
            while paths:
                ready = sorted(
                    p
                    for p in paths
                    if p.exists() and time.time() - p.stat().st_mtime > 1
                )
                if not ready:
                    time.sleep(3)
                    continue
                rows.extend(pool.map(check, ready))
                paths.difference_update(ready)
            dest.write_text(json.dumps(rows, indent=2, allow_nan=False))
            print(seed, len(rows), flush=True)


if __name__ == "__main__":
    main()
