"""Compare completed steady windows. Exclude setup, replay priming and checkpoint I/O."""

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean


def local(path, window=40):
    cfg = json.loads((path / "config.json").read_text())
    rows = list(map(json.loads, (path / "metrics.jsonl").read_text().splitlines()))
    if len(rows) != cfg["rounds"] or len(rows) <= window or window <= 0:
        raise ValueError(f"Incomplete run or invalid timing window: {path}")
    start, end = rows[-window-1], rows[-1]
    recent = rows[-window:]
    if [r["round"] for r in rows] != list(range(1, len(rows)+1)):
        raise ValueError("Missing iterations")
    if any(not r["actor_graph_captured"] or not r["fpm_active"] or
           not all(math.isfinite(r[k]) for k in ("actor_loss", "critic_loss", "wm_loss"))
           for r in recent):
        raise ValueError("Uncaptured graph, inactive FPM or nonfinite loss")
    if end["actor_updates"]-start["actor_updates"] != window or (
        end["wm_updates"]-start["wm_updates"] != cfg["wm_updates"]*window
    ):
        raise ValueError("Missing updates")
    ticks = sum(cfg["steps"] or (2 + (r["round"] % 2 == 0)) for r in recent)
    steps = end["transitions"]-start["transitions"]
    if steps != ticks*cfg["envs"]:
        raise ValueError("Unexpected physical transition count")
    dt = end["time_s"]-start["time_s"]
    phases = {k: mean(r[k] for r in recent) for k in (
        "collect_s", "wm_s", "fpm_and_logging_s", "actor_critic_s", "publish_s", "simulation_s"
    ) if k in end}
    keys = ("checkpoint_sha256", "training_source_sha256", "seed", "envs", "steps", "batch",
            "wm_warmup", "wm_updates", "actor_batch", "actor_horizon", "critic_epochs", "fpm_steps",
            "fpm_batch", "actor_lr", "wm_backend", "actor_backend", "eval_rows",
            "async_collect", "async_after", "overlap_phase", "amp", "fpm_query_block", "profile_phases")
    return dict(settings={k: cfg[k] for k in keys if k in cfg},
                window=[start["round"]+1, end["round"]], steps_per_round=steps/window,
                seconds_per_round=dt/window, physical_steps_per_second=steps/dt,
                overlapping_rounds=sum(r.get("overlapping", False) for r in recent),
                fpm_update_rounds=sum("fpm_loss" in r for r in recent),
                sampled_device_peak_gib=max((r.get("cuda_device_peak_sampled_bytes", 0)
                                            for r in rows), default=0)/2**30 or None,
                torch_peak_gib=end["cuda_peak_bytes"]/2**30,
                mean_phase_seconds=phases)


def official(path, window=40):
    with (path / "train_log.csv").open() as f:
        # Upstream suppresses the header when resuming into a fresh directory.
        data = {int(r[0]): (float(r[1]), int(r[2])) for r in csv.reader(f)
                if r and r[0] != "iteration"}
    last = max(data)
    a,b = data[last-window],data[last]
    dt = (b[0]-a[0])*3600
    steps = b[1]-a[1]
    cfg = json.loads((path/"args.json").read_text())
    keys = ("num_envs", "utd", "wm_batch", "wm_batches", "pi_batch", "horizon",
            "critic_epochs", "critic_minibatches", "fpm_batch", "fpm_steps", "amp",
            "compile", "cudagraphs", "cg_imag", "async_collect", "eval_every", "quick_every")
    return dict(settings={k: cfg[k] for k in keys if k in cfg},
                window=[last-window+1,last], steps_per_round=steps/window,
                seconds_per_round=dt/window, physical_steps_per_second=steps/dt)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", type=Path, nargs="+")
    p.add_argument("--window", type=int, default=40)
    args = p.parse_args()
    print(json.dumps({path.name: (official if (path/"train_log.csv").exists() else local)(
        path, args.window) for path in args.runs}, indent=2, allow_nan=False))
