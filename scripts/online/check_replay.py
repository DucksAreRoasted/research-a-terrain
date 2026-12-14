"""M0.3 headless collection and window audit. No optimizer steps."""

import argparse
import json
import platform
import subprocess
import time
from importlib.metadata import version

import torch

from research_a.online.collector import PROFILES, ColdActor, Collector, proprioception
from research_a.online.env import FlatG1
from research_a.paths import RESULTS


def audit(b, joints):
    ids = b["episode"]
    if not (ids == ids[:, :1]).all() or not (b["step"].diff(dim=1) == 1).all():
        raise RuntimeError("Cross-episode or nonconsecutive sample")
    if (b["fallen"] | b["timeout"])[:, :-1].any():
        raise RuntimeError("Interior termination")
    torch.testing.assert_close(
        b["target"][:, :-1], b["previous"][:, 1:], rtol=0, atol=0
    )
    torch.testing.assert_close(b["contact"][:, 1:], b["next_contact"][:, :-1])
    torch.testing.assert_close(b["target"], joints.targets(b["action"] + b["noise"]))
    torch.testing.assert_close(
        b["history"][:, -1],
        proprioception(b["state"][:, 0], joints.default, b["previous"][:, 0]),
    )
    if any(v.requires_grad for v in b.values()):
        raise RuntimeError("Unexpected gradient path through replay")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--profile", choices=PROFILES, required=True)
    p.add_argument("--rounds", type=int, default=100)
    p.add_argument("--seed", type=int, default=108)
    args = p.parse_args()
    if args.rounds < 2:
        p.error("at least two rounds are required for one window")
    n, batch = PROFILES[args.profile]
    torch.manual_seed(args.seed)
    env = FlatG1(n, foot_sensors=True)
    actor = ColdActor().to(env.device).eval()
    c = Collector(env, actor, seed=args.seed + 1)
    rng = torch.Generator(device=env.device).manual_seed(args.seed + 2)
    r = c.replay
    stats = env.steps.new_zeros(4)
    sampled = skips = 0
    folder = RESULTS / "m0_3"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{args.profile}_{args.rounds}_{args.seed}.jsonl"
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    begin = time.perf_counter()
    with path.open("x") as log:

        def record(row):
            print(json.dumps(row, sort_keys=True), file=log, flush=True)

        record(
            {
                "profile": args.profile,
                "seed": args.seed,
                "envs": n,
                "batch": batch,
                "gpu": torch.cuda.get_device_name(),
                "capacity": r.capacity,
                "python": platform.python_version(),
                "cuda": torch.version.cuda,
                "collect_steps": 5,
                "samples_per_round": 4,
                "max_episode_steps": env.max_steps,
                "commit": subprocess.check_output(
                    ["git", "rev-parse", "HEAD"], text=True
                ).strip(),
                "packages": {
                    k: version(k)
                    for k in ("torch", "mjlab", "mujoco", "mujoco-warp", "warp-lang")
                },
            }
        )
        for i in range(args.rounds):
            stats += c.collect()
            for _ in range(4):
                b = r.sample(batch, generator=rng)
                if b is None:
                    skips += 1
                    if i:
                        raise RuntimeError("Unexpected empty pool")
                    continue
                audit(b, env.joints)
                sampled += batch
            if (i + 1) % 20 == 0 or i + 1 == args.rounds:
                torch.cuda.synchronize()
                elapsed = time.perf_counter() - begin
                falls, timeouts, clipped, active = stats.tolist()
                total = n * r.count
                metrics = {
                    "rounds": i + 1,
                    "transitions": total,
                    "wraps": r.count // r.capacity,
                    "windows": sampled,
                    "skipped_insufficient": skips,
                    "falls": falls,
                    "timeouts": timeouts,
                    "saturation": clipped / (29 * total),
                    "contact_fraction": active / (2 * total),
                    "seconds": elapsed,
                    "transitions_per_s": total / elapsed,
                    "optimizer_steps": 0,
                    "replay_bytes": sum(x.nbytes for x in r.data.values())
                    + r.generation.nbytes,
                    "torch_peak_bytes": torch.cuda.max_memory_allocated(),
                }
                record(metrics)
                print(json.dumps(metrics), flush=True)
        if not sampled or not active:
            raise RuntimeError("Missing audited windows or foot contacts")


if __name__ == "__main__":
    main()
