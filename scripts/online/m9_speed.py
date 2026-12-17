"""Check steady-state wall time including simulation and updates."""

import hashlib
import json
from pathlib import Path
import sys


def source_hash():
    # Match the continuous trainer source fingerprint.
    root = Path(__file__).resolve().parents[2]
    digest = hashlib.sha256()
    for source in [
        root / "scripts/online/train_terrain_wm.py",
        *sorted((root / "src/research_a").rglob("*.py")),
    ]:
        digest.update(str(source.relative_to(root)).encode())
        digest.update(hashlib.sha256(source.read_bytes()).digest())
    return digest.hexdigest()


def check(directory, profile="reach32"):
    horizon, batch = {"reach32": (32, 2048), "stride48": (48, 1280)}[profile]
    config = json.loads((directory / "config.json").read_text())
    required = dict(
        training_source_sha256=source_hash(),
        m9=True,
        preview_layout=profile,
        m9_version=2,
        actor_horizon=horizon,
        fpm_query_block=batch,
        hard_course=True,
        benchmark_only=True,
        envs=4096,
        actor_batch=batch,
        batch=2048,
        actor_backend="cuda-graph",
        wm_backend="cuda-graph",
        actor_compiler="inductor",
        support_replay=True,
        sensor_noise=True,
        wm_updates=8,
        amp="none",
        depth_cache_frames=56,
        critic_epochs=5,
        check_graph=True,
        rounds=80,
    )
    for key, expected in required.items():
        if config.get(key) != expected:
            raise ValueError(f"Unexpected benchmark option {key}")
    rows = [
        json.loads(line)
        for line in (directory / "metrics.jsonl").read_text().splitlines()
    ][-41:]
    if len(rows) != 41 or rows[-1]["round"] != config["rounds"]:
        raise ValueError("Incomplete benchmark")
    if not rows[-1].get("checked_online_fpm"):
        raise ValueError("No successful gradient check with live online FPM")
    for name in ("actor_hard_zone", "wm_hard_zone"):
        if not all(row["gait_unlocked"] and row[name]["total"] > 0 for row in rows[1:]):
            raise ValueError("Hard replay was not enabled")
        if not sum(row[name]["selected"] for row in rows[1:]):
            raise ValueError("No obstacle-zone samples in benchmark")
    times = []
    for prev, cur in zip(rows, rows[1:]):
        dt = cur["time_s"] - prev["time_s"]
        if not (
            cur["overlapping"]
            and cur["fpm_active"]
            and cur["horizon"] == horizon
            and cur["round"] == prev["round"] + 1
            and cur["round"] >= config["support_from"]
            and cur["actor_updates"] == prev["actor_updates"] + 1
            and cur["wm_updates"] == prev["wm_updates"] + 8
            and dt > 0
        ):
            raise ValueError("Incomplete training workload")
        times.append(dt)
    mean = sum(times) / len(times)
    print(f"M9 last 40 rounds: mean={mean:.4f}s p95={sorted(times)[37]:.4f}s")
    if mean > 0.8:
        raise SystemExit("Mean exceeds 0.8 s/round")


if __name__ == "__main__":
    check(Path(sys.argv[1]), *sys.argv[2:])
