"""Measure real GPU depth replay independently of policy/physics. One cache size per process."""

import argparse
from collections import defaultdict
from contextlib import contextmanager, nullcontext
from unittest.mock import patch
import hashlib
import json
import threading
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch
import warp as wp

from research_a.models.rollout import unpack
from research_a.online.gpu_course_depth import FixedImaginedDepth, GpuCourseDepth
from research_a.online.terrain_course import TerrainCourse, course_specs


class KernelProfile:
    """Collect stream times on graph replay only. Exclude replay-prefix reconstruction."""

    def __init__(self):
        self.events = defaultdict(list)

    def timed(self, label, function, *args, **kwargs):
        start, end = (torch.cuda.Event(enable_timing=True, external=True) for _ in range(2))
        self.events[label].append((start, end))
        start.record()
        result = function(*args, **kwargs)
        end.record()
        return result

    @contextmanager
    def capture(self, sensor):
        launch = wp.launch
        fpm, btp = sensor.predictor.forward, sensor.btp.forward

        def kernel(op, dim, *args, **kwargs):
            label = op.key
            if label == "query_frames":
                label += f"_{dim[1]}"
            return self.timed(label, launch, op, dim, *args, **kwargs)

        with (
            patch.object(wp, "launch", kernel),
            patch.object(sensor.predictor, "forward", lambda *x: self.timed("fpm", fpm, *x)),
            patch.object(sensor.btp, "forward", lambda *x: self.timed("btp", btp, *x)),
        ):
            yield

    def times(self):
        return {k: sum(a.elapsed_time(b) for a, b in pairs) for k, pairs in self.events.items()}


def used():
    free, total = torch.cuda.mem_get_info()
    return total - free


def sentinel(sensor):
    """Exercise large byte offsets with real kernels and check untouched neighbours."""
    frames = sensor.surfaces.frames
    depth = wp.to_torch(frames.depth)
    flags = wp.to_torch(frames.flags)
    n = len(depth)
    ids = {0, n - 1}
    for stride in (40960, 10240, 10033, sensor.surfaces.cells * 4):
        for boundary in (2**31, 2**32, 2**33):
            i = boundary // stride
            if 2 <= i < n - 2:
                ids.add(i + 1)
    slots = torch.tensor(sorted(ids), device=sensor.device, dtype=torch.int32)
    neighbour = slots[:-1] + 1
    depth[neighbour] = 17.0
    flags[neighbour] = 123
    p = depth.new_tensor([1.0, 4.0, 0.8]).repeat(len(ids), 1)
    r = torch.eye(3, device=p.device).repeat(len(ids), 1, 1)
    sensor.surfaces.write(slots, p, r)
    for array in (depth, flags, wp.to_torch(frames.bounds)):
        torch.testing.assert_close(
            array[slots], array[0].expand_as(array[slots]), equal_nan=True
        )
    assert (depth[neighbour] == 17.0).all() and (flags[neighbour] == 123).all()
    assert depth[0].isfinite().any()
    return sorted(ids)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--envs", type=int, default=48)
    parser.add_argument("--starts", type=int, default=24)
    parser.add_argument("--cache", type=int, choices=(15, 24, 32, 64), required=True)
    parser.add_argument("--btp-weights", type=Path)
    parser.add_argument("--depth-bins", type=int)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--graph", action="store_true")
    parser.add_argument("--repeat-quarter", action="store_true")
    parser.add_argument("--profile-kernels", action="store_true")
    args = parser.parse_args()
    if args.profile_kernels and not (args.graph and args.btp_weights):
        parser.error("--profile-kernels requires --graph and --btp-weights")
    profiler = KernelProfile() if args.profile_kernels else None
    device = "cuda:0"
    torch.manual_seed(108)
    wp.init()
    torch.cuda.reset_peak_memory_stats()
    peak = [used()]
    phases = {}
    stop = threading.Event()

    def finish_phase(name, seconds):
        phases[name] = dict(
            seconds=seconds,
            sampled_device_peak_bytes=max(peak[0], used()),
            torch_peak_bytes=torch.cuda.max_memory_allocated(),
            torch_reserved_peak_bytes=torch.cuda.max_memory_reserved(),
        )
        torch.cuda.reset_peak_memory_stats()
        peak[0] = used()

    def monitor():
        while not stop.wait(0.01):
            peak[0] = max(peak[0], used())

    threading.Thread(target=monitor, daemon=True).start()
    result = dict(
        config={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        gpu=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        warp=wp.__version__,
        initial_device_bytes=peak[0],
    )
    start = perf_counter()
    atlas = TerrainCourse(course_specs("validation", [4]))
    n, b = args.envs, args.starts
    extra = {}
    if args.btp_weights:
        from research_a.online.btp import BodyTrajectory
        weights = torch.load(args.btp_weights, map_location="cpu", weights_only=True)
        body = BodyTrajectory().to(device).eval()
        body.load_state_dict(weights["btp"])
        extra.update(btp=body, forward_stride=2, fpm_weights=weights["fpm"], query_block=2048)
    cmd = torch.tensor([0.95, 0., 0.], device=device)
    sensor = GpuCourseDepth(
        atlas,
        n,
        device,
        actor_batch=b,
        cache_frames=args.cache,
        query_layout="tgi",
        fpm_online=True,
        mark_unknown=True,
        command=lambda state: cmd.expand_as(state[0]) if args.btp_weights else torch.zeros_like(state[0]),
        depth_bins=args.depth_bins,
        **extra,
    )
    if args.btp_weights:
        sensor.fpm_active.fill_(True)
        sensor.enable_noise(n, 109)
    result["depth_bins"] = sensor.surfaces.frames.bins
    result["tested_slots"] = sentinel(sensor)
    torch.cuda.synchronize()
    result["setup_and_first_kernel_s"] = perf_counter() - start
    finish_phase("setup_and_first_kernel", result["setup_and_first_kernel_s"])
    start = perf_counter()
    raw = torch.zeros(n, 71, device=device)
    raw[:, :3] = raw.new_tensor(atlas.origins)[torch.arange(n, device=device) % 6]
    raw[:, :4] += raw.new_tensor([0.4, 4.0, 0.85, 1.0])
    zero = torch.zeros(n, dtype=torch.long, device=device)
    for t in range(275):
        sensor.observe(raw, zero + t, zero, t)
        raw[:, 0] += 0.019
    replay = SimpleNamespace(
        capacity=200,
        data=dict(
            episode=zero.expand(200, -1),
            step=torch.arange(75, 275, device=device).roll(75)[:, None].expand(-1, n),
        ),
    )
    rows = torch.arange(b, device=device) % n
    ticks = 79 + torch.arange(b, device=device) * 196 // b
    # Repeat one quarter of starts to exercise reconstruction deduplication.
    duplicates = b // 4 if args.repeat_quarter else 0
    if duplicates:
        rows[-duplicates:] = rows[:duplicates]
        ticks[-duplicates:] = ticks[:duplicates]
    result["duplicate_starts"] = duplicates
    state = raw[rows].clone()
    state[:, 0] -= (275 - ticks) * 0.019
    states = []
    for k in range(32):
        x = state.clone()
        x[:, 0] += 0.019 * k
        states.append(unpack(x))

    def prepare():
        return sensor.branch(replay, dict(start=ticks, env=rows))

    fields = ("refs", "stamps", "start", "steps", "scratch", "rows")

    def run(branch):
        outputs = [branch(s) for s in states]
        return torch.stack(outputs) if args.btp_weights else outputs[-1]

    graph = None
    torch.cuda.synchronize()
    finish_phase("collect_and_prepare", perf_counter() - start)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for label in ("normal", "all_miss"):
            if label == "all_miss":
                sensor.slot_ticks.fill_(-1)
            elapsed = []
            kernel_ms = []
            for i in range(args.repeats + 3):
                if i == 3:
                    before = np.array(
                        [
                            sensor.cache_requests,
                            sensor.cache_misses,
                            sensor.rebuilt_exposures,
                        ]
                    )
                torch.cuda.synchronize()
                start = perf_counter()
                branch = prepare()
                if args.graph:
                    if graph is None:
                        prefix = [getattr(branch, k).clone() for k in fields]
                        fixed = FixedImaginedDepth(sensor, *prefix)
                        if i < 2:
                            last = run(fixed)
                        else:
                            graph = torch.cuda.CUDAGraph()
                            profile = profiler.capture(sensor) if profiler else nullcontext()
                            with profile, torch.cuda.graph(graph, stream=stream):
                                last = profiler.timed("rollout", run, fixed) if profiler else run(fixed)
                            graph.replay()
                    else:
                        for key, target in zip(fields, prefix, strict=True):
                            target.copy_(getattr(branch, key))
                        graph.replay()
                else:
                    last = run(branch)
                torch.cuda.synchronize()
                elapsed.append(perf_counter() - start)
                if profiler and i >= 3:
                    kernel_ms.append(profiler.times())
                if args.graph:
                    sensor.imagined_exposures += int(fixed.exposures)
                if i == 2:
                    torch.testing.assert_close(last, expected, rtol=0, atol=0)
                    finish_phase(label + "_warmup", sum(elapsed))
                if i == 0:
                    if label == "normal":
                        expected = last.clone()
                        result["output_sha256"] = hashlib.sha256(expected.cpu().numpy().tobytes()).hexdigest()
                    else:
                        torch.testing.assert_close(last, expected, rtol=0, atol=0)
            requests, miss, writes = (
                np.array(
                    [
                        sensor.cache_requests,
                        sensor.cache_misses,
                        sensor.rebuilt_exposures,
                    ]
                )
                - before
            ).tolist()
            times = elapsed[3:]
            finish_phase(label, sum(times))
            result[label] = dict(
                first_s=elapsed[0],
                warmup_s=elapsed[:3],
                p50_s=float(np.median(times)),
                p95_s=float(np.percentile(times, 95)),
                decision_steps_s=b * 32 / float(np.mean(times)),
                requests=requests,
                misses=miss,
                rebuilds=writes,
                hit_rate=1 - miss / requests,
                terminal_queries=0,
            )
            if kernel_ms:
                result[label]["kernel_ms"] = {
                    key: float(np.median([r[key] for r in kernel_ms])) for key in kernel_ms[0]
                }
            if label == "all_miss":
                assert requests == miss
                if duplicates:
                    assert writes < miss
    torch.cuda.synchronize()
    stop.set()
    result.update(
        phases=phases,
        sampled_device_peak_bytes=max(p["sampled_device_peak_bytes"] for p in phases.values()),
        torch_peak_bytes=max(p["torch_peak_bytes"] for p in phases.values()),
        torch_reserved_peak_bytes=max(p["torch_reserved_peak_bytes"] for p in phases.values()),
        coverage=sensor.metrics(),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
