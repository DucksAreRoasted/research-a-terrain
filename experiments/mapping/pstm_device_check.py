"""CPU/CUDA parity and throughput on recorded PSTM depth, without a trained controller."""

import argparse
import gc
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import warp as wp

from research_a.perception.depth_history import DepthFrame, DepthHistory
from research_a.perception.frames import heading
from research_a.perception.observations import PELVIS_GRID
from research_a.perception.pstm_batch import DepthBank, prepared_depth
from research_a.perception.short_map import ShortTerrainMap, organized_points
from research_a.robots.g1 import CONTROL_DECIMATION, SIM_DT
from research_a.simulation.sensors import MOUNT, camera_rays

WINDOW = 750  # 1.5 s, strictly excludes observations on the lower endpoint.
SPAN, VERTEX = 0.05, 0.012
MIB = 2**20


def stream(path):
    with np.load(path) as data:
        poses = data["truth_pose"]
        images = data["ranges"]
        exposures = data["camera_index"]
    ticks = np.arange(0, len(poses), CONTROL_DECIMATION)
    xy = np.stack([PELVIS_GRID @ heading(poses[t])[1] + poses[t, :2] for t in ticks])
    rays = camera_rays()
    frames = []
    for tick, image in zip(exposures, images, strict=True):
        pose = poses[tick]
        rotation, basis = heading(pose)
        frames.append((tick, pose[:3], rotation, basis, image, rays))
    return ticks, xy, frames


def prepare(frames, device):
    mapper = ShortTerrainMap(
        max(frame[0] for frame in frames) + WINDOW,
        device=device,
        register_vertical=False,
    )
    for tick, p, rotation, basis, image, rays in frames:
        mapper.ingest(
            organized_points(rays, image, MOUNT),
            p,
            rotation,
            basis,
            tick * SIM_DT,
            tick,
        )
    return mapper


def windows_for(ticks, frames, *, with_faults=False):
    history = DepthHistory(1, WINDOW)
    for index, frame in enumerate(frames):
        if with_faults and index % 7 == 3:
            continue
        stamp = int(frame[0])
        latency = (0, 13, 65, 8)[index % 4] if with_faults else 0
        history.submit(DepthFrame(0, 0, index, stamp, stamp + latency, index))
    windows = []
    for t in ticks:
        history.advance(int(t))
        windows.append(tuple(f.payload for f in history.read(0)))
    return windows


def differences(cpu, gpu):
    result = {"valid_disagreement": int(np.not_equal(cpu.valid, gpu.valid).sum())}
    paired = cpu.valid & gpu.valid
    result["valid_pairs"] = int(paired.sum())
    result["source_tick_disagreement"] = int(
        (paired & (cpu.age_steps != gpu.age_steps)).sum()
    )
    for field in ("height", "uncertainty_m", "age_s"):
        a, b = getattr(cpu, field), getattr(gpu, field)
        mask = np.isfinite(a) & np.isfinite(b)
        err = abs(a[mask] - b[mask])
        result[field] = {
            "pairs": int(mask.sum()),
            "finite_disagreement": int((np.isfinite(a) != np.isfinite(b)).sum()),
            "abs_error_sum": float(err.sum()),
            "max_abs_error": float(err.max()) if err.size else 0.0,
        }
    return result


def legacy_query(mapper, ticks, xy):
    layers = [
        mapper.query_layers(
            points,
            at=(t * SIM_DT, t),
            max_age_steps=WINDOW - 1,
            max_triangle_span_m=SPAN,
            vertex_radius_m=VERTEX,
        )
        for t, points in zip(ticks, xy, strict=True)
    ]
    layer_type = type(layers[0])
    return layer_type(
        *(
            np.stack([getattr(y, name) for y in layers])
            for name in layer_type.__dataclass_fields__
        )
    )


def elapsed(callback, device):
    wp.synchronize_device(device)
    start = perf_counter()
    out = callback()
    wp.synchronize_device(device)
    return out, perf_counter() - start


def parity(path):
    ticks, xy, frames = stream(path)
    windows = windows_for(ticks, frames)
    fault_windows = windows_for(ticks, frames, with_faults=True)
    results = {}
    faults = {}
    timings = {}
    for device in ("cpu", "cuda:0"):
        start = perf_counter()
        mapper = prepare(frames, device)
        bank = DepthBank(prepared_depth(mapper), device)
        wp.synchronize_device(device)
        built = perf_counter()
        query = bank.queries(windows, ticks, xy, span=SPAN, radius=VERTEX)
        query.launch()
        layers = query.read()
        wp.synchronize_device(device)
        stop = perf_counter()
        timings[device] = {
            "depth_build_s": built - start,
            "query_pack_launch_readback_s": stop - built,
            "total_s": stop - start,
        }
        results[device] = layers
        fault_query = bank.queries(fault_windows, ticks, xy, span=SPAN, radius=VERTEX)
        fault_query.launch()
        faults[device] = fault_query.read()
        if device == "cpu":
            reference, timing = elapsed(
                lambda mapper=mapper: legacy_query(mapper, ticks, xy), device
            )
            timings["cpu_reference_query_s"] = timing
    return {
        "archive": str(path),
        "frames": len(frames),
        "control_frames": len(ticks),
        "query_points": int(np.prod(xy.shape[:-1])),
        "timings": timings,
        "batched_cpu_vs_cuda": differences(results["cpu"], results["cuda:0"]),
        "faulted_batched_cpu_vs_cuda": differences(faults["cpu"], faults["cuda:0"]),
        "old_cpu_vs_batched_cpu": differences(reference, results["cpu"]),
        "old_cpu_vs_cuda": differences(reference, results["cuda:0"]),
    }


def steady(query, n):
    device = query.bank.device
    for _ in range(5):
        query.launch()
    wp.synchronize_device(device)
    values = [elapsed(query.launch, device)[1] for _ in range(n)]
    ms = median(values) * 1000
    return {
        "median_ms": ms,
        "p95_ms": float(np.quantile(values, 0.95) * 1000),
        "points_per_second": int(np.prod(query.shape)) / (ms / 1000),
    }


def device_memory(device="cuda:0"):
    wp.synchronize_device(device)
    return {
        "used_pool_mib": wp.get_mempool_used_mem_current(device) / MIB,
        "pool_high_mib": wp.get_mempool_used_mem_high(device) / MIB,
        "device_free_mib": wp.get_device(device).free_memory / MIB,
    }


def shared_scaling(path, sizes, iterations):
    ticks, xy, frames = stream(path)
    windows = windows_for(ticks, frames)
    anchor = np.arange(max(0, len(ticks) // 2), len(ticks), 5)
    result = []
    for device in ("cpu", "cuda:0"):
        mapper = prepare(frames, device)
        bank = DepthBank(prepared_depth(mapper), device)
        for size in sizes:
            take = np.resize(anchor, size)
            start = perf_counter()
            query = bank.queries([windows[i] for i in take], ticks[take], xy[take])
            wp.synchronize_device(device)
            pack_ms = (perf_counter() - start) * 1000
            result.append(
                {
                    "device": device,
                    "environments": size,
                    "pack_ms": pack_ms,
                    **steady(query, iterations),
                    "gpu_memory": device_memory() if device == "cuda:0" else None,
                }
            )
    return result


def private_scaling(path, sizes, iterations):
    ticks, xy, frames = stream(path)
    final = int(ticks[-1])
    frames = [frame for frame in frames if final - WINDOW < frame[0] <= final]
    records = []
    output = []
    baseline = device_memory()
    for size in sizes:
        before = device_memory()
        if output:
            mesh_estimate = (
                before["used_pool_mib"] - baseline["used_pool_mib"]
            ) / output[-1]["environments"]
            depth_memory = size * len(frames) * frames[0][4].size * 4 / MIB
            if (
                mesh_estimate * (size - output[-1]["environments"]) + depth_memory
                > 0.8 * before["device_free_mib"]
            ):
                output.append(
                    {
                        "environments": size,
                        "status": "estimated to exceed device budget",
                    }
                )
                break
        current = len(records) // len(frames)
        start = perf_counter()
        for _ in range(current, size):
            records.extend(prepared_depth(prepare(frames, "cuda:0")))
        wp.synchronize_device("cuda:0")
        rebuilt = perf_counter()
        bank = DepthBank(records, "cuda:0")
        count = len(frames)
        indices = [tuple(range(i * count, (i + 1) * count)) for i in range(size)]
        query = bank.queries(indices, np.full(size, final), np.repeat(xy[-1:], size, 0))
        timings = steady(query, iterations)
        mem = device_memory()
        output.append(
            {
                "environments": size,
                "frames_per_environment": count,
                "independent_meshes": sum(rec.mesh is not None for rec in records),
                "added_depth_build_s": rebuilt - start,
                **timings,
                "resident_delta_mib": mem["used_pool_mib"] - baseline["used_pool_mib"],
                "gpu_memory": mem,
            }
        )
        print(
            "private",
            size,
            f"{mem['used_pool_mib'] - baseline['used_pool_mib']:.1f} MiB",
            flush=True,
        )
        del query, bank
        gc.collect()
    return output


def prewarm(path):
    _, xy, frames = stream(path)
    frames = frames[:1]
    for device in ("cpu", "cuda:0"):
        mapper = prepare(frames, device)
        if device == "cpu":
            legacy_query(mapper, [0], xy[:1])
        bank = DepthBank(prepared_depth(mapper), device)
        query = bank.queries([(0,)], [0], xy[:1])
        query.launch()
        query.read()
        wp.synchronize_device(device)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("inputs", type=Path, nargs="+")
    parser.add_argument("--representative", type=Path, required=True)
    parser.add_argument("--max-private", type=int, default=256)
    parser.add_argument("--iterations", type=int, default=25)
    args = parser.parse_args()
    wp.init()
    if not wp.is_cuda_available():
        raise RuntimeError("This comparison requires a CUDA GPU")
    paths = sorted(
        {
            p
            for x in args.inputs
            for p in (x.glob("g1_walk_*.npz") if x.is_dir() else [x])
        }
    )
    prewarm(args.representative)
    pairs = []
    for path in paths:
        row = parity(path)
        pairs.append(row)
        print(
            path.stem,
            row["query_points"],
            row["old_cpu_vs_cuda"]["valid_disagreement"],
            flush=True,
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "protocol": {
            "camera_and_poses": "identical recorded depth and pose for CPU and CUDA",
            "layout": "original 35 points",
            "window_ticks": WINDOW,
            "triangle_span_m": SPAN,
            "vertex_radius_m": VERTEX,
            "frame_preparation": "CPU triangulation, device-specific mesh and BVH build",
            "age_units": "physical ticks and seconds",
            "faulted_replay": "one dropped image per seven, delivery offsets 0/13/65/8 physics ticks",
            "gpu": wp.get_device("cuda:0").name,
            "warp_version": wp.__version__,
        },
        "parity": pairs,
        "memory_after_parity": device_memory(),
    }
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    report["shared_bank_lookup"] = shared_scaling(
        args.representative,
        (1, 16, 128, 256, 512, 1024, 2048, 4096, 8192),
        args.iterations,
    )
    report["private_meshes_lookup"] = private_scaling(
        args.representative,
        [b for b in (1, 16, 64, 128, 256, 512, 1024) if b <= args.max_private],
        args.iterations,
    )
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
