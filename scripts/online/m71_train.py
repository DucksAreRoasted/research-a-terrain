"""Local M7.1 WM-only matched fine-tunes, including sampler and optimizer timing."""

import gc
import json
import time

import numpy as np
import torch
from m71_data import OUT, STEPS, setup

from research_a.online.dynamics import new_model, objective

BATCH = 256
UPDATES = 256


def dataset(step, split, *, directory=OUT):
    with np.load(directory / f"{split}_{step}.npz") as z:
        data = {
            k: torch.as_tensor(z[key], device="cuda")
            for k, key in {
                "state": "raw",
                "previous": "prev",
                "target": "target",
                "foot_force": "force",
                "impulse": "impulse",
                "next_contact": "contact",
                "active": "active",
            }.items()
        }
    loads = data["foot_force"][..., 2]
    strike = torch.zeros_like(loads, dtype=torch.bool)
    strike[3:] = (
        (loads[3:] >= 35) & (loads[:-3] < 10) & (loads[1:-2] < 10) & (loads[2:-1] < 10)
    )
    data["strike"] = strike
    return data


def groups(data):
    valid = data["active"][8:]
    uniform = valid.nonzero()
    strikes = (valid & data["strike"][:-8].any(-1)).nonzero()
    return uniform, strikes


def sample(data, index):
    t, j = index.unbind(1)
    i = t[:, None] + torch.arange(9, device=t.device)
    return {
        k: v[i if k == "state" else i[:, :8], j[:, None]]
        for k, v in data.items()
        if k != "active"
    }


def run(step, cp, geo, data, mode, *, output_dir=OUT):
    model = new_model("cuda", cp["config"])
    model.load_state_dict(cp["model"])
    model.train()
    teacher = None
    if mode == "retain":
        teacher = new_model("cuda", cp["config"]).eval().requires_grad_(False)
        teacher.load_state_dict(cp["model"])
    variant = mode if mode in ("risk", "wrench", "relative") else "joint"
    opt = torch.optim.AdamW(model.parameters(), lr=1e-5, weight_decay=0.0, fused=True)
    pool = groups(data)
    rng = torch.Generator(device="cuda").manual_seed(step + 71)

    def draw():
        return torch.cat(
            [
                p[torch.randint(len(p), (BATCH // 2,), device="cuda", generator=rng)]
                for p in pool
            ]
        )

    index = draw()

    def compute():
        opt.zero_grad(set_to_none=True)
        batch = sample(data, index)
        loss, mse, bce, *_ = objective(
            model,
            geo,
            batch,
            error_target="successor",
            contact_joint=mode != "control",
            contact_variant=variant,
            teacher=teacher,
        )
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        return torch.stack([loss.detach(), mse.detach(), bce.detach(), norm])

    torch.cuda.reset_peak_memory_stats()
    for _ in range(3):
        ref = compute()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        output = compute()
    graph.replay()
    torch.testing.assert_close(output, ref, rtol=1e-4, atol=1e-5)
    times = []
    stats = []
    for _ in range(UPDATES // 8):
        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(8):
            index.copy_(draw())
            graph.replay()
            opt.step()
            stats.append(output.clone())
        torch.cuda.synchronize()
        times.append(time.perf_counter() - start)
    values = torch.stack(stats).cpu().numpy()
    assert np.isfinite(values).all()
    rec = {
        "step": step,
        "mode": mode,
        "windows": len(pool[0]),
        "strikes": len(pool[1]),
        "batch": BATCH,
        "updates": UPDATES,
        "median8": np.median(times[2:]),
        "p958": np.percentile(times[2:], 95),
        "peakGB": torch.cuda.max_memory_allocated() / 1e9,
        "first": values[:16].mean(0).tolist(),
        "last": values[-16:].mean(0).tolist(),
        "seconds8": times,
    }
    print(json.dumps({k: v for k, v in rec.items() if k != "seconds8"}), flush=True)
    torch.save(model.state_dict(), output_dir / f"{mode}_{step}.pt")
    (output_dir / f"{mode}_{step}.json").write_text(json.dumps(rec, indent=2))


if __name__ == "__main__":
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        for step in STEPS:
            cp, _, e, geo, _s = setup(step, "train")
            data = dataset(step, "train")
            for mode in ("control", "joint"):
                run(step, cp, geo, data, mode)
                gc.collect()
            del e, geo, data, cp, _s
            gc.collect()
