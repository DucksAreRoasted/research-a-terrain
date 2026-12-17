"""Initialize the enlarged Actor by offline action distillation, then remove teacher."""

import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from research_a.online.low_step import StepActor
from research_a.online.m8 import Viability, joint_input
from research_a.online.progress import load_progress

root = Path("results/btp/m720")
out = root.parent / "m8"


@torch.no_grad()
def dataset(seed, teacher, a):
    with np.load(root / f"probe_{seed}.npz") as f:
        x = torch.tensor(f["x"], device="cuda")
        z = torch.tensor(f["z"], device="cuda")
    vx = z[5::5, :, 6]
    # Replay M7.23 decisions at 10 Hz on recorded nominal states.
    target = teacher(x.flatten(0, 1)).reshape_as(vx)
    offset = torch.zeros_like(target[0])
    delta = []
    for v in target:
        offset = torch.lerp(offset, v, 0.55)
        delta.append(offset)
    change = torch.stack(delta) * ((vx - 0.2) / 0.2).clamp(0, 1)
    active = z[5::5, :, 0].bool().clone()
    active[:, 144:] = False
    original = x[active]
    shifted = original[:, :299].clone()
    shifted[:, 96] += change[active] / torch.sqrt(a.norm.commands.var[0] + 1e-4)

    def means(b):
        return a.predict(b) + a.btp_head(
            torch.cat([b[:, :99], original[:, 299:374]], 1)
        )

    y = means(shifted) - a.predict(original[:, :299])
    error = means(shifted) - means(original[:, :299])

    def encode(q):
        return joint_input(q[:, :299], q[:, 299:374], q[:, 377:].reshape(-1, 5, 10))

    # 20 samples over two seconds, load labels read only after each decision.
    win = z[5::5].unfold(0, 20, 1)
    force = x[:, :, 374:376].unfold(0, 20, 1) * 350
    diff = force[:, :, 0] - force[:, :, 1]
    side = torch.where((diff.abs() > 64) & (force.amax(2) > 100), diff.sign(), 0.0)
    idx = torch.where(side != 0, torch.arange(20, device=x.device), 0).cummax(-1).values
    swaps = (side.gather(-1, idx)[:, :, :-1] * side[:, :, 1:] < 0).sum(-1)
    # Censor finishes and timeouts; actual failed routes are negatives.
    length = len(win)
    fail = torch.tensor(
        np.genfromtxt(
            root / f"probe_{seed}_0.csv",
            delimiter=",",
            names=True,
            dtype=None,
            encoding="utf8",
        )["fail"],
        device=x.device,
    )
    use = (
        (win[:, :, 0, 0] > 0)
        & ((win[:, :, 0, -1] > 0) | fail[None])
        & (win[:, :, 6, 0] > 0.2)
    )
    good = (
        (win[:, :, 0, -1] > 0)
        & (swaps >= 3)
        & (win[:, :, 7, -1] - win[:, :, 7, 1] >= 0.2)
    )
    return encode(original), y, error, encode(x[:length][use]), good[use].float()


def main():
    torch.manual_seed(800)
    out.mkdir(exist_ok=True, parents=True)
    cp = torch.load(root / "m723_inference.pt", weights_only=True, map_location="cpu")
    a = StepActor(cp["config"]).cuda().eval()
    a.load_state_dict(cp["actor"])
    student = StepActor(dict(cp["config"], m8=True)).cuda()
    state = a.state_dict()
    w = state["btp_head.0.weight"]
    state["btp_head.0.weight"] = torch.cat(
        [w[:, :99], w.new_zeros(96, 200), w[:, 99:], w.new_zeros(96, 50)], 1
    )
    student.load_state_dict(state)
    teacher = load_progress(root, "cuda", "m723")
    x, y, err, u, v = [
        torch.cat(p)
        for p in zip(*(dataset(i, teacher, a) for i in range(7211, 7214)), strict=True)
    ]
    tx, ty, te, tu, tv = dataset(7214, teacher, a)
    print("data", len(x), len(u), v.mean().item(), len(tu), flush=True)
    head = student.btp_head
    viability = Viability().cuda()
    for net, steps, lr in [(head, 1200, 3e-4), (viability, 800, 0.001)]:
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0)
        hot = torch.where(err.abs().amax(1) > 0.002)[0]
        times = []
        torch.cuda.synchronize()
        for _ in range(steps):
            start = time.perf_counter()
            if net is head:
                j = torch.cat(
                    [
                        torch.randint(len(x), (384,), device="cuda"),
                        hot[torch.randint(len(hot), (128,), device="cuda")],
                    ]
                )
                loss = 100 * F.mse_loss(net(x[j]), y[j])
            else:
                j = torch.randint(len(u), (512,), device="cuda")
                loss = F.binary_cross_entropy_with_logits(net(u[j]), v[j])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                net.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
            torch.cuda.synchronize()
            times.append(time.perf_counter() - start)
        print("median ms", np.median(times) * 1000)
    with torch.no_grad():
        e = head(tx) - ty
        for mask in [te.abs().amax(1) > 0.002, te.abs().amax(1) <= 0.002]:
            print(
                "samples, teacher delta RMS, imitation RMS",
                mask.sum().item(),
                te[mask].square().mean().sqrt().item(),
                e[mask].square().mean().sqrt().item(),
            )
        pred = viability(tu).sigmoid()
        print(
            "viability prevalence,brier,constant",
            tv.mean().item(),
            (pred - tv).square().mean().item(),
            (v.mean() - tv).square().mean().item(),
        )
    torch.save(
        {"actor": student.state_dict(), "viability": viability.state_dict()},
        out / "initial.pt",
    )


if __name__ == "__main__":
    main()
