"""Forecast persistent undertracking from pre-action observations."""

import time

import numpy as np
import torch
from m720_routes import ROOT
from torch.nn import functional as F

from research_a.online.progress import Progress


def samples(seed):
    with np.load(ROOT / f"probe_{seed}.npz") as f:
        z = f["z"][:, :144]
        t, lane = np.mgrid[5:976:5, :144]
        # Only use full forward segments. Do not learn to speed up before failure.
        win = np.lib.stride_tricks.sliding_window_view(z, 75, axis=0)[5::5]
        ok = (win[:, :, 0, -1] > 0) & (win[:, :, 6].min(-1) > 0.2)
        y = win[:, :, 2].mean(-1)[ok]
        return f["x"][t[ok] // 5 - 1, lane[ok]], y


def train():
    torch.manual_seed(720)
    m = Progress().cuda()
    x, y = [
        torch.tensor(np.concatenate(p), device="cuda")
        for p in zip(*(samples(i) for i in range(7211, 7214)), strict=True)
    ]
    a, b = [torch.tensor(v, device="cuda") for v in samples(7214)]
    print(len(y), len(b), sum(v.numel() for v in m.parameters()))
    for head in (m.need, m.amount):
        head.mean.copy_(x.mean(0))
        head.scale.copy_(x.std(0).clamp_min(0.03))
        opt = torch.optim.AdamW(head.parameters(), lr=0.001, weight_decay=0.01)
        times = []
        torch.cuda.synchronize()
        for _ in range(600):
            t = time.perf_counter()
            i = torch.randint(len(y), (256,), device="cuda")
            pred = head(x[i]).flatten()
            loss = (
                F.binary_cross_entropy_with_logits(pred, (y[i] > 0.055).float())
                if head is m.need
                else F.smooth_l1_loss(pred, (10 * y[i]).clamp(-2, 2))
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                head.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
            torch.cuda.synchronize()
            times.append(time.perf_counter() - t)
        print("median ms", np.median(times) * 1000)
    m.eval()
    with torch.no_grad():
        trigger = m(a) > 0
        print(
            "positive, recall, FPR, MAE before and proxy",
            (b > 0.055).float().mean(),
            trigger[b > 0.055].float().mean(),
            trigger[b <= 0.055].float().mean(),
            b.abs().mean(),
            (b - m(a)).abs().mean(),
        )
    torch.save(m.state_dict(), ROOT / "progress.pt")


if __name__ == "__main__":
    train()
