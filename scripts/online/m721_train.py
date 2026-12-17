"""Predict near-term failure under sustained positive compensation."""

import time

import numpy as np
import pandas as pd
import torch
from m720_routes import ROOT
from torch.nn import functional as F

from research_a.online.recovery_split import SplitHead


def data(seed):
    d = pd.read_csv(ROOT / f"probe_{seed}_0.csv")
    with np.load(ROOT / f"probe_{seed}.npz") as f:
        tick, lane = np.mgrid[5:1050:5, 144:432]
        rem = d.ticks.to_numpy()[lane] - tick
        risk = (rem <= 100) & d.fail.to_numpy()[lane]
        take = (rem > 0) & (risk | (rem >= 100)) & (f["z"][tick, lane, 6] > 0.2)
        return f["x"][tick[take] // 5 - 1, lane[take]], risk[take]


def main():
    torch.manual_seed(721)
    net = SplitHead(1).cuda()
    x, y = [
        torch.tensor(np.concatenate(p), device="cuda")
        for p in zip(*(data(i) for i in range(7211, 7214)), strict=True)
    ]
    a, b = [torch.tensor(p, device="cuda") for p in data(7214)]
    net.mean.copy_(x.mean(0))
    net.scale.copy_(x.std(0).clamp_min(0.03))
    groups = [torch.where(y == k)[0] for k in range(2)]
    print([len(g) for g in groups])
    opt = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.01)
    times = []
    torch.cuda.synchronize()
    for _ in range(600):
        start = time.perf_counter()
        i = torch.cat([g[torch.randint(len(g), (128,), device="cuda")] for g in groups])
        loss = F.binary_cross_entropy_with_logits(net(x[i]).flatten(), y[i].float())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        torch.cuda.synchronize()
        times.append(time.perf_counter() - start)
    net.eval()
    with torch.no_grad():
        print("update ms", np.median(times) * 1000)
        scores = net(a).flatten()
        threshold = torch.quantile(scores[~b], 0.90)
        print("threshold recall", threshold, (scores[b] > threshold).float().mean())
        torch.save({"risk": net.state_dict(), "threshold": threshold}, ROOT / "risk.pt")
        with np.load(ROOT / "probe_7214.npz") as f:
            x = torch.tensor(f["x"][:, :144], device="cuda")
            z = f["z"][5::5, :144]
            r = net(x).squeeze(-1).cpu().numpy()
            for j in range(6):
                mask = (z[:, :, 0] > 0) & (z[:, :, 6] > 0.2) & (np.arange(144) % 6 == j)
                print(
                    j, np.round(np.quantile(r[mask], [0.25, 0.5, 0.75, 0.9, 0.95]), 2)
                )


if __name__ == "__main__":
    main()
