"""Train a failure trigger and a separate teacher-conditioned direction network."""

import time

import numpy as np
import pandas as pd
import torch
from m718_data import ROOT as PRIOR
from m718_data import TEST
from m718_features import BANK
from m718_features import TRAIN as DEMO
from m719_collect import CAL, ROOT, TRAIN
from torch.nn import functional as F

from research_a.online.recovery_split import SplitPolicy, movement


def tensor(x):
    return torch.tensor(x, device="cuda", dtype=torch.float32)


def samples(seed, folder):
    d = pd.read_csv(folder / f"{seed}.csv")
    idx = d.start.to_numpy()[:, None] + np.arange(-4, 1)
    j = d.j.to_numpy()[:, None]
    assert idx.min() >= 2
    with np.load(folder / f"{seed}.npz") as z:
        load = z["load"]
        h = movement(
            tensor(z["raw"][idx, j, 42:54]),
            tensor(load[idx - 1, j]),
            tensor(load[idx - 2, j]),
        )
    with np.load(PRIOR / f"inputs_{seed}.npz") as z:
        x = tensor(z["x"])
        torch.testing.assert_close(x[:, 374:376], h[:, -1, 6:8])
        return torch.cat([x, h.flatten(1)], 1), tensor(
            z["target"][:, 1:]
        ) if folder == BANK else None


def gate_data(seeds):
    parts = []
    for seed in seeds:
        with np.load(ROOT / f"gate_{seed}.npz") as z:
            remaining = z["stop"][z["lane"]] - z["t"]
            fail = z["failed"][z["lane"]]
            positive = fail & (remaining <= 80)
            normal = (remaining > 100) & ~positive
            keep = positive | normal
            parts.append((tensor(z["x"][keep]), tensor(positive[keep])))
    return [torch.cat(v) for v in zip(*parts, strict=True)]


def fit(net, x, y, trigger):
    net.mean.copy_(x.mean(0))
    net.scale.copy_(x.std(0).clamp_min(0.05))
    opt = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.01, fused=True)
    if trigger:
        pos = y.nonzero().flatten()
        neg = (y == 0).nonzero().flatten()
        print("gate positive/normal", len(pos), len(neg))

    def sample(n, k):
        return torch.randint(n, (k,), device=x.device)

    elapsed = []
    torch.cuda.synchronize()
    for _ in range(600 if trigger else 400):
        t = time.perf_counter()
        if trigger:
            i = torch.cat([pos[sample(len(pos), 128)], neg[sample(len(neg), 128)]])
            loss = F.binary_cross_entropy_with_logits(net(x[i]).flatten(), y[i])
        else:
            i = sample(len(x), 64)
            raw = net(x[i])
            pred = raw - raw.mean(1, keepdim=True)
            target = y[i] - y[i].mean(1, keepdim=True)
            loss = F.mse_loss(pred, target) + 0.08 * F.cross_entropy(
                pred / 0.2, (target / 0.2).softmax(1)
            )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        torch.cuda.synchronize()
        elapsed.append(time.perf_counter() - t)
    net.eval()
    return float(np.median(elapsed) * 1000)


def train():
    seeds = [s[2] for s in DEMO]
    assert not {*seeds, *TRAIN, CAL} & {s[2] for s in TEST}
    torch.manual_seed(719)
    model = SplitPolicy().cuda()
    x, y = gate_data(TRAIN)
    gate_ms = fit(model.gate, x, y, True)
    a, b = gate_data([CAL])
    with torch.no_grad():
        v = model.gate(a).flatten()
        model.threshold.copy_(torch.quantile(v[b == 0], 0.995, interpolation="higher"))
        print(
            "calibration threshold, fpr, tpr",
            model.threshold.item(),
            *((v[b == k] > model.threshold).float().mean().item() for k in [0, 1]),
        )
    dx, dy = [
        torch.cat(q) for q in zip(*(samples(seed, BANK) for seed in seeds), strict=True)
    ]
    assert dx.shape == (355, 427)
    action_ms = fit(model.direction, dx, dy, False)
    print(
        "params",
        sum(v.numel() for v in model.parameters()),
        "update ms",
        gate_ms,
        action_ms,
    )
    torch.save(
        {
            "state": model.cpu().state_dict(),
            "gate": TRAIN,
            "cal": CAL,
            "directions": seeds,
            "ms": [gate_ms, action_ms],
        },
        ROOT / "split.pt",
    )


def load():
    model = SplitPolicy()
    model.load_state_dict(
        torch.load(ROOT / "split.pt", map_location="cpu", weights_only=True)["state"]
    )
    return model.eval().cuda()


if __name__ == "__main__":
    train()
