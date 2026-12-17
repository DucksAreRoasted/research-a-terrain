"""Score distillation only. No physical outcomes or held-out windows used for fit."""

import time

import numpy as np
import pandas as pd
import torch
from m718_features import ROOT, TEST, TRAIN
from torch.nn import functional as F

from research_a.online.recovery_student import RecoveryStudent

STEPS = (50, 100, 200, 400)


def fit(x, y, steps, valid=None):
    torch.manual_seed(718)
    model = RecoveryStudent().to(x.device)
    model.center.copy_(x.mean(0))
    model.scale.copy_(x.std(0).clamp_min(0.05))
    opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01, fused=True)
    times = []
    scores = {}
    target = y - y.mean(1, keepdim=True)
    prob = (target / 0.2).softmax(1)
    for step in range(1, steps + 1):
        torch.cuda.synchronize()
        start = time.perf_counter()
        idx = torch.randint(len(x), (64,), device=x.device)
        pred = model(x[idx])
        diff = pred - pred.mean(1, keepdim=True)
        loss = (
            F.mse_loss(diff, target[idx])
            + 0.08 * F.cross_entropy(pred / 0.2, prob[idx])
            + 0.2 * F.mse_loss(pred.mean(1), y[idx].mean(1))
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        torch.cuda.synchronize()
        times.append((time.perf_counter() - start) * 1000)
        if valid is not None and step in STEPS:
            with torch.no_grad():
                scores[step] = model.eval()(valid).cpu().numpy()
            model.train()
    return model.eval(), scores, np.median(times)


def train():
    assert not {s[2] for s in TEST} & {s[2] for s in TRAIN}
    files = [np.load(ROOT / f"inputs_{s[2]}.npz") for s in TRAIN]
    x, y = [
        torch.tensor(
            np.concatenate([f[k] for f in files]), device="cuda", dtype=torch.float32
        )
        for k in ("x", "target")
    ]
    assert x.shape == (355, 377) and y.shape == (355, 9)
    group = np.concatenate([np.full(len(f["x"]), i) for i, f in enumerate(files)])
    fixed = (group >= 4) & (group <= 6)
    predictions = {k: np.zeros(y.shape) for k in STEPS}
    for fold in range(3):
        valid = group % 3 == fold
        _, scores, _ = fit(x[~valid], y[~valid], max(STEPS), x[valid])
        for k, v in scores.items():
            predictions[k][valid] = v
    truth = y.cpu().numpy()
    records = []
    for n, p in predictions.items():
        picked = truth[np.arange(len(truth)), p.argmax(1)]
        gain = p.max(1) - p[:, 0]
        margin = max(0.05, np.quantile(gain[fixed], 0.95))
        records.append(
            [
                n,
                (truth.max(1) - picked).mean(),
                (truth.argmax(1) == p.argmax(1)).mean(),
                margin,
                (gain > margin).sum(),
            ]
        )
    df = pd.DataFrame(
        records,
        columns=["steps", "teacher_regret", "agreement", "threshold", "triggers"],
    )
    df.to_csv(ROOT / "cv.csv", index=False)
    print(df)
    row = df.sort_values("teacher_regret").iloc[0]
    net, _, ms = fit(x, y, int(row.steps))
    package = {
        "state": net.cpu().state_dict(),
        "threshold": float(row.threshold),
        "updates": int(row.steps),
        "seeds": [s[2] for s in TRAIN],
        "update_ms": float(ms),
    }
    torch.save(package, ROOT / "student.pt")
    print(
        "updates",
        int(row.steps),
        "threshold",
        row.threshold,
        "median update ms",
        ms,
        "params",
        sum(v.numel() for v in net.parameters()),
    )


if __name__ == "__main__":
    train()
