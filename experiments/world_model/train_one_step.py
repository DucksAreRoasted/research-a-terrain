"""Train on full 20 ms transitions. Select by non-overlapping validation loss."""

import json
import time

import numpy as np
import torch
from torch.nn.functional import binary_cross_entropy_with_logits

from experiments.world_model.prepare_one_step import DEST
from research_a.models.one_step import DynamicsMLP
from scripts.collect_world_model import digest

CONFIG = {
    "seed": 108,
    "batch": 1024,
    "lr": 0.001,
    "weight_decay": 0.0001,
    "epochs": 80,
    "patience": 12,
    "contact_weight": 0.2,
}


def loss(model, x, y):
    p = model(x)
    mse = (((p[:, :70] - y[:, :70]) / model.y_scale) ** 2).mean()
    bce = binary_cross_entropy_with_logits(p[:, 70:], y[:, 70:])
    return torch.stack((mse + CONFIG["contact_weight"] * bce, mse, bce))


def main():
    torch.manual_seed(CONFIG["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(6)

    def data(name):
        with np.load(DEST / f"{name}.npz") as f:
            return [
                torch.as_tensor(f[k][~f["shared"]], device=device) for k in ("x", "y")
            ]

    x, y = data("train")
    vx, vy = data("validation")
    model = DynamicsMLP().to(device)
    model.fit_scales(x, y)
    opt = torch.optim.AdamW(
        model.parameters(), lr=CONFIG["lr"], weight_decay=CONFIG["weight_decay"]
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, CONFIG["epochs"], eta_min=3e-5
    )
    info = {
        "config": CONFIG,
        "torch": str(torch.__version__),
        "device": torch.cuda.get_device_name() if device == "cuda" else device,
        "samples": [len(x), len(vx)],
        "parameters": sum(p.numel() for p in model.parameters()),
        "sha256": {k: digest(DEST / f"{k}.npz") for k in ("train", "validation")},
        "history": [],
    }
    print(info, flush=True)
    best = float("inf")
    start = time.monotonic()
    for epoch in range(1, CONFIG["epochs"] + 1):
        model.train()
        total = torch.zeros(3, device=device)
        for idx in torch.randperm(len(x), device=device).split(CONFIG["batch"]):
            opt.zero_grad(set_to_none=True)
            l = loss(model, x[idx], y[idx])
            l[0].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += l.detach() * len(idx)
        model.eval()
        with torch.no_grad():
            val = loss(model, vx, vy).tolist()
        if not np.isfinite(val).all():
            raise ValueError("Nonfinite loss")
        row = {
            "epoch": epoch,
            "lr": opt.param_groups[0]["lr"],
            "train": (total / len(x)).tolist(),
            "validation": val,
        }
        info["history"].append(row)
        if val[0] < best:
            best = val[0]
            info["best_epoch"] = epoch
            torch.save(
                {"state_dict": model.state_dict(), "epoch": epoch, "config": CONFIG},
                DEST / "best.pt",
            )
        if epoch % 5 == 0 or epoch == 1:
            print(row, flush=True)
        if epoch - info["best_epoch"] >= CONFIG["patience"]:
            break
        scheduler.step()
    info["elapsed_s"] = time.monotonic() - start
    info["checkpoint_sha256"] = digest(DEST / "best.pt")
    (DEST / "training.json").write_text(
        json.dumps(info, indent=2, allow_nan=False) + "\n"
    )
    print("best", info["best_epoch"], best, info["elapsed_s"], flush=True)


if __name__ == "__main__":
    main()
