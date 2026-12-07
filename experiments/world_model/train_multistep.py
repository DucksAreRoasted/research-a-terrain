"""Fine-tune the frozen one-step model with full gradients through 2, 4, 8 steps."""

import json
import time

import numpy as np
import torch
import torch.nn.functional as F

from experiments.world_model.rollout_frozen import DEST, OUT, WorldModelIO, lengths
from research_a.models.one_step import DynamicsMLP
from research_a.models.rollout import Geometry, advance, heading, mv, unpack
from scripts.collect_world_model import digest

RUN = DEST.parent / "multistep"
CFG = {
    "batch": 1024,
    "epochs": 8,
    "lr": [0.00012, 0.00008, 0.00005],
    "seed": 108,
    "horizons": [2, 4, 8],
    "patience": 3,
    "delta": 1.0,
    "state": 0.35,
    "feet": 0.25,
    "contact": 0.2,
}


def data(split, info, device):
    path = DEST / f"{split}.npz"
    if digest(path) != info["sha256"][split]:
        raise ValueError("Dataset changed")
    d = dict(np.load(path))
    names, ids = np.unique(d["terrain"], return_inverse=True)
    geo = Geometry(WorldModelIO().terrain, names, device)

    def tensor(a):
        return torch.as_tensor(a, device=device, dtype=torch.float32)

    x, y = tensor(d["x"]), tensor(d["y"])
    s = unpack(tensor(d["state"]))
    target = unpack(tensor(d["next_state"]))
    tile = torch.tensor(ids, device=device)
    feet = torch.cat(
        [
            geo.feet(tuple(v[j : j + 2048] for v in target))[0]
            for j in range(0, len(x), 2048)
        ]
    )
    lim = lengths(d["terrain"], d["step"], d["shared"])
    return {
        "x": x,
        "y": y,
        "s": s,
        "target": target,
        "feet": feet,
        "tile": tile,
        "geo": geo,
        "lim": lim,
    }


def objective(model, b, idx, h):
    s = tuple(v[idx] for v in b["s"])
    total = 0
    for j in range(h):
        k = idx + j
        # Only the first state features are read from the cache. Later the
        # two recorded actuator targets are the sole exogenous control input.
        x = (
            b["x"][idx]
            if j == 0
            else b["geo"].features(s, b["tile"][idx], b["x"][k, 70:128])
        )
        out = model(x)
        y = b["y"][k]
        d = out[:, :70]
        s = advance(s, d)
        target = tuple(v[k] for v in b["target"])
        p, r, q, v, w, dq = s
        pt, rt, qt, vt, wt, dqt = target
        rel = rt.mT @ r
        # Skew part gives sin(theta) times the rotation axis.
        skew = (rel - rel.mT) * 0.5
        rot = skew[:, [2, 0, 1], [1, 2, 0]]
        error = torch.cat(
            (
                mv(heading(rt).mT, p - pt),
                rot,
                mv(rt.mT, v - vt),
                mv(rel, w) - wt,
                q - qt,
                dq - dqt,
            ),
            1,
        )
        delta = ((d - y[:, :70]) / model.y_scale).square().mean()
        state = F.smooth_l1_loss(error / model.y_scale, torch.zeros_like(error))
        foot = b["geo"].feet(s)[0]
        sole = F.smooth_l1_loss((foot - b["feet"][k]) / 0.01, torch.zeros_like(foot))
        contact = F.binary_cross_entropy_with_logits(out[:, 70:], y[:, 70:])
        total = (
            total
            + CFG["delta"] * delta
            + CFG["state"] * state
            + CFG["feet"] * sole
            + CFG["contact"] * contact
        )
    return total / h


@torch.no_grad()
def validate(model, b, starts, h):
    model.eval()
    return float(
        sum(
            objective(model, b, idx, h) * len(idx) for idx in starts.split(CFG["batch"])
        )
        / len(starts)
    )


def main():
    torch.set_num_threads(4)
    torch.manual_seed(CFG["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    info = json.loads((DEST / "training.json").read_text())
    frozen = OUT / "epoch43.pt"
    if digest(frozen) != info["checkpoint_sha256"]:
        raise ValueError("Frozen model changed")
    RUN.mkdir(exist_ok=True)
    model = DynamicsMLP().to(device)
    model.load_state_dict(
        torch.load(frozen, map_location=device, weights_only=True)["state_dict"]
    )
    train, val = [data(k, info, device) for k in ("train", "validation")]
    record = {
        "config": CFG,
        "frozen": digest(frozen),
        "data": info["sha256"],
        "torch": str(torch.__version__),
        "device": device,
        "stages": [],
    }
    for h, lr in zip(CFG["horizons"], CFG["lr"], strict=True):
        start = time.monotonic()
        ids, vids = [
            torch.tensor(np.flatnonzero(b["lim"] >= h), device=device)
            for b in (train, val)
        ]
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, CFG["epochs"], eta_min=lr * 0.15
        )
        initial = validate(model, val, vids, h)
        print("stage", h, len(ids), len(vids), initial, flush=True)
        stage = {
            "h": h,
            "train": len(ids),
            "validation": len(vids),
            "initial": initial,
            "history": [],
        }
        best = float("inf")
        path = RUN / f"h{h}.pt"
        for epoch in range(1, CFG["epochs"] + 1):
            model.train()
            total = torch.zeros((), device=device)
            for idx in ids[torch.randperm(len(ids), device=device)].split(CFG["batch"]):
                opt.zero_grad(set_to_none=True)
                loss = objective(model, train, idx, h)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 1.0, error_if_nonfinite=True
                )
                opt.step()
                total += loss.detach() * len(idx)
            score = validate(model, val, vids, h)
            if not np.isfinite(score):
                raise ValueError("Invalid validation loss")
            row = {
                "epoch": epoch,
                "train": float(total / len(ids)),
                "validation": score,
                "seconds": time.monotonic() - start,
            }
            print(h, row, flush=True)
            stage["history"].append(row)
            if score < best:
                best = score
                stage["epoch"] = epoch
                torch.save(
                    {
                        "state_dict": model.state_dict(),
                        "epoch": epoch,
                        "horizon": h,
                        "config": CFG,
                        "source": record["frozen"],
                    },
                    path,
                )
            scheduler.step()
            if epoch - stage["epoch"] >= CFG["patience"]:
                break
        model.load_state_dict(
            torch.load(path, map_location=device, weights_only=True)["state_dict"]
        )
        stage.update(sha256=digest(path), best=best)
        record["stages"].append(stage)
        (RUN / "training.json").write_text(json.dumps(record, indent=2) + "\n")
        assert digest(frozen) == record["frozen"]
        print("saved", h, stage["epoch"], best, flush=True)


if __name__ == "__main__":
    main()
