"""Conditional progress and recovery heads. No privileged observation at runtime."""

import gc
import time
from copy import deepcopy

import numpy as np
import torch
from m711_bank import ROOT as BANK
from m711_bank import SOURCES, collect, env, frame, unpack
from m711_confirm import SEEDS
from m711_report import compare
from m711_unseen import LEVELS
from torch import nn

ROOT = BANK.parent / "m713"
DEV = (
    SOURCES[2:]
    + [("test", r, i) for r, i in SEEDS]
    + [("unseen", d, i) for d, i in LEVELS]
)


@torch.no_grad()
def archive(actor, e, source, *, audit=False):
    assert source[0] == "train" or audit
    with np.load(BANK / f"{source[2]}.npz") as z:
        active = z["active"]
        timeout = ~((z["bad"] | z["passed"]) & active).any(0)
        y = torch.tensor(
            np.broadcast_to(timeout, active.shape)[active], device=e.device
        )
        raw, prev, cmd, scan = [
            torch.tensor(z[k][active], device=e.device)
            for k in ("raw", "prev", "cmd", "scan")
        ]
    obs = frame(unpack(raw), e.joints.default, prev)
    base = actor.encode(obs[:, None], None, cmd, scan[:, :200])
    return torch.cat([base, scan[:, 200:]], 1), y


def gate():
    return nn.Sequential(nn.Linear(374, 96), nn.ELU(), nn.Linear(96, 1))


def fit(x, y, head=None):
    torch.manual_seed(713)
    routing = head is None
    if routing:
        net = gate().to(x.device)
        pos = y.nonzero().flatten()
        neg = (~y).nonzero().flatten()
    else:
        net = deepcopy(head)
        guards = torch.cat([x[:, :99], x[:, 299:]], 1)
        anchor = head(guards)
        samples = [
            torch.load(
                BANK.parent / "m712" / f"{s[2]}.track.pt",
                weights_only=True,
                map_location=x.device,
            )
            for s in SOURCES[:2]
        ]
        demo, label = [torch.cat(v).flatten(0, 1) for v in zip(*samples, strict=True)]
        target = head(demo) + label
    opt = torch.optim.AdamW(
        net.requires_grad_(True).parameters(),
        lr=1e-3 if routing else 2e-5,
        weight_decay=0.0,
        fused=True,
    )

    def ids(v, n):
        return torch.randint(len(v), (n,), device=x.device)

    times = []
    torch.cuda.synchronize()
    for _ in range(256):
        t = time.perf_counter()
        if routing:
            i = torch.cat([pos[ids(pos, 512)], neg[ids(neg, 512)]])
            loss = nn.functional.binary_cross_entropy_with_logits(
                net(x[i]).flatten(), y[i].float()
            )
        else:
            i, j = ids(demo, 128), ids(guards, 1024)
            err = net(torch.cat([demo[i], guards[j]])) - torch.cat(
                [target[i], anchor[j]]
            )
            loss = err[:128].square().mean() + 2 * err[128:].square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        torch.cuda.synchronize()
        times.append(time.perf_counter() - t)
    print(
        "routing",
        routing,
        "loss",
        loss.item(),
        "median ms",
        np.median(times) * 1000,
        flush=True,
    )
    return net.requires_grad_(False).eval()


class Routed(nn.Module):
    def __init__(self, actor, state):
        super().__init__()
        self.actor = actor
        self.progress = deepcopy(actor.btp_head)
        self.progress.load_state_dict(state["progress"])
        self.router = gate().to(next(actor.parameters()).device)
        self.router.load_state_dict(state["router"])

    def transform(self, x):
        return self.actor.transform(x)

    def mean(self, history, mask, command, terrain):
        base = self.actor.encode(history, mask, command, terrain[:, :200])
        head_in = torch.cat((base[:, :99], terrain[:, 200:]), 1)
        g = self.router(torch.cat([base, terrain[:, 200:]], 1)).sigmoid()
        return self.actor.predict(base) + torch.lerp(
            self.actor.btp_head(head_in), self.progress(head_in), g
        )


def train():
    ROOT.mkdir(exist_ok=True)
    _, actor, e, *_ = env(SOURCES[0])
    actor.requires_grad_(False)
    banks = [archive(actor, e, s) for s in SOURCES[:2]]
    for i, (features, labels) in enumerate(banks):
        pred = fit(*banks[1 - i])(features).flatten().sigmoid()
        print(
            "held",
            SOURCES[i],
            "mean weight timeout/others",
            pred[labels].mean().item(),
            pred[~labels].mean().item(),
            flush=True,
        )
    x, y = [torch.cat(v) for v in zip(*banks, strict=True)]
    router = fit(x, y)
    prog = fit(x, y, actor.btp_head)
    state = {
        "recovery": torch.load(
            BANK / "distill.pt", weights_only=True, map_location="cpu"
        )["ema"],
        "progress": prog.cpu().state_dict(),
        "router": router.cpu().state_dict(),
    }
    torch.save(state, ROOT / "routed.pt")


def evaluate(sources, blind=False):
    state = torch.load(ROOT / "routed.pt", weights_only=True, map_location="cpu")
    for source in sources:
        gc.collect()
        torch.cuda.empty_cache()
        if blind:
            assert source not in DEV and source[0] == "unseen" and source[2] > 7121
            collect(source, tag="baseline", capture_dir=ROOT)
            collect(source, tag="distill", weights=state["recovery"])
        collect(
            source,
            weights=state["recovery"],
            tag="routed",
            adapter=lambda a: Routed(a, state),
            capture_dir=ROOT if blind else None,
        )
    compare(
        "routed", [s[2] for s in sources], name="m713_blind" if blind else "m713_dev"
    )


if __name__ == "__main__":
    train()
    evaluate(DEV)
