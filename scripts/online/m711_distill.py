"""Fit BTP actions only from training-tile interventions. No runtime teacher."""

import gc
import time

import numpy as np
import torch
from m711_bank import ROOT, SOURCES, STEP, collect, env, frame, unpack


@torch.no_grad()
def archive(actor, e, source):
    assert source[0] == "train"
    with np.load(ROOT / f"{source[2]}.npz") as z:
        mask = z["active"]
        raw, prev, cmd, scan = [
            torch.as_tensor(z[k][mask], device=e.device)
            for k in ["raw", "prev", "cmd", "scan"]
        ]
    x = frame(unpack(raw), e.joints.default, prev)
    base = actor.encode(x[:, None], None, cmd, scan[:, :200])
    return torch.cat((base[:, :99], scan[:, 200:]), 1)


def train(*, progress_dir=None):
    torch.manual_seed(711)
    cp, actor, e, _, _ = env(SOURCES[0])
    actor.requires_grad_(False)
    assert actor.linear_actions and actor.single_frame
    head = actor.btp_head
    guards = torch.cat([archive(actor, e, s) for s in SOURCES[:2]])
    samples = [
        torch.load(ROOT / f"{s[2]}.examples.pt", weights_only=True, map_location="cuda")
        for s in SOURCES[:2]
    ]
    x, label = [torch.cat(v).flatten(0, 1) for v in zip(*samples, strict=True)]
    safety_count = len(x)
    if progress_dir is not None:
        moving = [
            torch.load(
                progress_dir / f"{s[2]}.track.pt",
                weights_only=True,
                map_location=e.device,
            )
            for s in SOURCES[:2]
        ]
        extra, correction = [
            torch.cat(v).flatten(0, 1) for v in zip(*moving, strict=True)
        ]
        x = torch.cat([x, extra])
        label = torch.cat([label, correction])
    desired = head(x) + label
    old = head(guards)
    head.requires_grad_(True)
    opt = torch.optim.AdamW(head.parameters(), lr=2e-5, weight_decay=0.0, fused=True)
    print(
        "frames",
        len(x),
        len(guards),
        "initial target rms",
        label.square().mean().sqrt().item(),
        flush=True,
    )
    times = []
    torch.cuda.synchronize()
    for _ in range(256):
        start = time.perf_counter()
        if progress_dir is None:
            i = torch.randint(len(x), (128,), device=e.device)
        else:
            i = torch.cat(
                [
                    torch.randint(safety_count, (64,), device=e.device),
                    torch.randint(safety_count, len(x), (64,), device=e.device),
                ]
            )
        j = torch.randint(len(guards), (1024,), device=e.device)
        err = head(torch.cat([x[i], guards[j]])) - torch.cat([desired[i], old[j]])
        loss = err[:128].square().mean() + 2 * err[128:].square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        torch.cuda.synchronize()
        times.append(time.perf_counter() - start)
    with torch.no_grad():
        print(
            "target rms",
            (desired - head(x)).square().mean().sqrt().item(),
            "guard rms",
            (old - head(guards)).square().mean().sqrt().item(),
            "median ms",
            np.median(times) * 1000,
            flush=True,
        )
    state = actor.state_dict()
    changed = [k for k, v in state.items() if not torch.equal(v.cpu(), cp["ema"][k])]
    assert changed and all(k.startswith("btp_head.") for k in changed)
    torch.save(
        {
            "ema": state,
            "config": cp["config"],
            "btp": cp["btp"],
            "fpm": cp["fpm"],
            "round": STEP,
            ("m711_updates" if progress_dir is None else "m712_updates"): 256,
        },
        (ROOT if progress_dir is None else progress_dir) / "distill.pt",
    )
    return state


if __name__ == "__main__":
    state = train()
    for src in SOURCES[2:]:
        gc.collect()
        torch.cuda.empty_cache()
        collect(src, weights=state, tag="distill")
