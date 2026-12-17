"""Numerical and latency checks for BTP-only shared-prefix gradients."""

import copy
import json
import statistics
import time

import numpy as np
import torch
from m76_pilot import OUT, ROOT, SPLIT, H, N, initialize, perturb, setup

from research_a.online.dynamics import new_model
from research_a.online.gpu_course_depth import FixedImaginedDepth
from research_a.online.viability import rollout


def main():
    ROOT.mkdir(exist_ok=True, parents=True)
    cp, actor, e, geo, s = setup(16000, "train", N, True)
    actor.requires_grad_(False)
    suffix = copy.deepcopy(actor)
    actor.btp_head.requires_grad_(True)
    wm = new_model(e.device, cp["config"]).requires_grad_(False)
    wm.load_state_dict(cp["model"])
    with np.load(OUT / "train_16000.npz") as z:
        data = {
            k: torch.as_tensor(z[k], device="cuda") for k in ("raw", "prev", "route")
        }
        assert z["active"][250, :N].all()
    ids = torch.stack([torch.full((N,), 250), torch.arange(N)], 1).cuda()
    root = initialize(data, ids, e, s)
    pulse = perturb(e, np.arange(N * 4) % 2, np.tile([1, 3, 2, 4], N)).view(N, 4, 29)

    def calc(fixed, *, suffix_only=False):
        x = root()
        if fixed:
            d = x.depth
            x.depth = FixedImaginedDepth(
                s, d.refs, d.stamps, d.start, d.steps, d.scratch
            )
        y = rollout(
            actor,
            suffix,
            wm,
            geo,
            e.joints,
            e.feedback_reward,
            x,
            pulse,
            SPLIT,
            H,
            score_from=SPLIT if suffix_only else 0,
        )
        grads = torch.autograd.grad(-y.mean(), list(actor.btp_head.parameters()))
        return y.detach(), torch.cat([g.flatten() for g in grads])

    torch.cuda.synchronize()
    with torch.cuda.stream(torch.cuda.Stream()):
        ref = calc(False)
        for _ in range(2):
            calc(True)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            output = calc(True)
        graph.replay()
        for x, y in zip(ref, output, strict=True):
            torch.testing.assert_close(x, y, rtol=0.001, atol=1.0e-5)
        pulse.mul_(0.5)
        graph.replay()
        ref2 = calc(False)
        for x, y in zip(ref2, output, strict=True):
            torch.testing.assert_close(x, y, rtol=0.001, atol=1.0e-5)
        assert not torch.equal(ref[0], output[0])
        torch.cuda.synchronize()
        ms = []
        for _ in range(12):
            start = time.perf_counter()
            graph.replay()
            torch.cuda.synchronize()
            ms.append((time.perf_counter() - start) * 1000)
        # Isolate the post-fork score. The actor after the fork is frozen.
        # Subtracting the no-pulse score tests sensitivity of the prefix
        # gradient to the actual choices offered downstream.
        _, perturbed = calc(False, suffix_only=True)
        pulse.zero_()
        _, neutral = calc(False, suffix_only=True)
        delta = (perturbed - neutral).norm().item()
        assert np.isfinite(delta) and delta > 0
        stats = {
            "suffix_gradient_delta": delta,
            "suffix_gradient_norm": perturbed.norm().item(),
            "median_ms": statistics.median(ms),
            "samples_ms": ms,
            "grad_max_abs": (output[1] - ref2[1]).abs().max().item(),
            "score_max_abs": (output[0] - ref2[0]).abs().max().item(),
        }
        print(stats)
        (ROOT / "bench.json").write_text(json.dumps(stats))


if __name__ == "__main__":
    main()
