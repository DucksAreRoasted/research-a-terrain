"""End-to-end actor inference with and without the scorer. Exclude sensor rendering."""

import numpy as np
import torch
from m714_capture import actors, env
from m718_route import TEST, table
from m718_route import load as old_load
from m719_train import ROOT, load

from research_a.online.recovery_split import SplitController
from research_a.online.recovery_student import PulseController, features


@torch.no_grad()
def benchmark(n=4096):
    cp, base, e, *_ = env(TEST[0])
    actor = actors(cp, base)[1].eval()
    model, margin = old_load()
    ctl19 = SplitController(load(), table(e), n)
    dq = torch.randn(n, 12, device=e.device)
    ctl = PulseController(model, table(e), n, margin)
    obs = torch.randn(n, 96, device=e.device)
    cmd = torch.rand(n, 3, device=e.device)
    scan = torch.rand(n, 275, device=e.device)
    active = torch.ones(n, device=e.device, dtype=torch.bool)
    loads = torch.rand(n, 2, device=e.device) * 400

    def forward(mode):
        act = actor.transform(actor.mean(obs[:, None], None, cmd, scan))
        if mode == 1:
            act = ctl.step(9, act, active)
        if mode == 2:
            v = model(features(actor, obs, cmd, scan, loads))
            act = ctl.step(5, act, active, scores=v, leg=loads.argmin(1))
        if mode in (3, 4):
            base = features(actor, obs, cmd, scan, loads) if mode == 4 else None
            act = ctl19.control(5 if mode == 4 else 9, act, active, dq, loads, base)
        return act.clamp(-10, 10)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graphs = []
    with torch.cuda.stream(stream):
        for m in range(5):
            for _ in range(30):
                expected = forward(m)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=stream):
                val = forward(m)
            g.replay()
            torch.testing.assert_close(val, expected)
            graphs.append((g, val))
        times = []
        for _ in range(15):
            row = []
            for g, _v in graphs:
                start, end = torch.cuda.Event(True), torch.cuda.Event(True)
                start.record()
                for _ in range(100):
                    g.replay()
                end.record()
                end.synchronize()
                row.append(start.elapsed_time(end) / 100)
            times.append(row)
    a, b, c, d, f = np.median(times, 0)
    np.savetxt(
        ROOT / "timing_ms.csv",
        times,
        delimiter=",",
        header="base,between18,decision18,between19,decision19",
    )
    print(
        n,
        "base,between18,decision18,between19,decision19,weighted",
        a,
        b,
        c,
        d,
        f,
        (4 * b + c) / 5,
        (4 * d + f) / 5,
    )


if __name__ == "__main__":
    benchmark()
