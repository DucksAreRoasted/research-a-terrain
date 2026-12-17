"""Matched graph replay benchmark for frozen and corrected actors."""

import numpy as np
import torch
from m720_routes import ROOT, actors, env

from research_a.online.progress import Tracker, load_progress


@torch.no_grad()
def benchmark(n=4096):
    cp, base, e, *_ = env(("unseen", 0.96, 7211))
    actor = actors(cp, base)[1].eval()
    torch.manual_seed(721)
    dq = torch.randn(n, 12, device=e.device)
    obs = torch.randn(n, 96, device=e.device)
    cmd = torch.rand(n, 3, device=e.device)
    scan = torch.rand(n, 275, device=e.device)
    load = torch.rand(n, 2, device=e.device) * 400
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graphs = []
    labels = ["base", "m720", "veto", "brake", "m722", "m723"]
    with torch.cuda.stream(stream):
        for name in labels:
            ctl = (
                Tracker(load_progress(ROOT, e.device, name), n, e.device)
                if name != "base"
                else None
            )

            def forward(t, ctl=ctl):
                ref = ctl.step(t, actor, obs, cmd, scan, dq, load) if ctl else cmd
                return actor.transform(actor.mean(obs[:, None], None, ref, scan)).clamp(
                    -10, 10
                )

            for i in range(60):
                forward(i)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=stream):
                for t in range(5):
                    val = forward(t)
            g.replay()
            torch.testing.assert_close(val, forward(1))
            graphs.append((g, val, ctl))
        times = []
        for _ in range(15):
            row = []
            for g, _, _ctl in graphs:
                start, end = torch.cuda.Event(True), torch.cuda.Event(True)
                start.record()
                for _ in range(20):
                    g.replay()
                end.record()
                end.synchronize()
                row.append(start.elapsed_time(end) / 100)
            times.append(row)
    np.savetxt(ROOT / "timing_ms.csv", times, delimiter=",", header=",".join(labels))
    print(labels, np.median(times, 0))


if __name__ == "__main__":
    benchmark()
