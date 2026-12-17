"""Measure gate selectivity on unmodified M6 trajectories and time CUDA replay."""

import numpy as np
import pandas as pd
import torch
from m711_report import outcomes
from m713_route import BANK, ROOT, SOURCES, Routed, archive, env


@torch.no_grad()
def audit():
    state = torch.load(ROOT / "routed.pt", map_location="cpu", weights_only=True)
    _, actor, e, *_ = env(SOURCES[0])
    actor.load_state_dict(state["recovery"])
    policy = Routed(actor, state).eval()
    tables = []
    for source in SOURCES[2:]:
        x, _ = archive(actor, e, source, audit=True)
        path = BANK / f"{source[2]}.npz"
        with np.load(path) as z:
            mask = z["active"]
        score = np.full(mask.shape, np.nan)
        score[mask] = policy.router(x).sigmoid().flatten().cpu().numpy()
        df = outcomes(path)
        df["seed"] = source[2]
        df["weight"] = np.nanmean(score, axis=0)
        df["first_2s"] = np.nanmean(score[:100], axis=0)
        tables.append(df)
    table = pd.concat(tables)
    table.to_csv(ROOT / "weights.csv", index=False)
    print(
        table.groupby(["kind", "timeout"]).agg(
            {"weight": ["mean", "size"], "first_2s": "mean"}
        )
    )
    args = (
        torch.randn(4096, 1, 96, device="cuda"),
        None,
        torch.rand(4096, 3, device="cuda"),
        torch.rand(4096, 275, device="cuda"),
    )
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        graphs = []
        for net in (actor, policy):
            for _ in range(20):
                out = net.mean(*args)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                replay = net.mean(*args)
            graph.replay()
            torch.testing.assert_close(replay, out)
            graphs.append((graph, replay))
        times = []
        for _ in range(15):
            row = []
            for graph, _out in graphs:
                start, end = torch.cuda.Event(True), torch.cuda.Event(True)
                start.record()
                for _ in range(100):
                    graph.replay()
                end.record()
                end.synchronize()
                row.append(start.elapsed_time(end) / 100)
            times.append(row)
        print("4096 actor ms", np.median(times, axis=0))


if __name__ == "__main__":
    audit()
