"""Time paired auxiliary gradients on the same frozen 16k replay minibatch."""

import json
import statistics
from types import SimpleNamespace

import torch
from m71_train import dataset, groups, sample, setup
from m74_scans import ROOT

from research_a.online.action_support import sequence
from research_a.online.dynamics import new_model
from research_a.online.feedback_support import FeedbackSupport


def main():
    cp, actor, e, geo, _ = setup(16000, "train")
    actor.requires_grad_(False)
    wm = new_model("cuda", cp["config"])
    wm.load_state_dict(cp["model"])
    aux = FeedbackSupport(wm, geo, actor, e.joints, compile_block=True)
    data = dataset(16000, "train")
    cmd, scan = torch.load(
        ROOT / "obs_16000.pt", map_location="cuda", weights_only=True
    )
    n = len(data["active"])
    replay = SimpleNamespace(
        capacity=n,
        count=n,
        generation=torch.arange(n, device="cuda"),
        data={**data, "episode": (~data["active"]).long()},
    )
    ix = groups(data)[0][10000:10128]
    b = sample(data, ix)
    t, j = ix.unbind(1)
    ticks = t[:, None] + torch.arange(8, device=t.device)
    b.update(
        start=t,
        env=j,
        step=t[:, None],
        command=cmd[ticks, j[:, None]],
        feedback_scan=scan[ticks, j[:, None]],
    )

    def compute(mode):
        seq = sequence(replay, b)
        if mode == "M73":
            aux.compute(seq)
        else:
            aux.compute_feedback(seq, b)

    times = {"M73": [], "M74": []}
    for mode in times:
        compute(mode)
    torch.cuda.synchronize()
    for rep in range(20):
        for mode in list(times) if rep % 2 else list(reversed(times)):
            a, b_end = (
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
            )
            a.record()
            compute(mode)
            b_end.record()
            b_end.synchronize()
            times[mode].append(a.elapsed_time(b_end))
    (ROOT / "bench.json").write_text(json.dumps(times))
    print({k: statistics.median(v) for k, v in times.items()})


if __name__ == "__main__":
    main()
