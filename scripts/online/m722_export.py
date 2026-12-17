"""Package inference weights and verify the serialized controller on CPU."""

import sys
from pathlib import Path

import torch
from evaluate_btp import load_policy

from research_a.online.progress import Locomotion, Tracker, load_progress


@torch.no_grad()
def main():
    tag = sys.argv[1]
    root = Path("results/btp")

    def read(name):
        return torch.load(root / name, map_location="cpu", weights_only=True)

    base = read("m6_hard/run/weights_16000.pt")
    weights = read("m711/distill.pt")["ema"]
    pack = {k: base[k] for k in ("config", "btp", "fpm")}
    pack.update(actor=weights, progress=read("m720/progress.pt"), version=tag)
    path = root / f"m720/{tag}_inference.pt"
    torch.save(pack, path)
    n = 12
    policy = Locomotion(read(f"m720/{tag}_inference.pt"), n, "cpu")
    actor, _ = load_policy(base, "cpu")
    actor.load_state_dict(weights)
    ctl = Tracker(load_progress(root / "m720", "cpu", tag), n, "cpu")
    torch.manual_seed(722)
    for t in range(31):
        obs = torch.randn(n, 96)
        cmd = torch.rand(n, 3)
        scan = torch.randn(n, 275)
        dq = torch.randn(n, 29)
        load = torch.rand(n, 2) * 400
        if t == 17:
            reset = torch.arange(n) % 2 == 0
            policy.reset(reset)
            ctl.reset(reset)
        ref = ctl.step(t, actor, obs, cmd, scan, dq, load)
        expected = actor.transform(actor.mean(obs[:, None], None, ref, scan)).clamp(
            -10, 10
        )
        actual = policy.step(t, obs, cmd, scan, dq, load)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    print("Verified", path, path.stat().st_size)


if __name__ == "__main__":
    main()
