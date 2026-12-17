"""Compare action drift on fixed physical observations after undoing old normalization."""

import pandas as pd
import torch
from m8_prepare import StepActor, dataset, load_progress, out, root


@torch.no_grad()
def main():
    cp = torch.load(root / "m723_inference.pt", map_location="cpu", weights_only=True)
    a = StepActor(cp["config"]).cuda().eval()
    a.load_state_dict(cp["actor"])
    x, _, teacher_delta, _, _ = dataset(7214, load_progress(root, "cuda", "m723"), a)

    def raw(y, norm):
        return y * torch.sqrt(norm.var + 1e-4) + norm.mean

    obs = raw(x[:, :96], a.norm.frames) / a.norm.scale
    cmd = raw(x[:, 96:99], a.norm.commands)
    scan = torch.cat([raw(x[:, 99:299], a.extra_norm), x[:, 299:374]], 1)
    h = x[:, 374:].unflatten(1, (5, 10)).clone()
    h[:, :, :6] *= 10
    base = a.mean(obs[:, None], None, cmd, scan)
    active = teacher_delta.abs().amax(1) > 0.002
    rows = []
    for file in [out / "initial.pt", *sorted((out / "l40").glob("weights_*.pt"))]:
        w = torch.load(file, weights_only=True, map_location="cpu")
        m = StepActor(dict(cp["config"], m8=True)).cuda().eval()
        m.load_state_dict(w["ema"] if "ema" in w else w["actor"])
        mean = m.mean(obs[:, None], None, cmd, scan, h)
        delta = mean - base
        y = teacher_delta[active]
        # Raw projection may exceed one or be negative when the whole gait changes.
        projection = (delta[active] * y).sum() / y.square().sum()
        rms = lambda t: t.square().mean().sqrt().item()
        rows.append(
            [
                file.stem,
                projection.item(),
                rms(delta[active] - y),
                rms(delta[~active]),
                rms(
                    mean - m.mean(obs[:, None], None, cmd, scan, h[:, -1:].expand_as(h))
                ),
            ]
        )
    d = pd.DataFrame(
        rows,
        columns=[
            "checkpoint",
            "projection",
            "teacher_rmse",
            "normal_drift",
            "history_effect",
        ],
    )
    print(d.to_string(index=False))
    d.to_csv(out / "retention.csv", index=False)


if __name__ == "__main__":
    main()
