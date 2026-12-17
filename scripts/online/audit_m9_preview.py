"""Paired physical evaluation with distant visible heights spatially flattened."""
import argparse
import json
from pathlib import Path

import torch

from evaluate_pstm_holdout import evaluate


def flatten_far(scan):
    # 2 near rows unchanged. Preserve far-field mean, not just visibility.
    out = scan.clone()
    z, mask = scan[:, 112:132], scan[:, 142:162]
    avg = (z * mask).sum(1, keepdim=True) / mask.sum(1, keepdim=True).clamp_min(1)
    out[:, 112:132] = torch.where(mask.bool(), avg, z)
    return out


class Audit:
    def __init__(self, inspect):
        self.inspect = inspect

    def start(self, cp, env, geo):
        self.e = env
        self.records = []
        self.loads = []
        self.feet = []

    def before_step(self, t, env, actor, history, mask, cmd, scan, flat, action, raw, live):
        if not self.inspect:
            self.records.append(live[:, None].clone())
            return
        hidden = actor.net[:-1](actor.encode(history, mask, cmd, scan))
        other = actor.transform(actor.mean(history, mask, cmd, flatten_far(scan))).clamp(-10, 10)
        delta = (action - other).abs().mean(1)
        self.records.append(torch.cat((live[:, None], raw[:, :3] - env.origins, raw[:, 3:7],
                                       delta[:, None], hidden[:, :12]), 1))

    def after_step(self, t, feet, bearing):
        self.feet.append(feet[..., 0])
        self.loads.append(self.e.foot_forces[..., 2].mean(1))

    def staircase(self, live, loads):
        # First stable load on each successive higher tread. Ignore repeated
        # contacts on the same tread, ambiguous double landings and skipped pairs.
        feet = torch.stack(self.feet, 1).cpu()
        off, on = loads < 15, loads > 35
        hit = off[:, :-4] & off[:, 1:-3] & on[:, 2:-2] & on[:, 3:-1] & on[:, 4:]
        hit &= live[:, 4:, None]
        hit &= hit.sum(2, keepdim=True) == 1
        events = hit.cpu()
        stair = []
        for i, tile in enumerate(self.e.tile.tolist()):
            name, cfg = self.e.atlas.specs[tile]
            if cfg.kind != "stairs":
                continue
            # M6 has three stair lanes. This single-lane metric is D-only.
            if cfg.profile == "m6":
                continue
            parts = self.e.atlas.tiles[tile][0]
            tops = sorted({(float(p.top[:, 0].min()), float(p.top[:, 0].max()), float(p.top[:, 2].max()))
                           for p in parts if p.top[:, 2].max() > 0})
            first = {}
            for t, side in events[i].nonzero().tolist():
                x = feet[i, t+2, side].item()
                for j, (lo, hi, z) in enumerate(tops):
                    if j and z <= tops[j-1][2] + 1e-6:
                        break
                    if lo <= x < hi:
                        first.setdefault(j, (t, side))
            pairs = [first[j][1] != first[j+1][1] for j in first
                     if j+1 in first and first[j][0] < first[j+1][0]]
            stair.append(dict(tile=name, world=i, leads=first, pairs=len(pairs), alternate=sum(pairs)))
        return stair

    def summarize(self):
        a = torch.stack(self.records, 1)
        loads = torch.stack(self.loads, 1)
        stairs = self.staircase(a[..., 0].bool(), loads)
        if not self.inspect:
            return dict(stairs=stairs)
        live, pos, delta = a[..., 0].bool(), a[..., 1:4], a[..., 8]
        before = live & (pos[..., 0] >= .6) & (pos[..., 0] < 1.25)
        out = dict(stairs=stairs, approach_frames=int(before.sum()), action_mae=float(delta[before].mean()),
                   nonzero_fraction=float((delta[before] > 1e-6).float().mean()))
        # Compare the supervised 12 hidden units against actual future landings.
        # Restrict to complete 80-frame windows with two valid history samples.
        b, t = (live[:, 81:]).nonzero(as_tuple=True)
        t = t + 2
        raw = loads[b[:, None], t[:, None]+torch.arange(-2, 80, device=t.device)]
        on, off = raw > 35, raw < 15
        edges = off[:, :-4] & off[:, 1:-3] & on[:, 2:-2] & on[:, 3:-1] & on[:, 4:]
        idx = torch.where(edges.any(-1), torch.arange(78, device=t.device), 80).topk(3, largest=False).values
        w, x, y, z = a[b, t, 4:8].unbind(-1)
        fwd = torch.nn.functional.normalize(torch.stack((1-2*(y*y+z*z), 2*(x*y+w*z)), 1), dim=1)
        pred = a[b, t, 9:].reshape(-1, 3, 4)
        out['complete_windows'] = len(b)
        out['events'] = []
        # Reference rule uses only already observed load, including history.
        most_recent = torch.where(loads > 35, torch.arange(loads.shape[1], device=t.device)[None,:,None], -1)
        last = most_recent.cummax(1).values[b, t-1]
        unambiguous = last[:, 0] != last[:, 1]
        for i in range(3):
            hit = idx[:, i] < 80
            dt = idx[hit, i]
            side = edges[hit, dt]
            single = side.sum(1) == 1
            p = pred[hit, i]
            diff = pos[b[hit], t[hit]+dt+1, :2] - pos[b[hit], t[hit], :2]
            progress = (diff * fwd[hit]).sum(1)
            label = side[single, 0]
            timing = dt.float()+1
            known = unambiguous[hit][single]
            alternating = (last[:, 0] < last[:, 1])[hit][single] ^ bool(i % 2)
            out['events'].append(dict(count=len(dt), single=int(single.sum()),
                left_fraction=float(label.float().mean()),
                known=int(known.sum()),
                alternating_accuracy=float((alternating[known] == label[known]).float().mean()),
                matched_side_accuracy=float(((p[single, 2][known] >= .5) == label[known]).float().mean()),
                side_accuracy=float(((p[single, 2] >= .5) == label).float().mean()),
                timing_mae_frames=float((80*p[:, 1]-timing).abs().mean()),
                timing_median_baseline=float((timing.median()-timing).abs().mean()),
                progress_mae_m=float((p[:, 3]-progress).abs().mean()),
                progress_median_baseline=float((progress.median()-progress).abs().mean())))
        return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--hard-course", action="store_true",
                        help="Use M6 geometry for a zero-shot transfer check")
    parser.add_argument("--precision", choices=("high", "highest"), default="high")
    args = parser.parse_args()
    cp = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    m9 = cp["config"].get("m9", False)
    args.output.mkdir(parents=True, exist_ok=True)
    if args.hard_course:
        cp["config"]["hard_course"] = True
    torch.set_float32_matmul_precision(args.precision)
    for name, transform in [('normal', None), ('flat_far', flatten_far)]:
        if not m9 and transform is not None:
            break
        audit = Audit(m9 and transform is None)
        run = cp["run"]
        torch.manual_seed(run["eval_seed"])
        rows = evaluate(cp, run["eval_rows"], run["eval_repeats"], run["eval_seed"],
                        run["episode_steps"], stage="D", audit=audit, scan_transform=transform)
        data = dict(outcomes=rows, audit=audit.summarize(), seed=run["eval_seed"], mode=name,
                    checkpoint=str(args.checkpoint), precision=args.precision, hard_course=cp["config"].get("hard_course", False))
        (args.output / f"{name}.json").write_text(json.dumps(data, indent=2, allow_nan=False))
        print(name, sum(r["passed"] for r in rows), data["audit"].get("events"))
