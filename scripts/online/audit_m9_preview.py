"""Paired physical evaluation with distant visible heights spatially flattened."""

import argparse
import json
from pathlib import Path

import torch
from evaluate_pstm_holdout import evaluate

from research_a.online.m9 import support_prediction


def flatten_far(scan, first=2):
    # Only flatten rows at least 0.75 m ahead.
    out = scan.clone()
    z, mask = scan[:, 102 + first * 5 : 132], scan[:, 132 + first * 5 : 162]
    avg = (z * mask).sum(1, keepdim=True) / mask.sum(1, keepdim=True).clamp_min(1)
    out[:, 102 + first * 5 : 132] = torch.where(mask.bool(), avg, z)
    return out


class PreviewWindow:
    """One intervention per route, only at visible positions absent from FPM."""

    def __init__(self, first, last, ticks, intervene):
        self.cells = slice(5 * first, 5 * last)
        self.ticks = ticks
        self.intervene = intervene
        self.start = None
        self.contacts = []

    def apply(self, tick, scan, details, raw, proprio, cmd, x, live):
        heights = scan[:, 102:132][:, self.cells]
        visible = scan[:, 132:162][:, self.cells].bool()
        xy = details["preview_xy"][:, self.cells]
        distance = torch.cdist(
            xy, details["xy"], compute_mode="donot_use_mm_for_euclid_dist"
        )
        redundant = ((distance <= 0.05) & details["z"].isfinite()[:, None]).any(-1)
        unique = visible & ~redundant
        avg = (heights * unique).sum(1, keepdim=True) / unique.sum(
            1, keepdim=True
        ).clamp_min(1)
        delta = (avg - heights).masked_fill(~unique, 0.0)
        signature = torch.cat((raw, proprio, cmd, scan), 1)
        if self.start is None:
            self.start = torch.full_like(x, -1, dtype=torch.long)
            self.signature = torch.zeros_like(signature)
            self.changed = torch.zeros_like(self.start)
        trigger = (
            live
            & (x >= 0.6)
            & (x < 1.85)
            & (self.start < 0)
            & (delta.abs().amax(1) > 0.01)
        )
        self.start.masked_fill_(trigger, tick)
        self.signature = torch.where(trigger[:, None], signature, self.signature)
        active = live & (self.start >= 0) & (tick - self.start < self.ticks)
        self.changed += active & (delta.abs().amax(1) > 1e-6)
        if not self.intervene:
            return scan
        result = scan.clone()
        result[:, 102:132][:, self.cells] += delta * active[:, None]
        return result

    def record(self, sole, edge, force):
        self.contacts.append(torch.stack((sole, edge, force[..., :2].norm(dim=-1)), -1))

    def results(self, live, loads):
        # Same confirmation rule as replay. Match from the first modified action
        # and count at most two subsequent events, including repeated feet.
        stats = torch.stack(self.contacts, 1)
        off, on = loads < 15, loads > 35
        event = off[:, :-4] & off[:, 1:-3] & on[:, 2:-2] & on[:, 3:-1] & on[:, 4:]
        t = torch.arange(2, loads.shape[1] - 2, device=loads.device)
        eligible = live[:, 4:] & (self.start[:, None] >= 0) & (t >= self.start[:, None])
        event &= eligible[..., None]
        first_two = event & (event.any(-1).int().cumsum(1) <= 2)[..., None]
        support, edge, impact = stats[:, 2:-2].unbind(-1)
        good = (support >= 0.75) & (edge == 0) & (impact <= 120)
        clean = first_two.any(-1) & (~first_two | good).all(-1)
        return dict(
            start=self.start.tolist(),
            affected_ticks=self.changed.tolist(),
            events=first_two.any(-1).sum(1).tolist(),
            clean=clean.sum(1).tolist(),
        )


def paired_summary(reference, treatment, rows_a, rows_b):
    base, alt = reference.window, treatment.window
    match = (
        (base.start >= 0)
        & (base.start == alt.start)
        & ((base.signature - alt.signature).abs().amax(1) <= 1e-5)
    )
    ids = match.nonzero().flatten().tolist()
    pairs = []
    for i in ids:
        pair = dict(world=i, kind=rows_a[i]["kind"], tick=int(base.start[i]))
        for name, rows, audit in [
            ("normal", rows_a, reference),
            ("flat", rows_b, treatment),
        ]:
            for key in ("passed", "horizontal_impacts", "reward_slip"):
                pair[f"{name}_{key}"] = rows[i][key]
            for key in ("clean", "events"):
                pair[f"{name}_{key}"] = audit.window_metrics[key][i]
        pairs.append(pair)
    return dict(triggered=int((base.start >= 0).sum()), matched=len(ids), pairs=pairs)


class Audit:
    def __init__(self, inspect, first=2, window=None):
        self.window = window
        self.first = first
        self.inspect = inspect

    def start(self, cp, env, geo):
        self.e = env
        self.records = []
        self.loads = []
        self.feet = []

    def before_step(
        self, t, env, actor, history, mask, cmd, scan, flat, action, raw, live
    ):
        if not self.inspect:
            self.records.append(live[:, None].clone())
            return
        hidden = actor.net[:-1](actor.encode(history, mask, cmd, scan))
        other = actor.transform(
            actor.mean(history, mask, cmd, flatten_far(scan, self.first))
        ).clamp(-10, 10)
        delta = (action - other).abs().mean(1)
        self.records.append(
            torch.cat(
                (
                    live[:, None],
                    raw[:, :3] - env.origins,
                    raw[:, 3:7],
                    delta[:, None],
                    support_prediction(actor, hidden).flatten(1),
                ),
                1,
            )
        )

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
            tops = sorted(
                {
                    (
                        float(p.top[:, 0].min()),
                        float(p.top[:, 0].max()),
                        float(p.top[:, 2].max()),
                    )
                    for p in parts
                    if p.top[:, 2].max() > 0
                }
            )
            first = {}
            for t, side in events[i].nonzero().tolist():
                x = feet[i, t + 2, side].item()
                for j, (lo, hi, z) in enumerate(tops):
                    if j and z <= tops[j - 1][2] + 1e-6:
                        break
                    if lo <= x < hi:
                        first.setdefault(j, (t, side))
            pairs = [
                first[j][1] != first[j + 1][1]
                for j in first
                if j + 1 in first and first[j][0] < first[j + 1][0]
            ]
            stair.append(
                dict(
                    tile=name,
                    world=i,
                    leads=first,
                    pairs=len(pairs),
                    alternate=sum(pairs),
                )
            )
        return stair

    def summarize(self):
        a = torch.stack(self.records, 1)
        loads = torch.stack(self.loads, 1)
        stairs = self.staircase(a[..., 0].bool(), loads)
        if self.window is not None:
            self.window_metrics = self.window.results(a[..., 0].bool(), loads)
            return dict(stairs=stairs, window=self.window_metrics)
        if not self.inspect:
            return dict(stairs=stairs)
        live, pos, delta = a[..., 0].bool(), a[..., 1:4], a[..., 8]
        before = live & (pos[..., 0] >= 0.6) & (pos[..., 0] < 1.25)
        out = dict(
            stairs=stairs,
            approach_frames=int(before.sum()),
            action_mae=float(delta[before].mean()),
            nonzero_fraction=float((delta[before] > 1e-6).float().mean()),
        )
        # Compare the checkpoint's own support readout with actual landings.
        # Restrict to complete 80-frame windows with two valid history samples.
        b, t = (live[:, 81:]).nonzero(as_tuple=True)
        t = t + 2
        raw = loads[b[:, None], t[:, None] + torch.arange(-2, 80, device=t.device)]
        on, off = raw > 35, raw < 15
        edges = off[:, :-4] & off[:, 1:-3] & on[:, 2:-2] & on[:, 3:-1] & on[:, 4:]
        idx = (
            torch.where(edges.any(-1), torch.arange(78, device=t.device), 80)
            .topk(3, largest=False)
            .values
        )
        w, x, y, z = a[b, t, 4:8].unbind(-1)
        fwd = torch.nn.functional.normalize(
            torch.stack((1 - 2 * (y * y + z * z), 2 * (x * y + w * z)), 1), dim=1
        )
        pred = a[b, t, 9:].reshape(-1, 3, 4)
        out["complete_windows"] = len(b)
        out["events"] = []
        triple = idx[:, 2] < 80
        times = pred[triple, :, 1] * 80
        good = (
            (times[:, 0] > 0)
            & (times[:, -1] <= 78.0001)
            & (times.diff(dim=1) > 0).all(1)
        )
        out["triple_count"] = len(times)
        out["valid_triple_time_fraction"] = float(good.float().mean())
        # Reference rule uses only already observed load, including history.
        most_recent = torch.where(
            loads > 35, torch.arange(loads.shape[1], device=t.device)[None, :, None], -1
        )
        last = most_recent.cummax(1).values[b, t - 1]
        unambiguous = last[:, 0] != last[:, 1]
        for i in range(3):
            hit = idx[:, i] < 80
            dt = idx[hit, i]
            side = edges[hit, dt]
            single = side.sum(1) == 1
            p = pred[hit, i]
            diff = pos[b[hit], t[hit] + dt + 1, :2] - pos[b[hit], t[hit], :2]
            progress = (diff * fwd[hit]).sum(1)
            label = side[single, 0]
            timing = dt.float() + 1
            known = unambiguous[hit][single]
            alternating = (last[:, 0] < last[:, 1])[hit][single] ^ bool(i % 2)
            out["events"].append(
                dict(
                    count=len(dt),
                    single=int(single.sum()),
                    left_fraction=float(label.float().mean()),
                    known=int(known.sum()),
                    alternating_accuracy=float(
                        (alternating[known] == label[known]).float().mean()
                    ),
                    matched_side_accuracy=float(
                        ((p[single, 2][known] >= 0.5) == label[known]).float().mean()
                    ),
                    side_accuracy=float(
                        ((p[single, 2] >= 0.5) == label).float().mean()
                    ),
                    timing_mae_frames=float((80 * p[:, 1] - timing).abs().mean()),
                    timing_median_baseline=float(
                        (timing.median() - timing).abs().mean()
                    ),
                    progress_mae_m=float((p[:, 3] - progress).abs().mean()),
                    progress_median_baseline=float(
                        (progress.median() - progress).abs().mean()
                    ),
                )
            )
        return out


def finite_summary(value):
    import math

    if isinstance(value, dict):
        return {key: finite_summary(item) for key, item in value.items()}
    if isinstance(value, list):
        return [finite_summary(item) for item in value]
    return None if isinstance(value, float) and not math.isfinite(value) else value


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--hard-course",
        action="store_true",
        help="Use M6 geometry for a zero-shot transfer check",
    )
    parser.add_argument("--precision", choices=("high", "highest"), default="high")
    parser.add_argument(
        "--window-steps",
        type=int,
        default=0,
        help="Paired short intervention on non-FPM middle and far rows",
    )
    args = parser.parse_args()
    if args.window_steps < 0:
        parser.error("Window length must be nonnegative")
    cp = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    m9 = cp["config"].get("m9", False)
    args.output.mkdir(parents=True, exist_ok=True)
    if args.hard_course:
        cp["config"]["hard_course"] = True
    torch.set_float32_matmul_precision(args.precision)
    from functools import partial

    from research_a.online.m9 import preview_grid

    layout = cp["config"].get("preview_layout", "legacy")
    first = int((preview_grid("cpu", layout)[::5, 0] < 0.75).sum())
    modes = [("normal", None), ("flat_far", partial(flatten_far, first=first))]
    if args.window_steps:
        if not m9:
            parser.error("A short preview intervention requires M9")
        modes = [
            (f"{region}_{arm}", None)
            for region in ("middle", "far")
            for arm in ("normal", "flat")
        ]
    for name, transform in modes:
        if not m9 and transform is not None:
            break
        window = None
        if args.window_steps:
            region, arm = name.split("_")
            span = (1, 4) if region == "middle" else (4, 6)
            window = PreviewWindow(*span, args.window_steps, arm == "flat")
        audit = Audit(m9 and transform is None and window is None, first, window)
        run = cp["run"]
        torch.manual_seed(run["eval_seed"])
        rows = evaluate(
            cp,
            run["eval_rows"] or [1, 3, 5, 7, 9],
            run["eval_repeats"],
            run["eval_seed"],
            run["episode_steps"],
            stage="D",
            audit=audit,
            scan_transform=transform,
        )
        data = dict(
            preview_layout=layout,
            outcomes=rows,
            audit=audit.summarize(),
            seed=run["eval_seed"],
            mode=name,
            checkpoint=str(args.checkpoint),
            precision=args.precision,
            hard_course=cp["config"].get("hard_course", False),
        )
        data = finite_summary(data)
        if window is not None:
            data["window_steps"] = args.window_steps
            if arm == "normal":
                reference, baseline = audit, rows
            else:
                data["paired"] = paired_summary(reference, audit, baseline, rows)
                print(region, "matched", data["paired"]["matched"])
        (args.output / f"{name}.json").write_text(
            json.dumps(data, indent=2, allow_nan=False)
        )
        print(name, sum(r["passed"] for r in rows), data["audit"].get("events"))
