"""Frozen M9 diagnostics, no parameter updates."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import warp as wp
from audit_paired_returns import critic_for
from evaluate_pstm_holdout import (
    CourseGeometry,
    StepActor,
    TerrainCourse,
    TerrainG1,
    proprioception,
    stage_specs,
    unpack,
)
from train_terrain_wm import imagined_step

from research_a.online.course_reward import touchdown_event
from research_a.online.dynamics import dynamics_step, new_model
from research_a.online.env import FlatG1
from research_a.online.gpu_course_depth import (
    DEPTH_AGE,
    GpuCourseDepth,
    GpuImaginedDepth,
)
from research_a.online.policy import flat_returns

H = [8, 16, 32, 48, 64, 96]
times = list(range(100, 381, 40))
torch.manual_seed(917)
cp = torch.load(sys.argv[1], weights_only=True, mmap=True, map_location="cpu")
out = Path(sys.argv[2])
out.mkdir(exist_ok=True, parents=True)
cfg = cp["config"]
atlas = TerrainCourse(
    stage_specs(
        "D",
        "validation",
        [1, 3, 5, 7, 9],
        box_layout=cfg["box_layout"],
        hard_course=cfg["hard_course"],
    ),
    pit_floor=cfg["pit_floor"],
)
k = len(atlas.tiles)


def setup(n):
    e = TerrainG1(n, cfg, atlas, max_steps=1050, seed=111)
    g = CourseGeometry(e.model, e.device, e.surface)
    g.configure_world(cfg, atlas)
    g.reward = e.feedback_reward
    g.reward.margin_weight = cfg["margin_weight"]
    g.reward.touchdown_delay = cfg["touchdown_delay"]
    return e, g


wm = new_model("cuda:0", cfg)
wm.load_state_dict(cp["model"])
wm.eval().requires_grad_(False)
a = StepActor(cfg).cuda().eval().requires_grad_(False)
a.load_state_dict(cp["ema"])
v = critic_for(cp)
print(
    "round",
    cp["round"],
    k,
    cp["fpm_active"],
    a.rising_edge,
    a.directed_reward,
    cfg["touchdown_delay"],
    flush=True,
)


@torch.no_grad()
def closed(s, e, g, t, raw, h, mask, cmd, prev, before, scan):
    recent = s.sequence[:, None] - s.lag
    refs = (s.rows[:, None] * s.capacity + recent % s.capacity).int()
    stamp = s.slot_ticks[refs]
    refs = refs.masked_fill((recent < 0) | (stamp < t - DEPTH_AGE), -1)
    scratch = (
        torch.arange(np.prod(s.branch_shape), device=e.device, dtype=torch.int32).view(
            s.branch_shape
        )
        + s.live_slots
    )
    depth = GpuImaginedDepth(
        s, refs, stamp, torch.full_like(e.steps, t), e.steps, None, scratch
    )
    st = unpack(raw)
    age = before.int() * 8
    events = []
    surv = []
    distance = []
    for j in range(96):
        if a.m9_v2:
            cmd = g.command(st)
        terrain = depth(st, cmd)
        if not j:
            torch.testing.assert_close(terrain, scan)
        st, prev, h, mask, _, _, _, p, _, contact, missing, *_ = imagined_step(
            a,
            v,
            wm,
            g,
            e.joints,
            st,
            h,
            mask,
            prev,
            terrain,
            torch.zeros_like(prev),
            before,
            cmd,
            age,
        )
        events.append(touchdown_event(before, contact, missing))
        surv.append(p)
        distance.append(st[0][:, 0] - raw[:, 0])
        before = contact
        age = torch.where(before >= 0.5, age + 1, 0)
    return torch.stack([torch.stack(z) for z in (events, surv, distance)])


@torch.no_grad()
def collect():
    n = k * 4
    e, g = setup(n)
    s = GpuCourseDepth(
        atlas,
        n,
        e.device,
        replay_capacity=0,
        actor_batch=n,
        horizon=96,
        representation=cfg["representation"],
        m9=True,
        preview_layout=cfg.get("preview_layout", "legacy"),
        m9_version=cfg.get("m9_version", 1),
        forward_stride=cfg["forward_stride"],
        query_layout="tgi",
        fpm_online=True,
        fpm_weights=cp["fpm"],
        command=g.command,
        mark_unknown=True,
    )
    s.fpm_active.fill_(cp["fpm_active"])
    h = e.qpos.new_zeros(n, 5, 96)
    mask = h.new_zeros(n, 5, dtype=torch.bool)
    live = torch.ones_like(e.steps, dtype=torch.bool)
    before = mask[:, :2].clone()
    rows = []
    traces = []
    vertical = [torch.zeros_like(before, dtype=torch.float)]
    for t in range(times[-1] + 96):
        raw = e.state()
        prev = e.joints.from_controls(e.ctrl)
        h = torch.cat(
            (h[:, 1:], proprioception(raw, e.joints.default, prev)[:, None]), 1
        )
        mask[:, -min(5, t + 1) :] = True
        cmd = g.command(unpack(raw))
        scan = s.observe(raw, e.steps, e.episode, t)
        action = a.transform(a.mean(h, mask, cmd, scan)).clamp(-10, 10)
        if t in times:
            print("anchor", t, live.sum().item(), flush=True)
            traces.append(closed(s, e, g, t, raw, h, mask, cmd, prev, before, scan))
        rows.append(
            (
                raw,
                prev,
                before,
                cmd,
                action,
                live.clone(),
                wp.to_torch(e.sim.wp_data.qacc_warmstart).clone(),
            )
        )
        _, _, bad, end = e.step(action)
        vertical.append(e.foot_forces[..., 2].mean(1))
        before = e.foot_forces[:, -1].norm(dim=-1) > 1
        live &= ~(bad | end)
        e.qpos[~live] = raw[~live, :36]
        e.qvel[~live] = 0
    torch.save(
        # Fz[t] describes the transition into raw[t], like the contact flag.
        [torch.stack(z).cpu() for z in zip(*rows)]
        + [torch.stack(vertical[:-1]).cpu(), torch.stack(traces).cpu()],
        out / "data.pt",
    )


if sys.argv[3] == "collect":
    collect()


def data():
    return [x.cuda() for x in torch.load(out / "data.pt", weights_only=True)]


def anchors(d):
    live = d[5][times]
    # sample up to 12 starts per map, spreading the sample over available times
    pairs = []
    rng = np.random.default_rng(917)
    for b in range(k):
        idx = np.argwhere(live[:, b::k].cpu().numpy())
        sel = rng.choice(len(idx), 12, replace=False)
        pairs.append([(times[t], b + w * k) for t, w in idx[sel]])
    return torch.tensor(pairs, device="cuda").transpose(0, 1)


def variants():
    gen = torch.Generator(device="cuda").manual_seed(918)
    rand = torch.randn(12, k, 8, 29, generator=gen, device="cuda") * 0.06
    eye = torch.eye(29, device="cuda")
    base = torch.cat([eye[:1] * 0, eye * 0.04, -eye * 0.04])
    return torch.cat((base.expand(12, k, -1, -1), rand), 2)


def trajectory(e, g, d, ids, delta, physical=False, grad=False):
    raw, pre, ct, cmd, actions, _live, warm = d[:7]
    t, b = ids.unbind(-1)
    start = raw[t, b]
    if physical:
        e.qpos.copy_(start[:, :36])
        e.qvel.copy_(start[:, 36:])
        wp.to_torch(e.sim.wp_data.qacc_warmstart).copy_(warm[t, b])
        e.steps.copy_(t)
    st = unpack(start)
    prev = pre[t, b]
    before = ct[t, b]
    age = before.int() * 8
    weight = torch.ones_like(t, dtype=torch.float)
    total = 0.0
    init = (actions[t, b] + delta).clamp(-10, 10).detach().requires_grad_(grad)
    result = []
    events = []
    for j in range(96):
        act = init if j == 0 else actions[t + j, b]
        target = e.joints.targets(act)
        if physical:
            st = unpack(FlatG1.step(e, act)[0])
            contact = (e.foot_forces[:, -1].norm(dim=-1) > 1).float()
            force = e.foot_forces.mean(1)
        else:
            st, pred, force = dynamics_step(wm, g, st, target, prev, with_force=True)
            contact = pred[:, 70:72].sigmoid()
        reward, missing = g.reward.score(
            st, cmd[t, b], contact, target, prev, force, prior_age=age
        )
        survival = 1 - g.reward.termination(st, soft=True)
        total = total + weight * reward
        weight = weight * 0.99 * survival
        events.append(touchdown_event(before, contact, missing))
        before = contact.detach()
        age = torch.where(before >= 0.5, age + 1, 0)
        prev = target
        if j + 1 in H:
            values = [
                total.detach()[:, None],
                st[0].detach(),
                st[2].detach(),
                g.feet(st)[0].detach().flatten(1),
                contact.detach(),
                weight.detach()[:, None],
            ]
            if grad:
                values.append(
                    torch.autograd.grad(total.sum(), init, retain_graph=j < 95)[0]
                )
            result.append(torch.cat(values, 1))
    return torch.stack(result), torch.stack(events)


@torch.no_grad()
def runphysical():
    d = data()
    pairs = anchors(d)
    delta = variants()
    if sys.argv[3] == "scale":
        delta[:, :, 1:59] *= 2.5
    prefix = "scale_v2_" if sys.argv[3] == "scale" else "physics"
    n = delta.size(2)
    e, g = setup(n * k)
    for i, idx in enumerate(pairs):
        path = out / (prefix + str(i) + ".pt")
        if path.exists():
            continue
        raw, events = trajectory(
            e, g, d, idx.repeat(n, 1), delta[i].transpose(0, 1).reshape(-1, 29), True
        )
        print(
            "physics",
            i,
            raw.isfinite().float().mean().item(),
            torch.cuda.max_memory_allocated() / 1e9,
            flush=True,
        )
        torch.save(
            (raw.view(6, n, k, -1).transpose(1, 2).cpu(), events[:, :k].cpu()), path
        )


if sys.argv[3] in ("scale", "physics"):
    runphysical()


def runwm():
    d = data()
    ids = anchors(d).flatten(0, 1)
    e, g = setup(k)
    delta = variants().flatten(0, 1)
    zero = delta[:, 0]
    with torch.no_grad():
        alt, _ = trajectory(
            e, g, d, ids.repeat_interleave(8, dim=0), delta[:, 59:].reshape(-1, 29)
        )
        print("alt", alt.isfinite().all(), flush=True)
    y, evt = trajectory(e, g, d, ids, zero, grad=True)
    print(
        "nominal",
        y.isfinite().all(),
        torch.cuda.max_memory_allocated() / 1e9,
        flush=True,
    )
    torch.save((y.cpu(), evt.cpu(), alt.view(6, len(ids), 8, -1).cpu()), out / "wm.pt")


if sys.argv[3] == "wm":
    runwm()


def summarize():
    d = data()
    ids = anchors(d).flatten(0, 1)
    t, b = ids.unbind(1)
    real, pev = zip(
        *(torch.load(out / f"physics{i}.pt", weights_only=True) for i in range(12))
    )
    real = torch.cat(real, 1).cuda()
    pev = torch.cat(pev, 1).cuda()
    y, ev, alt = [u.cuda() for u in torch.load(out / "wm.pt", weights_only=True)]
    target = real[:, :, 0]
    diff = y[:, :, :42] - target
    assert real.isfinite().all() and alt.isfinite().all() and y.isfinite().all()
    grad = (real[:, :, 1:30, 0] - real[:, :, 30:59, 0]) / 0.08
    cos = torch.nn.functional.cosine_similarity(y[:, :, 42:], grad, dim=-1)
    i, j = torch.triu_indices(8, 8, 1)
    re = real[:, :, 59:, 0]
    est = alt[..., 0]
    gap = re[:, :, i] - re[:, :, j]
    win = (gap * (est[:, :, i] - est[:, :, j]) > 0).float()
    keys = np.array([cfg.kind for name, cfg in atlas.specs])
    # Both predictors face the same physics objective and the same windows.
    target48 = H.index(48)
    matched = d[5][t + 47, b]
    risk = pev[:48].any(0)
    by_risk = pd.DataFrame(
        dict(
            world=b.cpu().numpy(),
            t=t.cpu().numpy(),
            terrain=keys[b.cpu().numpy() % k],
            full=matched.cpu().numpy(),
            risk=risk.cpu().numpy(),
            wm_risk=ev[:48].any(0).cpu().numpy(),
        )
    )
    for h in (32, 48):
        q = H.index(h)
        model_diff = est[q, :, i] - est[q, :, j]
        rank48 = ((gap[target48] * model_diff) > 0).float().mean(1)
        by_risk[f"rank{h}"] = (rank48 * 100).cpu().numpy()
        by_risk[f"cos{h}"] = (
            torch.nn.functional.cosine_similarity(y[q, :, 42:], grad[target48], dim=-1)
            .cpu()
            .numpy()
        )
    by_risk[by_risk.full].to_csv(out / "matched48.csv", index=False)

    def frame(h, ids, **values):
        return pd.DataFrame(
            dict(
                h=h,
                kind=keys[ids.cpu().numpy() % k],
                world=ids.cpu().numpy(),
                **{key: z.cpu().numpy() for key, z in values.items()},
            )
        )

    rec = []
    cuts = []
    for u, h in enumerate(H):
        rec.append(
            frame(
                h,
                b,
                t=t,
                full=d[5][t + h - 1, b],
                root=diff[u, :, 1:4].norm(dim=1) * 100,
                joint=diff[u, :, 4:33].square().mean(-1).sqrt() * 57.29578,
                foot=diff[u, :, 33:39].view(-1, 2, 3).norm(dim=-1).mean(-1) * 100,
                contact=((y[u, :, 39:41] > 0.5) == target[u, :, 39:41].bool())
                .float()
                .mean(-1)
                * 100,
                cos=cos[u],
                rank=win[u].mean(-1) * 100,
                relrank=(win[u] * gap[u].abs()).sum(-1)
                / gap[u].abs().sum(-1).clamp_min(1e-9)
                * 100,
                real_event=pev[:h].any(0),
                wm_event=ev[:h].any(0),
                wm_alive=y[u, :, 41] / 0.99**h,
                real_alive=target[u, :, 41] / 0.99**h,
            )
        )
        valid = d[5][times]
        event, surv, dist = (
            d[-1].permute(1, 2, 0, 3)[:, :h, :, :].flatten(2)[:, :, valid.flatten()]
        )
        rr = torch.ones_like(surv, requires_grad=True)
        vv = torch.zeros_like(rr[0])
        ret, _ = flat_returns(
            rr, surv, [vv] * (h + 1), event.bool(), event_delay=cfg["touchdown_delay"]
        )
        coeff = torch.autograd.grad(ret.sum(), rr)[0]
        mass = coeff.cumsum(0)
        last = (coeff > 0).sum(0)
        q90 = (mass < 0.9 * mass[-1]).sum(0) + 1
        first = torch.where(
            event.bool(), torch.arange(1, h + 1, device="cuda")[:, None], h + 1
        ).amin(0)
        cap = (first + cfg["touchdown_delay"]).clamp_max(h)
        assert (last <= cap).all()
        ix, world = valid.nonzero(as_tuple=True)
        cuts.append(
            frame(
                h,
                world,
                t=torch.tensor(times, device="cuda")[ix],
                cap=cap,
                cut=cap < h,
                last=last,
                q90=q90,
                weight=mass[-1],
                dx=dist.gather(0, (last - 1)[None])[0],
            )
        )
    df = pd.concat(rec)
    cl = pd.concat(cuts)
    df.to_csv(out / "samples.csv", index=False)
    cl.to_csv(out / "closed.csv", index=False)
    for group in [["h"], ["kind", "h"]]:
        for full in [False, True]:
            z = df[df.full] if full else df
            table = z.groupby(group).agg(
                n=("root", "size"),
                root=("root", "median"),
                foot=("foot", "median"),
                joint=("joint", "median"),
                contact=("contact", "mean"),
                cos=("cos", "median"),
                rank=("rank", "mean"),
                weighted=("relrank", "mean"),
                event=("real_event", "mean"),
                model=("wm_event", "mean"),
            )
            table.to_csv(out / (group[0] + ("_valid" if full else "_all") + ".csv"))
            if len(group) == 1:
                print(table.round(3).to_string())
        c = cl.groupby(group).agg(
            n=("last", "size"),
            cut=("cut", "mean"),
            last=("last", "mean"),
            median=("last", "median"),
            q90=("q90", "median"),
            dx=("dx", "median"),
        )
        c["early"] = cl[cl.cut].groupby(group)["last"].median()
        c.to_csv(out / (group[0] + "_cuts.csv"))
        if len(group) == 1:
            print(c.round(3).to_string())


if sys.argv[3] == "report":
    summarize()


def check():
    d = data()
    t, b = anchors(d).flatten(0, 1).unbind(1)
    y = torch.load(out / "wm.pt", weights_only=True)[0].cuda()

    def read(prefix):
        return torch.cat(
            [
                torch.load(out / f"{prefix}{i}.pt", weights_only=True)[0]
                for i in range(12)
            ],
            1,
        ).cuda()

    r = read("physics")
    l = read("scale_v2_")

    def fd(arr):
        return arr[:, :, 1:30, 0] - arr[:, :, 30:59, 0]

    cos = torch.nn.functional.cosine_similarity
    df = pd.read_csv(out / "samples.csv")
    assert np.all(df.world.values == np.tile(b.cpu().numpy(), 6))
    df["scale_cos"] = cos(y[:, :, 42:], fd(l), dim=-1).flatten().cpu().numpy()
    df["phys_cos"] = cos(fd(r), fd(l), dim=-1).flatten().cpu().numpy()
    df["common"] = d[5][t + 95, b].repeat(6).cpu().numpy()
    df["replay_cm"] = (
        (
            (
                r[:, :, 0, 1:4]
                - torch.stack(
                    [d[0][(t + h).clamp_max(len(d[0]) - 1), b, :3] for h in H]
                )
            ).norm(dim=-1)
            * 100
        )
        .flatten()
        .cpu()
        .numpy()
    )
    df.loc[df.t + df.h >= len(d[0]), "replay_cm"] = np.nan
    df["same_seed_cm"] = (
        ((r[:, :, 0, 1:4] - l[:, :, 0, 1:4]).norm(dim=-1) * 100).flatten().cpu().numpy()
    )
    # Reach from current pelvis along its initial heading, furthest foot centre before the horizon.
    from research_a.models.rollout import heading

    _e, g = setup(k)
    ix, world = d[5][times].nonzero(as_tuple=True)
    start = torch.tensor(times, device="cuda")[ix]
    st = unpack(d[0][start, world])
    axis = heading(st[1])[:, :, 0]
    feet = torch.stack(
        [
            g.feet(unpack(d[0][(start + j).clamp_max(len(d[0]) - 1), world]))[0]
            for j in range(1, 97)
        ]
    )
    reach = ((feet - st[0][:, None]) * axis[:, None]).sum(-1).amax(-1).cummax(0).values
    cc = pd.read_csv(out / "closed.csv")
    assert np.all(cc.world.values == np.tile(world.cpu().numpy(), 6))
    cc["reach"] = torch.stack([reach[h - 1] for h in H]).flatten().cpu().numpy()
    cc["full"] = (
        torch.stack([d[5][start + h - 1, world] for h in H]).flatten().cpu().numpy()
    )
    cc.loc[cc.t + cc.h >= len(d[0]), "reach"] = np.nan
    cc.to_csv(out / "closed_checked.csv", index=False)
    df.to_csv(out / "verified.csv", index=False)
    m = df[df.common]
    print(
        m.groupby("h")[
            [
                "root",
                "foot",
                "joint",
                "cos",
                "scale_cos",
                "phys_cos",
                "replay_cm",
                "same_seed_cm",
            ]
        ]
        .median()
        .round(4)
        .to_string()
    )
    print(m.groupby("h")[["rank", "contact"]].mean().round(2))
    print(cc[cc.full].groupby("h").reach.quantile([0.5, 0.9, 0.95]).unstack().round(3))
    print(df[df.full].groupby("h").replay_cm.quantile([0.5, 0.9]).unstack())
    print(df[df.full & (df.h == 32)].groupby("kind")[["real_event", "wm_event"]].sum())


if sys.argv[3] == "check":
    check()


def tables():
    x = pd.read_csv(out / "verified.csv")
    c = pd.read_csv(out / "closed_checked.csv")
    z = x[x.full].pivot(index=["world", "t"], columns="h", values="rank")
    rows = []
    for h in [48, 64, 96]:
        diff = (z[h] - z[32]).dropna()
        s = diff.groupby(diff.index.get_level_values(0) % k).agg(["sum", "size"]).values
        b = s[np.random.default_rng(917).integers(len(s), size=(10000, len(s)))].sum(1)
        lo, hi = np.quantile(b[:, 0] / b[:, 1], [0.025, 0.975])
        rows.append({"h": h, "n": len(diff), "delta": diff.mean(), "lo": lo, "hi": hi})
    pd.DataFrame(rows).to_csv(out / "paired.csv", index=False)
    cuts = c.groupby(["kind", "h"]).agg(
        starts=("world", "size"),
        cut_rate=("cut", "mean"),
        direct_mean=("last", "mean"),
        mass90=("q90", "median"),
    )
    cuts["cut_median"] = c[c.cut].groupby(["kind", "h"])["last"].median()
    cuts["reach90"] = c[c.full].groupby(["kind", "h"]).reach.quantile(0.9)
    agg = (
        x[x.full]
        .groupby(["kind", "h"])
        .agg(
            n=("root", "size"),
            pelvis_cm=("root", "median"),
            feet_cm=("foot", "median"),
            joint_deg=("joint", "median"),
            contact_pct=("contact", "mean"),
            cos04=("cos", "median"),
            cos10=("scale_cos", "median"),
            rank_pct=("rank", "mean"),
        )
    )
    agg.join(cuts).round(5).to_csv(out / "six.csv")
    assert len(agg) == 36 and len(c) == 6 * c.world.groupby(c.h).size().max()
    names = {
        "random_rough": "起伏地",
        "stairs": "楼梯",
        "gaps": "沟壑",
        "stepping_stones": "踏脚石",
        "random_boxes": "箱体",
        "slopes_ridges": "坡脊",
    }
    with (out / "terrain.md").open("w") as f:
        for name, label in names.items():
            print(
                f"\n### {label}\n\n|步|完整样本|骨盆 cm|双足 cm|关节 °|接触 %|方向 .04|方向 .10|排序 %|闭环提前截断 %|截断组中位步数|\n|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
                file=f,
            )
            for h, r in agg.join(cuts).loc[name].iterrows():
                value = "—" if pd.isna(r.cut_median) else f"{r.cut_median:g}"
                print(
                    f"|{h}|{r.n:.0f}|{r.pelvis_cm:.2f}|{r.feet_cm:.2f}|{r.joint_deg:.2f}|{r.contact_pct:.1f}|{r.cos04:.2f}|{r.cos10:.2f}|{r.rank_pct:.1f}|{100 * r.cut_rate:.1f}|{value}|",
                    file=f,
                )


if sys.argv[3] == "tables":
    tables()
