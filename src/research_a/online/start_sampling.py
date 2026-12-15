"""Causal, per-foot diagnostics and stratified Actor starts. Never reads future labels."""

from time import perf_counter

import torch

from research_a.models.rollout import unpack


def quotas(n):
    # Largest remainder, preserving exactly n starts even for small smoke batches.
    weights = (25, 5, 15, 20, 35)
    sizes = [n * w // 100 for w in weights]
    for i in sorted(range(5), key=lambda i: -(n * weights[i] % 100))[: n - sum(sizes)]:
        sizes[i] += 1
    return sizes


def _distinct(cells):
    # Rows and columns are monotone after clipping. Keep the first distinct
    # coordinate on each axis, including when restricting to the core.
    x, y = cells.unbind(-1)
    first = torch.ones_like(x, dtype=torch.bool)
    first[..., 1:, :] &= x[..., 1:, :] != x[..., :-1, :]
    first[..., :, 1:] &= y[..., :, 1:] != y[..., :, :-1]
    return first


def _quantile(sorted_z, count, q):
    index = (count - 1).clamp_min(0) * q
    a = sorted_z.gather(-1, index.floor().long()[..., None]).squeeze(-1)
    b = sorted_z.gather(-1, index.ceil().long()[..., None]).squeeze(-1)
    return torch.where(count > 0, torch.lerp(a, b, index.frac()), 0.0)


def describe(info, now, contact, *, span=0.04, edge=0.06, minimum=9):
    """Only observed metric heights count. Unknown values never form edges."""
    raw = info["cells"].reshape(-1, 2, 7, 7, 2)
    cells = torch.stack((raw[..., 0].clamp(0, 32), raw[..., 1].clamp(0, 20)), -1)
    distinct = _distinct(cells)
    z = info["z"].reshape(-1, 2, 7, 7)
    valid = z.isfinite()
    known = valid & distinct
    core = _distinct(cells[..., 2:5, 2:5, :])
    core_n = core.sum((-1, -2))
    core_seen = (core & valid[..., 2:5, 2:5]).sum((-1, -2))
    n = known.sum((-1, -2))
    denom = distinct.sum((-1, -2))
    values = z.masked_fill(~known, torch.inf).flatten(2).sort().values
    spread = _quantile(values, n, 0.9) - _quantile(values, n, 0.1)
    jumps = []
    for axis in (-1, -2):
        delta = torch.diff(z, dim=axis).abs()
        jumps.append(delta.masked_fill(~delta.isfinite(), 0).amax((-1, -2)))
    jump = torch.maximum(*jumps)
    center = valid[..., 3, 3]
    # Require six distinct core samples even if clipping reduced the denominator.
    clear = center & (core_seen >= 6) & (3 * core_seen >= 2 * core_n)
    varied = (n >= minimum) & ((spread >= span) | (jump >= edge))
    foot = torch.where(n == 0, 0, torch.where(varied, 3, torch.where(clear, 2, 1)))
    both = torch.where(
        (foot == 0).all(1),
        0,
        torch.where((foot == 3).any(1), 3, torch.where((foot == 2).all(1), 2, 1)),
    )
    single = contact.bool().sum(1) == 1
    group = torch.where(
        single, torch.where(contact[:, 0].bool(), foot[:, 1], foot[:, 0]), both
    )
    rank = info["source"].long()
    age = now[:, None] - info["stamps"].gather(1, rank.clamp_min(0))
    age = age.reshape_as(z)
    latest = age.masked_fill(~known, 1000).amin((-1, -2)).masked_fill(n == 0, -1)
    oldest = age.masked_fill(~known, -1).amax((-1, -2))
    return dict(
        group=group,
        foot=foot,
        center=center,
        core=core_seen / core_n,
        coverage=n / denom,
        distinct=denom,
        known=n,
        core_distinct=core_n,
        core_known=core_seen,
        outside=(raw != cells).any(-1).sum((-1, -2)),
        spread=spread,
        jump=jump,
        youngest=latest,
        oldest=oldest,
        mean_age=(age * known)
        .sum((-1, -2))
        .float()
        .div(n.clamp_min(1))
        .masked_fill(n == 0, -1),
    )


def assign_imagination_command(batch, generator):
    command = batch["command"][:, 0]
    if "route" in batch:
        from research_a.online.btp_routes import M5_WIDTH
        if batch["route"].shape[-1] == M5_WIDTH:
            batch["imagination_command"] = command
            return
    stand = (
        torch.rand((len(command), 1), device=command.device, generator=generator) < 0.1
    )
    batch["imagination_command"] = torch.where(stand, 0.0, command)


def _rank(keys):
    """Occurrence number per key in current randomized order."""
    _, inverse = torch.unique(keys, return_inverse=True, dim=0)
    order = inverse.argsort(stable=True)
    sorted_ids = inverse[order]
    where = torch.arange(len(order), device=keys.device)
    first = torch.ones_like(where, dtype=torch.bool)
    first[1:] = sorted_ids[1:] != sorted_ids[:-1]
    rank = where - torch.where(first, where, 0).cummax(0).values
    return torch.empty_like(rank).scatter_(0, order, rank)


def select(group, tick, env, tile, episode, n):
    """Reserve a uniform prefix. Only the targeted arm may reorder candidates.

    The first n candidates must be IID uniform. Unfilled quotas draw from this
    prefix's unused uniform reserve, independent of group.
    """
    uniform, *sizes = quotas(n)
    index = torch.arange(len(group), device=group.device)
    fresh = _rank(torch.stack((tick, env), 1)) == 0
    targeted = fresh & (index >= n)
    # Round-robin across tile, episode and time strata in each class.
    candidates = index[targeted]
    for keys in (
        (group, env, episode, tick // 20),
        (group, env, episode),
        (group, tile),
    ):
        rank = _rank(torch.stack(keys, 1)[candidates])
        candidates = candidates[rank.argsort(stable=True)]
    chosen = [candidates[group[candidates] == g][:size] for g, size in enumerate(sizes)]
    shortage = [size - len(ids) for size, ids in zip(sizes, chosen, strict=True)]
    return torch.cat((index[: uniform + sum(shortage)], *chosen)), shortage


@torch.no_grad()
def sample_starts(replay, sensor, n, rng, command_rng, *, mixed, event_geo=None):
    """Recheck candidates in scratch-sized chunks before the actual rollout."""
    begin = perf_counter()
    tick, env = replay.sample_indices(
        (7 if mixed else 1) * n, generator=rng, starts_only=True
    )
    data = replay.data

    def get(key):
        return data[key][tick % replay.capacity, env]

    if mixed:
        # Keep independent uniform reserve. Use collection-time tags to shortlist
        # at most 2n targeted candidates, leaving room for predictor drift.
        old = get("scan_group")
        tail = torch.arange(n, len(tick), device=tick.device)
        _, *sizes = quotas(n * 2)
        preferred = torch.cat(
            [tail[old[n:] == g][:size] for g, size in enumerate(sizes)]
        )
        mask = torch.ones_like(old, dtype=torch.bool)
        mask[preferred] = False
        keep = torch.cat((preferred, tail[mask[n:]]))[: 2 * n]
        keep = torch.cat((torch.arange(n, device=tick.device), keep))
        tick, env = tick[keep], env[keep]
    regular = len(tick)
    counts = [0, 0]
    if event_geo is not None:
        extra, rows, counts = event_pairs(replay, event_geo, n // 8, rng)
        tick, env = torch.cat((tick, extra)), torch.cat((env, rows))
    commands = dict(command=get("command")[:, None])
    assign_imagination_command(commands, command_rng)
    cmd = commands["imagination_command"]
    checked = []
    for start in range(0, len(tick), n):
        sl = slice(start, start + n)
        branch = sensor.branch(replay, dict(start=tick[sl], env=env[sl]))
        info = dict(stamps=branch.stamps)
        state = unpack(data["state"][tick[sl] % replay.capacity, env[sl]])
        sensor.features(state, branch.refs, cmd[sl], details=info)
        checked.append(
            describe(
                info,
                tick[sl],
                data["contact"][tick[sl] % replay.capacity, env[sl]],
                **sensor.scan_thresholds,
            )
        )
    current = torch.cat([v["group"] for v in checked])
    if mixed:
        pick, shortage = select(
            current[:regular],
            tick[:regular],
            env[:regular],
            get("tile")[:regular],
            get("episode")[:regular],
            n,
        )
        if len(tick) > regular:
            pick = torch.cat(
                (
                    pick[: n - (len(tick) - regular)],
                    torch.arange(regular, len(tick), device=tick.device),
                )
            )
    else:
        pick, shortage = torch.arange(n, device=tick.device), [0] * 4
    batch = replay.read(tick[pick], env[pick], starts_only=True)
    batch["imagination_command"] = cmd[pick]
    group = current[pick]
    age = get("step")[pick]
    old = get("scan_group").long()
    metrics = dict(
        event_pairs_gap_impact=counts,
        start_shortage=shortage,
        start_counts=group.bincount(minlength=4).tolist(),
        start_migration=(old * 4 + current)
        .bincount(minlength=16)
        .reshape(4, 4)
        .tolist(),
        start_unique=len(torch.unique(tick[pick] * replay.num_envs + env[pick])),
        start_tiles=len(torch.unique(get("tile")[pick])),
        start_versions=len(torch.unique(get("fpm_version")[pick])),
        start_by_age=(
            torch.bucketize(age, age.new_tensor([0, 5, 10, 20, 32, 50, 74])) * 4 + group
        )
        .bincount(minlength=32)
        .reshape(8, 4)
        .tolist(),
    )
    for key in (
        "center",
        "core",
        "coverage",
        "outside",
        "distinct",
        "mean_age",
        "spread",
        "jump",
    ):
        values = torch.cat([v[key] for v in checked])[pick].float()
        if key == "mean_age":
            values = values.masked_fill(values < 0, torch.nan)
        average = values.nanmean(0)
        metrics["start_" + key] = [v if v == v else None for v in average.tolist()]
    metrics["start_sampling_s"] = perf_counter() - begin
    return batch, metrics


@torch.no_grad()
def event_pairs(replay, geo, limit, generator):
    """Offline only. Match an adverse outcome to a stable landing on the same tile.

    A large horizontal contact impulse is a collision proxy. Gap controls must
    span a physical pit and regain support. No event labels enter the batch.
    """
    r = replay
    d = r.data
    device = r.device
    empty = torch.empty(0, device=device, dtype=torch.long)
    if not limit or r.count - r.oldest < 12:
        return empty, empty, [0, 0]
    times = torch.arange(r.oldest, r.count, device=device)
    slots = times % r.capacity
    touch = d["next_contact"][slots] & ~d["contact"][slots]
    impact = d["foot_force"][slots, ..., :2].norm(dim=-1) > 120
    ended = d["fallen"][slots]
    candidates = (touch | impact | ended[..., None]).nonzero()
    perm = torch.randperm(len(candidates), device=device, generator=generator)
    candidates = candidates[perm[:4096]]
    if not len(candidates):
        return empty, empty, [0, 0]
    idx, e, leg = candidates.unbind(1)
    t = times[idx]
    row = torch.arange(len(t), device=device)

    def read(key, at):
        return d[key][at % r.capacity, e]

    def causal(at):
        return (
            (at >= r.oldest)
            & (read("episode", at) == read("episode", t))
            & r._eligible(at, e, 1)
        )

    state = unpack(read("next_state", t))
    foot = geo.feet(state)[0][row, leg]
    fraction = geo.support_fraction(state)[row, leg]
    settled = (
        (t + 5 < r.count)
        & (read("episode", t + 5) == read("episode", t))
        & ~read("fallen", t + 5)
    )
    safe = touch[idx, e, leg] & (fraction >= 0.8) & settled & ~impact[idx, e, leg]
    bad = (touch[idx, e, leg] & (fraction < 0.75)) | impact[idx, e, leg]
    tile = read("tile", t)
    selected = []
    counts = []
    for gap, low, high in ((True, 10, 30), (False, 5, 20)):
        lag = torch.randint(low, high + 1, t.shape, device=device, generator=generator)
        at = t - lag
        valid = causal(at)
        if gap:
            past = geo.feet(unpack(read("state", at)))[0][row, leg, :2]
            alpha = torch.linspace(0, 1, 17, device=device)[None, :, None]
            line = torch.lerp(past[:, None], foot[:, None, :2], alpha)
            z, hit = geo.terrain.query(line)
            pit = hit & (z < -0.59)
            failure = ended[idx, e] & pit.any(1)
            success = safe & pit[:, 1:-1].any(1) & ~pit[:, 0] & ~pit[:, -1]
        else:
            failure, success = bad, safe
        # Pair by tile using randomized within-tile ranks. Keep one copy
        # of a candidate per start, including across adverse event types.
        valid &= _rank(torch.stack((at, e), 1)) == 0
        if selected:
            used = torch.cat(selected, 0).flatten(0, 1)
            valid &= ~torch.isin(
                at * r.num_envs + e, used[:, 0] * r.num_envs + used[:, 1]
            )
        a = (valid & failure).nonzero().flatten()
        b = (valid & success & ~failure).nonzero().flatten()
        if len(a) and len(b):
            # Match the k-th failure with the k-th success on the same tile.
            key = lambda ids: tile[ids] * (len(t) + 1) + _rank(tile[ids, None])
            keys, order = key(b).sort()
            ka = key(a)
            where = torch.searchsorted(keys, ka).clamp_max(len(keys) - 1)
            ok = keys[where] == ka
            ids = torch.stack((a[ok], b[order[where[ok]]]), 1)[: limit - sum(counts)]
            selected.append(torch.stack((at[ids], e[ids]), -1))
            counts.append(len(ids))
        else:
            counts.append(0)
    if not selected:
        return empty, empty, counts
    result = torch.cat(selected).flatten(0, 1)
    return result[:, 0], result[:, 1], counts
