"""CPU-only checks. No optimizer, training run or simulator is required."""

from types import SimpleNamespace

import pytest
import torch

from research_a.online.dynamics import new_model
from research_a.online.replay import OnlineReplay
from research_a.online.tgi_cold import ColdStarts, update_scales
from scripts.online.train_terrain_wm import parse_training_args


def test_profile():
    def parse(*args):
        return parse_training_args(["--tgi-cold", "output", *args])[1]

    args = parse()
    assert args.from_scratch and not args.physical_ppo and not args.keep_history
    assert args.envs >= 4096 and args.steps is None and args.wm_warmup == 300
    assert args.imag_noise == 0.2 and args.physical_noise == 0.1
    assert args.eval_seed == args.seed + 3 and args.support_from == 1
    duplicate = parse("--seed", "109", "--eval-seed", "111",
                      "--support-replay", "--support-from", "1515")
    assert (duplicate.seed, duplicate.eval_seed, duplicate.support_from) == (109, 111, 1515)
    for bad in (
        ["--support-from", "1515"],
        ["--support-replay", "--support-from", "0"],
        ["--unified-c"],
        ["--physical-ppo"],
        ["--envs", "64"],
        ["--keep-history"],
        ["--freeze-wm"],
    ):
        with pytest.raises(SystemExit):
            parse(*bad)


def test_reset_and_push_are_training_subsets():
    n = 100
    starts = ColdStarts(n, "cpu")
    g = torch.Generator().manual_seed(9)
    v = torch.zeros(n, 35)
    flat = torch.arange(n) < 80
    starts.reset(slice(None), flat, v, g)
    active = starts.explore
    assert active.sum() > 40 and (flat & ~active).any()
    assert not (active & ~flat).any()
    assert not v[~active].any()
    assert (v.abs() <= starts.initial).all()
    goal = starts.command(torch.zeros(n, 3))
    assert (goal[active, 0] >= 0.25).all() and not goal[~active].any()
    assert not starts.push(torch.zeros(n, dtype=torch.long), v, g).any()
    t = starts.next_push.clone()
    before = v.clone()
    push = starts.push(t, v, g)
    torch.testing.assert_close(v[:, :6], before[:, :6] + push)
    assert not push[~active].any() and (starts.next_push[active] > t[active]).all()
    starts.reset(torch.tensor([0]), torch.tensor([False]), v, g)
    assert not starts.explore[0]


def test_push_is_a_new_start_but_not_a_predictable_transition():
    replay = OnlineReplay(2, "cpu", 16)
    state = torch.zeros(2, 71)
    state[:, 3] = 1.0
    z = torch.zeros(2, dtype=torch.long)
    for t in range(24):
        jump = torch.zeros(2, 6)
        if t == 16:
            jump[0, 0] = 0.5
        state[:, 36:42] += jump
        next_state = state.clone()
        next_state[:, 36] += 0.125
        replay.append(
            state=state,
            next_state=next_state,
            step=z + t,
            episode=z,
            fallen=z.bool(),
            timeout=z.bool(),
            frame=torch.zeros(2, 96),
            impulse_velocity=jump,
            target=torch.zeros(2, 29),
            previous=torch.zeros(2, 29),
        )
        state = next_state

    with pytest.raises(ValueError):
        replay.read(torch.tensor([15]), torch.tensor([0]))
    replay.read(torch.tensor([15, 16]), torch.tensor([1, 0]))
    replay.read(torch.tensor([15]), torch.tensor([0]), starts_only=True)
    for _ in range(3):
        t, w = replay.sample_indices(100)
        assert ((w != 0) | (t == 16)).all()
    model = new_model(
        "cpu", {"contact_impulse": True, "wm_encoding": "g1", "tgi_cold": True}
    )
    geo = SimpleNamespace(features=lambda s, a, b: s[3][:, :1].expand(-1, 196))
    update_scales(model, geo, replay, 8)
    assert model.input_stats.count == 16
    assert model.y_mean[6] == 0.125 and model.y_scale.min() > 0
    assert torch.isfinite(model.x_scale).all()
    assert "delta_stats.count" in model.state_dict()


def test_support_replay_respects_causality_and_valid_windows():
    from research_a.online.tgi_cold import SupportReplay

    replay = OnlineReplay(2, "cpu", 16)
    z = torch.zeros(2, dtype=torch.long)
    state = torch.zeros(2, 71)
    state[:, 36] = .25
    for t in range(24):
        jump = torch.zeros(2, 6)
        if t == 16:
            jump[0, 0] = .2
        state = state.clone()
        state[:, 36:42] += jump
        force = torch.zeros(2, 2, 3)
        if t in (12, 15, 22):
            force[:, 0, 2] = 90
        replay.append(state=state, next_state=state, step=z+t, episode=z,
                      fallen=z.bool(), timeout=z.bool(), frame=torch.zeros(2, 96),
                      foot_force=force, impulse_velocity=jump)
    sampler = SupportReplay(replay)
    assert sorted(sampler.pools[True][0].tolist()) == [13, 13, 16, 16, 23, 23]
    assert sorted(sampler.pools[False][0].tolist()) == [13, 16, 16]
    for policy in (True, False):
        b = sampler.sample(12, generator=torch.Generator().manual_seed(5), starts_only=policy)
        assert len(b["start"]) == 12
        assert set(b["start"][-3:].tolist()) <= {13, 16, 23}
    replay.count += 1
    with pytest.raises(RuntimeError):
        sampler.sample(12, generator=None)


@pytest.mark.parametrize("saved,override,expected", [
    ("none", "bf16", "bf16"), ("bf16", None, "bf16"),
    ("bf16", "none", "none"), ("none", None, "none"),
])
def test_precision_override_for_paired_resume(monkeypatch, saved, override, expected):
    state = {
        "round": 1514, "restart": True,
        "config": {"continuous_course": True, "tgi_cold": True},
        "run": {"tgi_cold": True, "from_scratch": True, "amp": saved,
                "wm_backend": "cuda-graph", "actor_backend": "cuda-graph",
                "envs": 4096, "seed": 108},
    }
    monkeypatch.setattr(torch, "load", lambda *a, **kw: state)
    options = ["--amp", override] if override else []
    _, args, _ = parse_training_args(["--resume", "cp.pt", "run", *options])
    assert args.amp == expected and args.eval_seed == 111
    assert args.wm_backend == args.actor_backend == "cuda-graph"
