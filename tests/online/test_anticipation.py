import os
import subprocess
from types import SimpleNamespace

import pytest
import torch

from research_a.online.anticipation import forecast_loss, physical_targets
from research_a.online.low_step import StepActor
from research_a.online.replay import OnlineReplay
from scripts.online.audit_stair_leads import summarize


def actor():
    return StepActor(
        {
            "anticipate": True,
            "btp": True,
            "representation": "HC",
            "normalize": True,
            "tgi_recipe": True,
            "tgi_feedback": True,
            "course_fused_actor": True,
        }
    )


def test_future_changes_current_action_and_receives_policy_gradient():
    torch.manual_seed(123)
    a = actor()
    scan = torch.randn(6, 275)
    scan[:, 200:].view(6, 5, 15)[:, :, 10:] = 1
    history = torch.randn(6, 5, 96)
    cmd = torch.randn(6, 3)
    motion = torch.randn(6, 5, 10)

    def run(s):
        return a.mean(history, None, cmd, s, motion)

    original = run(scan)
    assert original.shape == (6, 29)
    alt = scan.clone()
    alt[:, -10:-5] += 1
    assert ((run(alt) - original).abs().amax(1) > 0).all()
    original.square().mean().backward()
    for p in a.parameters():
        assert p.grad is not None and p.grad.isfinite().all() and p.grad.norm() > 0
    for s in (scan, alt):
        s[:, 200:].view(6, 5, 15)[:, :, 10:] = 0
    torch.testing.assert_close(run(scan), run(alt), atol=0, rtol=0)
    torch.testing.assert_close(
        torch.compile(run, backend="eager", fullgraph=True)(scan), run(scan)
    )


def test_replay_future_mask_and_targets():
    r = OnlineReplay(3, "cpu", capacity=70)
    zeros = torch.zeros(3, dtype=torch.long)
    state = torch.zeros(3, 71)
    state[:, 3] = 1
    for t in range(80):
        state[:, 0] = t * 0.01
        impulse = torch.zeros(3, 6)
        if t == 33:
            impulse[2, 0] = 1
            state[2, 36] = 1
        end = state.clone()
        end[:, 0] = (t + 1) * 0.01
        force = torch.zeros(3, 2, 3)
        force[:, t % 2, 2] = 350
        r.append(
            state=state,
            next_state=end,
            command=torch.zeros(3, 3),
            frame=torch.zeros(3, 96),
            step=torch.tensor([t, t if t < 26 else t - 26, t]),
            episode=torch.tensor([0, int(t >= 26), 0]),
            fallen=torch.tensor([False, t == 25, False]),
            timeout=zeros.bool(),
            motion_frame=torch.zeros(3, 10),
            terrain_observation=torch.full((3, 275), float(t)),
            foot_force=force,
            impulse_velocity=impulse,
        )
    batch = r.read(zeros + 16, torch.arange(3), starts_only=True)
    geo = SimpleNamespace(feet=lambda s: (s[0][:, None].expand(-1, 2, -1), None))
    batch.update(physical_targets(r, batch, geo))
    assert batch["future_valid"].sum(1).tolist() == [5, 1, 2]
    assert (batch["observed_scan"] == 16).all()
    torch.testing.assert_close(
        batch["future_target"][0, :, 0, 0], torch.tensor([0.08, 0.16, 0.32, 0.48, 0.64])
    )
    assert (batch["future_target"][0, :, 1, 3] == 1).all()
    a = actor()
    loss = forecast_loss(a, batch)
    loss.backward()
    assert a.btp_head.readout[-1].weight.grad.norm() > 0
    batch["future_valid"].zero_()
    assert forecast_loss(a, batch) == 0


def test_tread_pairs_exclude_unknown_or_reversed_crossings():
    assert summarize(list(zip("LL?RL", range(5)))) == {"LL": 1, "LR": 0, "RL": 1, "RR": 0}


def test_launch(tmp_path):
    from scripts.online.train_terrain_wm import parse_training_args

    stub = tmp_path / "python"
    stub.write_text('#!/bin/bash\nprintf "%s\\n" "$@"\n')
    stub.chmod(0o755)
    argv = subprocess.check_output(
        ["bash", "scripts/online/run_anticipation.sh", "scratch"],
        env=dict(os.environ, PATH=f"{tmp_path}:/usr/bin:/bin"),
        text=True,
    ).splitlines()[2:]
    _, args, _ = parse_training_args(argv)
    assert (
        args.anticipate
        and args.record_depth_windows
        and args.from_scratch
        and not args.m8_init
    )
    with pytest.raises(SystemExit):
        parse_training_args(argv + ["--btp-warm-weights", "x"])
