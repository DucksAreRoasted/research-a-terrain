import os
import subprocess

import pytest
import torch

from research_a.models.rollout import unpack
from research_a.online.btp import STEPS, WIDTH, BodyTrajectory, labels, mirror_corridor
from research_a.online.low_step import StepActor
from research_a.online.replay import OnlineReplay


def test_physical_labels_across_ring_wrap():
    r = OnlineReplay(4, "cpu", capacity=66)
    zeros = torch.zeros(4, dtype=torch.long)
    state = torch.zeros(4, 71)
    state[:, 3] = 1
    for tick in range(70):
        state[:, 0] = tick
        end = state.clone()
        end[:, 0] += 1
        impulse = torch.zeros(4, 6)
        if tick == 22:
            impulse[2, 1] = 1
            state[2, 37] = 1
            end[2, 37] = 1
        r.append(
            state=state,
            next_state=end,
            command=torch.zeros(4, 3),
            frame=torch.zeros(4, 96),
            episode=torch.tensor([0, int(tick >= 15), 0, 0]),
            step=torch.tensor([tick, tick - 15 if tick >= 15 else tick, tick, tick]),
            fallen=torch.tensor([False, tick == 14, False, False]),
            timeout=torch.tensor([False] * 3 + [tick == 69]),
            impulse_velocity=impulse,
        )
    x, _, target, valid = labels(r, zeros + 6, torch.arange(4))
    assert x.shape == (4, 70)
    torch.testing.assert_close(target[0, :, 0], torch.tensor(STEPS).float())
    assert valid.sum(1).tolist() == [5, 1, 2, 4]


def test_residual_and_mirror():
    actor = StepActor(
        {
            "normalize": True,
            "tgi_recipe": True,
            "tgi_feedback": True,
            "course_fused_actor": True,
            "btp": True,
        }
    )
    scan = torch.randn(3, 102 + WIDTH)
    body = scan[:, 102:]
    torch.testing.assert_close(mirror_corridor(mirror_corridor(body)), body)
    torch.testing.assert_close(mirror_corridor(body)[:, 5], body[:, 9])
    inputs = (torch.randn(3, 5, 96), torch.ones(3, 5), torch.randn(3, 3))
    out = actor.mean(*inputs, scan)
    torch.testing.assert_close(
        out, actor.predict(actor.encode(*inputs, scan[:, :102])), rtol=0, atol=0
    )
    (grad,) = torch.autograd.grad(out.sum(), actor.btp_head[-1].weight)
    assert grad.isfinite().all() and grad.abs().sum() > 0
    with torch.no_grad():
        actor.btp_head[-1].weight.fill_(0.01)
        changed = actor.mean(*inputs, scan)
        body.zero_()
        assert not torch.equal(changed, actor.mean(*inputs, scan))


def test_launcher_fresh_only(tmp_path):
    from scripts.online.train_terrain_wm import parse_training_args

    stub = tmp_path / "python"
    stub.write_text("""#!/bin/bash
printf '%s\\n' "$@"
""")
    stub.chmod(0o755)
    argv = subprocess.check_output(
        ["bash", "scripts/online/run_btp.sh", "scratch"],
        env=dict(os.environ, PATH=f"{tmp_path}:/usr/bin:/bin"),
        text=True,
    ).splitlines()[2:]
    _, args, restart = parse_training_args(argv)
    assert args.from_scratch and args.btp and args.tgi_cold and restart is None
    assert args.rounds == 8500 and args.checkpoint is None
    for extra in (
        ["--resume", "old.pt"],
        ["--fpm-weights", "old.pt"],
        ["--scan-source", "truth"],
    ):
        with pytest.raises(SystemExit):
            parse_training_args(argv + extra)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_six_terrain_corridor_graph():
    from research_a.online.gpu_course_depth import GpuCourseDepth
    from research_a.online.terrain_course import TerrainCourse, course_specs

    atlas = TerrainCourse(course_specs("validation", [2]))
    model = BodyTrajectory().cuda()
    sensor = GpuCourseDepth(
        atlas,
        6,
        "cuda:0",
        actor_batch=6,
        query_layout="tgi",
        fpm_online=True,
        mark_unknown=True,
        forward_stride=2,
        btp=model,
    )
    raw = torch.zeros(6, 71, device="cuda")
    raw[:, 3] = 1
    raw[:, :3] = torch.as_tensor(atlas.origins, device="cuda") + raw.new_tensor(
        [0.4, 4, 0.75]
    )
    steps = torch.zeros(6, dtype=torch.long, device="cuda")
    cmd = raw.new_tensor([[0.45, 0, 0]]).repeat(6, 1)
    scan = sensor.observe(raw, steps, steps, 0, command=cmd)
    assert scan.shape == (6, 177) and scan.isfinite().all()
    refs = (sensor.rows[:, None] * sensor.capacity).int().contiguous()
    state = unpack(raw)

    def query():
        return sensor.features(state, refs, cmd)[0]

    sensor.query(state, refs, cmd, offset=0)
    stats = sensor.metrics()
    for group in ("start", "physical", "imagined"):
        assert 0 <= stats[f"btp_{group}_visible_fraction"] <= 1
    sensor.btp = None
    expected = query()
    sensor.btp = model
    torch.testing.assert_close(query()[:, :102], expected, atol=0, rtol=0)
    hidden = model.corridor(state, cmd, sensor.surfaces, refs.fill_(-1))
    assert hidden.view(6, 5, 15)[:, :, 5:].count_nonzero() == 0
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        got = query()
    cmd[:, 0] = 0.9
    graph.replay()
    torch.testing.assert_close(got, query())
    torch.testing.assert_close(got[:, 103], cmd[:, 0] * 0.16)


def test_eval_only_checkpoint(tmp_path):
    from research_a.online.transfer import save_round
    from scripts.online.evaluate_btp import load_policy

    config = {
        "normalize": True,
        "tgi_recipe": True,
        "tgi_feedback": True,
        "course_fused_actor": True,
        "btp": True,
        "scan_source": "pstm",
    }
    actor = StepActor(config)
    body = BodyTrajectory()
    snapshot = {
        "config": config,
        "actor": actor.state_dict(),
        "ema": actor.state_dict(),
        "btp": body.state_dict(),
        "run": {},
        "progress": {},
        "model": {},
        "critic": {},
        "fpm": {},
        "fpm_active": True,
        "fpm_round": 1,
        "restart": {"replay": 1},
    }
    for step in (1, 2):
        save_round(tmp_path, dict(snapshot, round=step), tiered=True, best=step == 1)
    for name, step in (("latest", 2), ("best", 1), ("previous", 1)):
        saved = torch.load(tmp_path / (name + ".pt"), weights_only=True)
        assert (
            saved["weights_only"] and saved["round"] == step and "restart" not in saved
        )
        restored, predictor = load_policy(saved, "cpu")
        torch.testing.assert_close(restored.state_dict(), actor.state_dict())
        torch.testing.assert_close(predictor.state_dict(), body.state_dict())
