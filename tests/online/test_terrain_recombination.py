"""TRI training invariants independent of saved D checkpoints."""

import numpy as np
import pytest
import torch

from research_a.online.continuous_course import scaled_spec
from research_a.online.course_restart import cold_pilot_state
from research_a.online.sensor_noise import imu
from research_a.online.terrain_course import TerrainCourse, stage_specs
from research_a.online.tri import alternatives, eligible, mix_gradients
from scripts.online.train_terrain_wm import parse_training_args


def course(level=20):
    return TerrainCourse(
        [
            (name, scaled_spec(cfg, level))
            for name, cfg in stage_specs("D", "train", [11], box_layout="v2")
        ]
    )


@pytest.mark.parametrize("level", [1, 20])
def test_six_local_edits_preserve_original_geometry(level):
    source = course(level)
    before = source.replay_geometry()
    atlas, ids, bounds = alternatives(source)
    assert source.replay_geometry() == before and len(atlas.tiles) == 12
    assert (ids.flatten() == np.arange(12)).all()
    for i, ((name, cfg), (parts, _)) in enumerate(
        zip(source.specs, source.tiles, strict=True)
    ):
        a, b = [atlas.tiles[j][0] for j in ids[i]]
        assert 1.5 < bounds[i, 0, 0] < 7.5
        changes = 0
        for original, x, y in zip(parts, a, b, strict=True):
            np.testing.assert_allclose((x.top + y.top) / 2, original.top, atol=1e-7)
            assert x.top[:, 2].min() > x.bottom and y.top[:, 2].min() > y.bottom
            if not np.array_equal(x.top, y.top):
                changes += 1
        assert changes > 0
        if cfg.kind == "gaps":
            assert a[2].top[:, 0].max() < b[2].top[:, 0].max() < b[3].top[:, 0].min()
        if cfg.kind == "stairs":
            assert 0 < a[2].top[0, 2] < b[2].top[0, 2] < b[3].top[0, 2]
        if cfg.kind == "stepping_stones":
            assert changes == 15
    with pytest.raises(ValueError, match="No editable"):
        alternatives(course(0))


def test_clearance_rejects_stance_history_and_standing():
    root = torch.tensor([[1.6, 4.0, 0.7]]).repeat(5, 1)
    feet = root[:, None].repeat(1, 2, 1)
    history = feet.clone()
    mask = torch.ones(5, 2, dtype=torch.bool)
    feet[1, 1, 0] = 1.95
    history[2:4, 0, 0] = 2.1
    mask[3, 0] = False
    cmd = torch.ones_like(root)
    cmd[4] = 0
    box = torch.tensor([[[2.0, 3.8], [2.5, 4.2]]]).expand(5, -1, -1)
    assert eligible(box, root, feet, history, mask, cmd).tolist() == [
        True,
        False,
        False,
        True,
        False,
    ]


@pytest.mark.parametrize("precomputed", [False, True])
def test_actor_gradient_matches_one_joint_backward_and_keeps_graph_storage(precomputed):
    actor = torch.nn.Linear(2, 1)
    x = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    real = actor(x).mean()
    edit = actor(x.flip(1)).square().mean()
    expected = torch.autograd.grad(
        (real + 0.25 * edit) / 1.25, tuple(actor.parameters()), retain_graph=True
    )
    real.backward()
    addresses = [p.grad.data_ptr() for p in actor.parameters()]
    grads = torch.autograd.grad(edit, tuple(actor.parameters())) if precomputed else None
    total, stats = mix_gradients(actor, real, edit, 0.25, 1, gradients=grads)
    assert stats["tri_pairs"] == 1 and stats["tri_gradient_change"] > 0
    torch.testing.assert_close(total, (real + 0.25 * edit) / 1.25)
    for p, grad, addr in zip(actor.parameters(), expected, addresses, strict=True):
        assert p.grad.data_ptr() == addr
        torch.testing.assert_close(p.grad, grad)


def test_paired_imu_and_cli():
    frames = torch.randn(4, 96).repeat(2, 1)
    a, b = imu(frames, paired=True).chunk(2)
    assert torch.equal(a, b)

    def parse(*args):
        return parse_training_args([*args, "out"])[1]

    assert parse("--tgi-cold").tri_weight == 0
    assert parse("--tgi-cold", "--tri-weight", ".25").tri_pairs == 32
    for bad in (
        ["--tri-weight", "nan"],
        ["--tri-pairs", "0"],
        ["--tri-weight", "1", "--freeze-imagined-depth"],
    ):
        with pytest.raises(SystemExit):
            parse("--tgi-cold", *bad)
    with pytest.raises(SystemExit):
        parse("--from-scratch", "--tri-weight", "1")


def test_cold_prefix_retains_absolute_camera_indices_and_matching_labels():
    rows = torch.tensor([0, 0, 1, 2])
    worlds = torch.arange(3)
    state = {
        "version": 1,
        "env": {"q": worlds},
        "cold": {},
        "collector": {},
        "draw": [worlds],
        "warmstart": worlds,
        "replay": {"data": {"state": worlds[None]}},
        "labels": {"envs": rows, "labels": rows + 10},
        "camera": {
            "rows": rows,
            "cols": rows,
            "sequence": worlds,
            "archive": {"slot_at": rows * 24 + 2},
        },
    }
    saved = cold_pilot_state(state, 2, 24)
    assert saved["replay"]["data"]["state"].shape == (1, 2)
    assert saved["labels"]["labels"].tolist() == [10, 10, 11]
    assert saved["camera"]["archive"]["slot_at"].tolist() == [2, 2, 26]
    assert state["camera"]["rows"].numel() == 4
    with pytest.raises(ValueError):
        cold_pilot_state(state, 2, 12)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA PSTM")
def test_pstm_rebuild_matches_independent_edited_camera_and_wm():
    from types import SimpleNamespace

    from research_a.models.rollout import unpack
    from research_a.online.actions import JointTargets
    from research_a.online.course_reward import TerrainReward
    from research_a.online.env import flat_model
    from research_a.online.gpu_course_depth import GpuCourseDepth
    from research_a.online.terrain_course import CourseGeometry
    from research_a.online.tri import Recombination

    device = "cuda:0"
    orig = TerrainCourse([x for x in course().specs if x[1].kind == "stairs"])
    atlas, _, bounds = alternatives(orig)
    model = flat_model()
    joints = JointTargets(model, device, tgi_pose=True)
    env = SimpleNamespace(atlas=orig, model=model, joints=joints, device=device)
    geo = CourseGeometry(model, device, orig.lookup(device))
    geo.reward = TerrainReward(geo, joints, tgi=True)

    def camera(atlas, n):
        c = GpuCourseDepth(
            atlas,
            n,
            device,
            actor_batch=n,
            query_layout="tgi",
            fpm_online=True,
            command=geo.command,
            forward_stride=2,
            mark_unknown=True,
        )
        c.fpm_active.fill_(True)
        c.center_policy = lambda st, cmd, centers, nominal: (
            centers,
            nominal.expand_as(centers) + nominal.new_tensor([0.4, 0]),
        )
        return c

    sensor = camera(orig, 1)
    reference = camera(atlas, 2)
    reference.predictor.load_state_dict(sensor.predictor.state_dict())
    tri = Recombination(env, geo, sensor, {"wm_encoding": "g1", "wm_contact": "g1"}, 1)
    assert tri.sensor.predictor is sensor.predictor
    origin = torch.tensor(atlas.origins, device=device)
    state = torch.zeros(1, 71, device=device)
    state[:, 1:4] = state.new_tensor([4.0, 0.78, 1.0])
    state[:, 7:36] = joints.default
    zero = torch.zeros(1, device=device, dtype=torch.long)
    for tick in range(0, 61, 5):
        state[:, 0] = bounds[0, 0, 0] - 0.52 - (60 - tick) * 0.013
        sensor.observe(state, zero + tick, zero, tick)
        shifted = state.repeat(2, 1)
        shifted[:, :3] += origin
        expected = reference.observe(
            shifted, zero.repeat(2) + tick, zero.repeat(2), tick
        )
    batch = {
        "env": zero,
        "start": zero + 60,
        "state": state[:, None],
        "imagination_command": geo.command(unpack(state)),
    }
    replay = SimpleNamespace(
        data={
            "tile": zero[:, None],
            "episode": zero[:, None],
            "step": zero[:, None] + 60,
        },
        capacity=1,
    )
    branch = sensor.branch(replay, batch)
    prior = state.clone()
    pair = tri.prepare(replay, batch, branch)
    assert pair is not None
    assert torch.equal(prior, state)
    assert torch.equal(pair.depth.stamps, branch.stamps.repeat(2, 1))
    assert (pair.depth.refs[:, 13:] == -1).all()
    actual = pair.depth(unpack(pair.batch["state"][:, 0]))
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=0)
    assert (actual[0] - actual[1]).abs().max() > 0.01
    points = origin[:, :2] + origin.new_tensor([bounds[0, :, 0].mean(), 4.0])
    h = tri.geo.reward.nearest_height(points)
    torch.testing.assert_close(h, tri.geo.wm_map.query(points), atol=2e-5, rtol=0)
    assert h[1] > h[0] + 0.01
    for _ in range(5):
        pair.depth(unpack(pair.batch["state"][:, 0]))
    assert (pair.depth.stamps[:, 0] == 65).all()
    with pytest.raises(RuntimeError):
        tri.prepare(replay, batch, pair.depth)


def test_restart_preserves_tri_and_explicit_disable(monkeypatch):
    saved = {
        "round": 8500,
        "restart": True,
        "config": {"continuous_course": True, "tgi_cold": True},
        "run": {
            "from_scratch": True,
            "tgi_cold": True,
            "tri_pairs": 12,
            "tri_weight": 0.25,
        },
    }
    monkeypatch.setattr(torch, "load", lambda *a, **k: saved)
    cmd = ["--resume", "old.pt", "out"]
    _, args, _ = parse_training_args(cmd)
    assert (args.tri_weight, args.tri_pairs) == (0.25, 12)
    _, args, _ = parse_training_args(cmd + ["--tri-weight", "0", "--tri-pairs", "4"])
    assert (args.tri_weight, args.tri_pairs) == (0, 4)
    with pytest.raises(SystemExit):
        parse_training_args(["--tgi-cold", "out", "--cold-pilot"])


def test_pair_metrics_exclude_centers_and_post_failure_divergence():
    from research_a.online.tri import paired_metrics

    scan = torch.zeros(2, 4, 102)
    target = torch.zeros(2, 4, 29)
    alive = torch.ones(2, 4)
    scan[0, 0, 0] = 1
    scan[0, 1, 2] = 1
    scan[1, 0, 2] = 1
    target[1, 0] = 100
    target[0, 1] = 0.5
    alive[0, 2] = 0
    m = paired_metrics(list(zip(scan, target, alive, strict=True)))
    assert m["tri_patch_pairs"] == 1
    assert m["tri_target_rms_rad"] == pytest.approx(0.5 / np.sqrt(3))
