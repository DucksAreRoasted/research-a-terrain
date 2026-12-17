from types import SimpleNamespace

import pytest
import torch

from research_a.online.low_step import StepActor
from research_a.online.m9 import forecast_loss, mirror_preview, support_examples


def actor(m9=True):
    return StepActor(dict(course_fused_actor=True, tgi_feedback=True, tgi_recipe=True,
                          normalize=True, m9=m9))


def example():
    n = 4
    state = torch.zeros(100, n, 71)
    state[..., 3] = 1
    force = torch.zeros(100, n, 2, 3)
    for time, side in [(97, 0), (102, 0), (110, 1)]:
        force[time % 100:time % 100 + 3, :, side, 2] = 50
    data = dict(state=state, next_state=state, foot_force=force,
                episode=torch.zeros(100, n, dtype=torch.long),
                fallen=torch.zeros(100, n, dtype=torch.bool),
                m9_scan=torch.rand(100, n, 162))
    data["episode"][5:75, 1] = 1
    data["fallen"][4, 1] = True
    data["episode"][5:75, 2] = 1
    data["foot_force"][97:, 3, 1, 2] = 50
    batch = dict(start=torch.full((n,), 95), env=torch.arange(n),
                 history=torch.randn(n, 5, 96), history_mask=torch.ones(n, 5),
                 command=torch.randn(n, 1, 3))
    replay = SimpleNamespace(data=data, capacity=100, count=175, oldest=75)
    batch.update(support_examples(replay, batch))
    return batch


def test_ring_repeat_double_and_censoring():
    batch = example()
    t, mask = batch["m9_target"], batch["m9_mask"]
    assert t[0, :, 2].tolist() == [1, 1, 0]
    torch.testing.assert_close(t[0, :, 1]*80, torch.tensor([3., 8., 16.]))
    assert mask[1, 2].tolist() == [True, False, False, False]
    assert not mask[2, 2].any()
    assert not mask[3, 0, 2]


def test_shared_gradients_and_visibility():
    a, batch = actor(), example()
    scan = batch["m9_scan"]
    scan[:, 132:] = 1
    args = batch["history"], batch["history_mask"], batch["command"][:, 0]
    a.mean(*args, scan).square().mean().backward()
    assert a.preview_gate.weight.grad.abs().sum() > 0
    a.zero_grad()
    forecast_loss(a, batch).backward()
    assert a.preview_gate.weight.grad.abs().sum() > 0
    assert a.net[-1].weight.grad is None
    scan[:, 132:] = 0
    before = a.mean(*args, scan)
    scan[:, 102:132] += 1
    torch.testing.assert_close(before, a.mean(*args, scan))
    assert actor(False).mean(*args, scan[:, :102]).shape == (4, 29)
    assert torch.equal(mirror_preview(mirror_preview(scan[:, 102:])), scan[:, 102:])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Warp CUDA")
def test_six_terrains():
    from research_a.online.gpu_course_depth import GpuCourseDepth
    from research_a.online.terrain_course import TerrainCourse, course_specs

    atlas = TerrainCourse(course_specs("validation", [2]))
    n = len(atlas.origins)
    assert n == 6
    raw = torch.zeros(n, 71, device="cuda")
    raw[:, 3] = 1
    raw[:, :2] = torch.as_tensor(atlas.origins, device="cuda")[:, :2] + raw.new_tensor([.4, 4.])
    raw[:, 2] = .75
    tick = torch.zeros(n, dtype=torch.long, device="cuda")
    cmd = raw.new_zeros(n, 3)
    scans = []
    for enabled, layout in [(False, "legacy"), (True, "legacy"), (True, "reach32")]:
        sensor = GpuCourseDepth(atlas, n, torch.device("cuda:0"), replay_capacity=0,
                                query_layout="tgi", fpm_online=True, mark_unknown=True, m9=enabled, preview_layout=layout)
        scans.append(sensor.observe(raw, tick, tick, 0, command=cmd))
    torch.testing.assert_close(scans[0], scans[1][:, :102], rtol=0, atol=0)
    torch.testing.assert_close(scans[2][:, :102], scans[1][:, :102], rtol=0, atol=0)
    assert scans[2].shape == (6, 162) and scans[2].isfinite().all()
    assert scans[1].shape == (6, 162)
    assert scans[1].isfinite().all()
    assert (scans[1][:, 132:].sum(1) > 0).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA Graph")
def test_graph_refreshes_forecasts():
    a = actor().cuda()
    batch = {key: value.cuda() for key, value in example().items()}

    def compute():
        a.zero_grad(set_to_none=True)
        loss = forecast_loss(a, batch)
        loss.backward()
        return loss.detach(), a.preview_gate.weight.grad

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            compute()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        loss, grad = compute()
    graph.replay()
    before = loss.detach().clone()
    batch["m9_target"].add_(2.)
    graph.replay()
    assert loss != before
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        reference = forecast_loss(a, batch)
        torch.testing.assert_close(loss, reference)
        torch.testing.assert_close(grad, torch.autograd.grad(reference, a.preview_gate.weight)[0])


@pytest.mark.parametrize("horizon,profile", [(32,"reach32"),(48,"stride48")])
def test_launch_and_speed(tmp_path,horizon,profile):
    import json
    import os
    import subprocess
    from train_terrain_wm import parse_training_args
    from m9_speed import check, source_hash

    stub = tmp_path / "python"
    stub.write_text('#!/bin/bash\nif [[ "$1" == -u ]]; then printf "%s\\n" "$@"; fi\n')
    stub.chmod(0o755)
    for mode in (["train48", "bench48"] if horizon==48 else ["train","bench"]):
        cmd = ["bash", "scripts/online/run_m9.sh", mode, "out", "bench"]
        output = subprocess.check_output(cmd, text=True, env=dict(os.environ, PATH=f"{tmp_path}:/usr/bin:/bin"))
        _, opts, _ = parse_training_args(output.splitlines()[2:])
        assert opts.m9 and opts.from_scratch and not opts.resume
        assert opts.save_every == 1500 and opts.m9_version == 2
        assert opts.preview_layout == ("stride48" if mode.endswith("48") else "reach32")
        assert (opts.actor_horizon, opts.actor_batch) == ((48, 1280) if mode.endswith("48") else (32, 2048))
        assert opts.rounds == (80 if mode.startswith("bench") else 8500)
    (tmp_path / "config.json").write_text(json.dumps(dict(vars(opts), training_source_sha256=source_hash()), default=str))
    with pytest.raises(ValueError, match="preview_layout"):
        check(tmp_path,"reach32" if horizon==48 else "stride48")
    for duration in [0.79, 0.80, 0.81]:
        rows = [dict(round=i, actor_updates=i, wm_updates=i*8, time_s=i*duration, horizon=horizon,
                     gait_unlocked=True, checked_online_fpm=True, actor_hard_zone=dict(total=2048, selected=50),
                     wm_hard_zone=dict(total=16384, selected=400), fpm_active=True, overlapping=True) for i in range(40, 81)]
        (tmp_path / "metrics.jsonl").write_text("\n".join(map(json.dumps, rows)))
        if duration <= 0.80:
            check(tmp_path,profile)
        else:
            with pytest.raises(SystemExit):
                check(tmp_path,profile)
    rows[-1]["gait_unlocked"] = False
    (tmp_path / "metrics.jsonl").write_text("\n".join(map(json.dumps, rows)))
    with pytest.raises(ValueError, match="Hard replay"):
        check(tmp_path,profile)


def test_preview_horizon_layout():
    from audit_m9_preview import flatten_far
    from research_a.online.m9 import preview_grid

    old = preview_grid("cpu")
    expected = torch.cartesian_prod(torch.linspace(.35, 1.35, 6), torch.linspace(-.32, .32, 5))
    assert torch.equal(old, expected)
    new = preview_grid("cpu", "reach32").view(6, 5, 2)
    torch.testing.assert_close(new[:, 0, 0], torch.tensor([.15, .25, .35, .55, .85, 1.35]))
    torch.testing.assert_close(new[:, :, 1], -new[:, :, 1].flip(1))
    scan = torch.ones(2, 162)
    scan[:, 102:132] = torch.arange(30)
    flat = flatten_far(scan, first=4)
    assert torch.equal(flat[:, :122], scan[:, :122])
    assert (flat[:, 122:132] == 24.5).all()
    assert torch.equal(flat[:, 132:], scan[:, 132:])
    with pytest.raises(ValueError):
        preview_grid("cpu", "unknown")


def test_stride48_complementary_coordinates():
    from research_a.online.m9 import complementary_grid, preview_grid
    grid = preview_grid("cpu", "stride48")
    axis = torch.arange(-3, 4)
    patch = torch.cartesian_prod(axis * .10, axis * .05)
    centers = torch.tensor([[[.25, .13], [.04, -.13]]])
    fpm = centers[:, :, None] + patch
    out = complementary_grid(grid, fpm).view(1, 6, 5, 2)
    assert (out[:, 1:, :, 0] > out[:, :-1, :, 0]).all()
    assert out[0, 2, 3, 0] > .55
    reflected = fpm.view(1, 2, 7, 7, 2).flip((1, 3)) * torch.tensor([1., -1.])
    other = complementary_grid(grid, reflected.reshape_as(fpm)).view_as(out)
    torch.testing.assert_close(other, out.flip(2) * torch.tensor([1., -1.]))
