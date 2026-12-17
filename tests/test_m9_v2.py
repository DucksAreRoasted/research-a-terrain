"""Contracts of the versioned M9 path. Legacy checkpoints have no version field."""

import pytest
import torch
from train_terrain_wm import likelihood_ratio, trusted_indices, trusted_prefix

from research_a.models.rollout import expmap, heading
from research_a.online.footholds import future_footholds
from research_a.online.low_step import StepActor
from research_a.online.m9 import (
    forecast_loss,
    mirror_preview,
    preview_grid,
    rollout_command,
    smooth_grid,
    support_prediction,
)
from research_a.online.policy import flat_returns


def make_actor(**options):
    return StepActor(
        dict(
            course_fused_actor=True,
            tgi_feedback=True,
            tgi_recipe=True,
            normalize=True,
            m9=True,
            **options,
        )
    )


def test_yaw_labels_invert_at_nonzero_pitch_roll_and_step_height():
    rotations = expmap(torch.tensor([0.26, -0.21, 0.87])).expand(3, 1, 3, 3)
    pelvis = torch.tensor([0.4, 0.2, 0.83]).expand(3, 1, 3)
    feet = torch.tensor([[0.8, 0.21, 0.03], [0.9, 0.15, 0.16]]).expand(3, 1, 2, 3)
    contact = torch.zeros(3, 1, 2, dtype=torch.bool)
    contact[2] = True
    inputs = contact, torch.zeros(3, 1, dtype=torch.bool), pelvis, rotations, feet
    legacy, _ = future_footholds(*inputs)
    label, valid = future_footholds(*inputs, horizontal=True)
    assert valid[0].all() and not torch.allclose(label[0], legacy[0])
    reconstructed = (
        pelvis[0, :, None, :2] + label[0] @ heading(rotations[0])[:, :2, :2].mT
    )
    torch.testing.assert_close(reconstructed, feet[0, :, :, :2])


def test_smooth_layout_symmetric_and_continuous():
    grid = preview_grid("cpu", "stride48")
    centers = torch.tensor(
        [[[0.28, 0.2249], [-0.18, -0.10]], [[0.28, 0.2251], [-0.18, -0.10]]]
    )
    out = smooth_grid(grid, centers, 2).view(2, 6, 5, 2)
    assert (out[0] - out[1]).abs().max() < 0.001
    assert (out[:, 1:, :, 0] > out[:, :-1, :, 0]).all()
    reflected = centers.flip(1) * torch.tensor([1.0, -1.0])
    torch.testing.assert_close(
        smooth_grid(grid, reflected, 2).view_as(out),
        out.flip(2) * torch.tensor([1.0, -1.0]),
    )
    torch.testing.assert_close(
        out[:, [0, 4, 5]], grid.view(6, 5, 2)[[0, 4, 5]].expand(2, -1, -1, -1)
    )
    scan = torch.randn(2, 75)
    torch.testing.assert_close(mirror_preview(mirror_preview(scan)), scan)


def test_auxiliary_head_is_ordered_masked_and_separate():
    old, actor = make_actor(), make_actor(m9_version=2)
    hidden = torch.randn(16, 128)
    assert old.scan_width == 162 and actor.scan_width == 177
    torch.testing.assert_close(
        support_prediction(old, hidden).flatten(1), hidden[:, :12]
    )
    pred = support_prediction(actor, hidden)
    ticks = pred[:, :, 1] * 80
    assert (ticks.diff(dim=1) > 0).all() and (ticks > 0).all() and (ticks <= 78).all()
    scan = torch.randn(16, 177)
    scan[:, 132:162] = 1
    batch = dict(
        history=torch.randn(16, 5, 96),
        history_mask=None,
        command=torch.randn(16, 1, 3),
        m9_scan=scan,
        m9_target=torch.rand(16, 3, 4),
        m9_mask=torch.ones(16, 3, 4, dtype=torch.bool),
    )
    forecast_loss(actor, batch).backward()
    assert (
        actor.support_head.weight.grad.norm() > 0 and actor.net[-1].weight.grad is None
    )
    assert actor.preview_gate.weight.grad.norm() > 0
    batch["m9_mask"].fill_(False)
    assert forecast_loss(actor, batch) == 0
    args = batch["history"], None, batch["command"][:, 0], scan
    before = actor.mean(*args)
    with torch.no_grad():
        actor.support_head.weight.add_(1)
    torch.testing.assert_close(before, actor.mean(*args))


def test_route_updates_but_keeps_exploration_and_stand():
    new = torch.tensor([[0.45, -0.03, 0.1]]).expand(3, 3)
    old = torch.tensor([[0.45, 0.02, 0.0], [0.0, 0.0, 0.0], [-0.25, 0.13, 0.0]])
    out = rollout_command(new, old, torch.tensor([False, False, True]))
    torch.testing.assert_close(
        out, torch.tensor([[0.45, -0.03, 0.1], [0.0, 0.0, 0.0], [-0.25, 0.13, 0.1]])
    )


def test_td_and_ratio_exclude_the_same_delayed_tail():
    horizon = 48
    events = [torch.zeros(2, dtype=torch.bool) for _ in range(horizon)]
    events[1][0] = True
    valid = trusted_prefix(events, 5)
    assert valid.sum(0).tolist() == [7, 48]
    ids = trusted_indices(valid)
    assert valid.flatten()[ids].all()
    alive = [torch.ones(2)] * horizon
    values = [torch.zeros(2)] * (horizon + 1)
    values[7] = torch.tensor([0.3, 0.0])
    rewards = [torch.ones(2) for _ in range(horizon)]

    def probe():
        ret, labels = flat_returns(
            rewards, alive, values, events, event_delay=5, truncate_td=True
        )
        lp = torch.randn_like(labels, requires_grad=True)
        loss = likelihood_ratio(lp.unbind(), labels, values, alive, valid)
        return ret, labels[valid], torch.autograd.grad(loss, lp)[0]

    ref = probe()
    rewards[-1][0] = 1e5
    actual = probe()
    for a, b in zip(ref, actual):
        torch.testing.assert_close(a, b)
    assert actual[-1][7:, 0].abs().sum() == 0
    assert actual[-1][-1, 1] != 0
    rewards[6][0] += 1
    assert probe()[0][0] > actual[0][0]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("layout", ["stride48", "stride_fixed", "reach32"])
def test_v2_depth_matches_published_offsets_on_six_terrains(layout):
    from research_a.online.gpu_course_depth import GpuCourseDepth
    from research_a.online.terrain_course import TerrainCourse, course_specs

    atlas = TerrainCourse(course_specs("validation", [2]))
    n = len(atlas.origins)
    sensor = GpuCourseDepth(
        atlas,
        n,
        torch.device("cuda:0"),
        replay_capacity=0,
        m9=True,
        query_layout="tgi",
        forward_stride=2,
        mark_unknown=True,
        fpm_online=True,
        preview_layout=layout,
        m9_version=2,
    )
    raw = torch.zeros(n, 71, device="cuda")
    raw[:, 3] = 1
    raw[:, :2] = torch.as_tensor(atlas.origins, device="cuda")[:, :2] + raw.new_tensor(
        [0.4, 4.0]
    )
    raw[:, 2] = 0.75
    tick = torch.zeros(n, dtype=torch.long, device="cuda")
    info = {}
    scan = sensor.observe(raw, tick, tick, 0, command=raw.new_zeros(n, 3), details=info)
    assert scan.shape == (6, 177) and scan.isfinite().all()
    recovered = sensor.preview[5:20, 0] + scan[:, 162:] * 0.27
    torch.testing.assert_close(
        info["preview_xy"][:, 5:20, 0], raw[:, 0:1] - 0.0039635 + recovered
    )
    if layout == "stride48":
        assert scan[:, 162:].max() > 0
    else:
        assert scan[:, 162:].abs().max() == 0


def test_preview_intervention_only_changes_novel_visible_cells_during_window():
    from audit_m9_preview import PreviewWindow, finite_summary

    window = PreviewWindow(1, 4, 2, True)
    scan = torch.zeros(1, 177)
    scan[:, 132:162] = 1
    scan[:, 107:111] = torch.tensor([0.2, 0.8, 0.3, 0.15])
    scan[:, 138] = 0
    scan[:, 162:] = 0.7
    local_xy = torch.ones(1, 98, 2)
    local_xy[:, 0] = 0
    info = dict(xy=local_xy, z=torch.ones(1, 98), preview_xy=torch.zeros(1, 30, 2))
    info["preview_xy"][:, 5:9] = 0.4
    info["preview_xy"][:, 8] = 0
    args = scan, info, torch.zeros(1, 71), torch.zeros(1, 96), torch.zeros(1, 3)
    live = torch.ones(1, dtype=torch.bool)
    for tick, x in enumerate([0.3, 0.7, 0.8, 0.9, 1.0]):
        out = window.apply(tick, *args, torch.tensor([x]), live)
        expect = scan.clone()
        if tick in (1, 2):
            expect[:, [107, 109]] = 0.25
        torch.testing.assert_close(out, expect)
    assert window.changed.tolist() == [2] and window.start.tolist() == [1]
    assert finite_summary({"empty": [float("nan")]}) == {"empty": [None]}


def test_m9_checkpoint_interval_and_best(tmp_path):
    from research_a.online.transfer import save_round

    snapshot = {
        name: {}
        for name in (
            "config",
            "run",
            "progress",
            "model",
            "actor",
            "ema",
            "critic",
            "fpm",
            "fpm_round",
            "fpm_active",
        )
    }
    for step in [500, 1500, 2000, 3000, 3100]:
        save_round(
            tmp_path,
            dict(snapshot, round=step),
            tiered=True,
            best=step in [500, 2000],
            interval=1500,
            final=step == 3100,
        )
    for stem in ["models", "weights"]:
        assert {p.name for p in tmp_path.glob(stem + "_*.pt")} == {
            f"{stem}_{i}.pt" for i in (1500, 3000, 3100)
        }
    assert torch.load(tmp_path / "best.pt", weights_only=True)["round"] == 2000
    assert torch.load(tmp_path / "latest.pt", weights_only=True)["round"] == 3100


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_captured_cutoff_follows_new_contacts_and_excludes_tail():
    events = torch.zeros(48, 4, dtype=torch.bool, device="cuda")
    rewards = torch.ones(48, 4, device="cuda")
    survival = torch.ones_like(rewards)
    values = torch.zeros(49, 4, device="cuda")
    log_probs = torch.randn_like(rewards, requires_grad=True)

    def compute():
        mask = trusted_prefix(events.unbind(), 5)
        indices = trusted_indices(mask)
        ret, labels = flat_returns(
            rewards, survival, values, events, event_delay=5, truncate_td=True
        )
        ratio = likelihood_ratio(
            log_probs.unbind(), labels, values.unbind(), survival.unbind(), mask
        )
        (grad,) = torch.autograd.grad(ratio, log_probs)
        return ret, labels[0], grad, mask, indices

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            compute()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        out = compute()
    for tick in (0, 17, 44):
        events.zero_()
        events[tick, 1] = True
        graph.replay()
        eager = compute()
        for a, b in zip(out[:4], eager[:4]):
            torch.testing.assert_close(a, b)
        assert out[3].flatten()[out[4]].all()
        assert out[3][:, 1].sum() == min(48, tick + 6)
        assert out[2][tick + 6 :, 1].abs().sum() == 0
