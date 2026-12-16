"""GPU parity checks using the pre-optimization M9 source as oracle."""
import copy
import importlib.util
from pathlib import Path
import subprocess
import sys

import pytest
import torch
from torch import nn

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def test_critic_replay():
    from research_a.online.critic_graph import CriticGraph
    torch.manual_seed(109)
    base = nn.Sequential(nn.Linear(16, 32), nn.ELU(), nn.Linear(32, 1)).cuda()
    fast = copy.deepcopy(base)
    opt, replay_opt = (torch.optim.Adam(model.parameters()) for model in (base, fast))
    graph = None
    for _ in range(2):
        x, y = torch.randn(256, 16, device="cuda"), torch.randn(256, device="cuda")
        rng = torch.cuda.get_rng_state()
        for _ in range(5):
            for idx in torch.randperm(len(y), device="cuda").chunk(4):
                opt.zero_grad(set_to_none=True)
                loss = (base(x[idx]).squeeze(-1) - y[idx]).square().mean()
                loss.backward()
                nn.utils.clip_grad_norm_(base.parameters(), 1., error_if_nonfinite=True)
                opt.step()
        torch.cuda.set_rng_state(rng)
        graph = graph or CriticGraph(x, y)
        actual = graph.update(fast, replay_opt, x, y, 5)
        torch.testing.assert_close(loss, actual, atol=0, rtol=0)
        torch.testing.assert_close(base.state_dict(), fast.state_dict(), atol=0, rtol=0)


def test_noisy_history(tmp_path, monkeypatch):
    from research_a.online.gpu_course_depth import GpuCourseDepth
    from research_a.online.terrain_course import TerrainCourse, course_specs

    root = Path(__file__).resolve().parents[1]
    path = tmp_path / "reference_gpu_depth.py"
    path.write_bytes(subprocess.check_output(
        ["git", "show", "be2a8f9:src/research_a/perception/gpu_depth.py"], cwd=root))
    spec = importlib.util.spec_from_file_location(path.stem, path)
    old = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, path.stem, old)
    spec.loader.exec_module(old)
    torch.manual_seed(109)
    atlas = TerrainCourse(course_specs("validation", [2]))
    n = len(atlas.origins) * 16
    device = torch.device("cuda:0")
    kwargs = dict(query_layout="tgi", fpm_online=True, mark_unknown=True, m9=True, forward_stride=2)
    base = GpuCourseDepth(atlas, n, device, cache_frames=24, **kwargs)
    base.surfaces = old.GpuDepthSurfaces(atlas, base.live_slots, device)
    fast = GpuCourseDepth(atlas, n, device, cache_frames=56, **kwargs)
    fast.predictor.load_state_dict(base.predictor.state_dict())
    for sensor in (base, fast):
        sensor.enable_noise(n, 109)
        sensor.fpm_active.fill_(True)
    raw = torch.zeros(n, 71, device=device)
    origin = torch.as_tensor(atlas.origins, device=device)[:, :2].repeat_interleave(16, 0)
    raw[:, :2] = origin + raw.new_tensor([.4, 4.])
    raw[:, 0] += torch.arange(n, device=device) % 16 * .3
    raw[:, 2] = .78
    raw[:, 3] = 1
    episodes = torch.zeros(n, dtype=torch.long, device=device)
    cmd = raw.new_tensor([.45, 0, 0]).repeat(n, 1)
    for t in range(160):
        raw[:, 0] += .009
        raw[:, 7:36].normal_(std=.05)
        step = episodes + t
        scans = [s.observe(raw, step, episodes, t, command=cmd) for s in (base, fast)]
        torch.testing.assert_close(*scans, atol=0, rtol=0)
