import json
from types import SimpleNamespace

import pytest
import torch

from research_a.online.btp_warm import read_weights, restore_course, restore_networks


def test_btp_restores_distinct_actor_and_ema_and_course():
    def net():
        return torch.nn.Linear(1, 1)

    policy = SimpleNamespace(actor=net(), ema=net(), critic=net())
    depth = SimpleNamespace(predictor=net(), btp=net())
    state = {name: net().state_dict() for name in ("actor", "ema", "critic", "btp", "model", "fpm")}
    state["actor"]["bias"].fill_(1)
    state["ema"]["bias"].fill_(2)
    restore_networks(state, net(), policy, depth)
    assert policy.actor.bias.item() == 1 and policy.ema.bias.item() == 2
    c = SimpleNamespace(current=torch.zeros(2, dtype=torch.long), tiles=torch.empty(2, 21, 1))
    seen = []
    env = SimpleNamespace(curriculum=c, reset=lambda: seen.append(c.current.tolist()))
    restore_course(env, {"course_levels": [1, 3], "gait_unlocked": True})
    assert seen == [[1, 3]] and c.unlocked and c.partial_totals


def test_btp_selects_matching_metrics_and_rejects_wrong_geometry(tmp_path):
    run = dict.fromkeys(("envs seed replay_geometry actor_batch batch wm_updates actor_horizon "
                         "critic_epochs fpm_batch fpm_steps box_layout sensor_noise support_replay "
                         "wm_lr actor_lr critic_lr actor_history replay_history depth_cache_frames amp").split(), 1)
    run.update(rounds=8500, fpm_bootstrap=1500, wm_updates=8)
    path = tmp_path / "weights_3000.pt"
    torch.save(dict(run=run, config=dict(btp=True), weights_only=True, round=3000,
                    fpm_active=True, fpm_round=3000), path)
    metrics = tmp_path / "metrics.jsonl"
    metrics.write_text("".join(json.dumps(dict(round=i, wm_updates=i*8, fpm_active=True))+"\n"
                               for i in [2999, 3000, 3001]))
    assert read_weights(path, run)[1]["wm_updates"] == 24000
    with pytest.raises(ValueError, match="replay_geometry"):
        read_weights(path, dict(run, replay_geometry=2))
    metrics.write_text("")
    with pytest.raises(ValueError, match="No metrics"):
        read_weights(path, run)
