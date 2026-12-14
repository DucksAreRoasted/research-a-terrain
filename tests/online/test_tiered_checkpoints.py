import json

import pytest
import torch

from research_a.online.transfer import full_milestone, save_round
from scripts.online.summarize_transfer import summarize
from scripts.online.train_terrain_wm import parse_training_args


def snapshot(i):
    state = {"net": torch.tensor([i])}
    return dict(round=i, config={}, run={}, progress={}, model=state, actor=state,
                ema=state, critic=state, fpm=state, fpm_active=True, fpm_round=i,
                restart={"replay": torch.zeros(5000)}, actor_optimizers=[1])


def test_absolute_milestones():
    assert [i for i in range(1, 20001) if full_milestone(i)] == [
        5000, 10000, 15000, 20000
    ]
    assert [i for i in range(1, 20001) if full_milestone(i, legacy=True)] == [
        2000, 3000, 4000, 6000, 8000, 10000, 15000, 20000
    ]


def test_rolling_aliases_and_exit(tmp_path):
    def read(name):
        return torch.load(tmp_path / name, weights_only=True)

    for i in (500, 1000, 1500, 2000, 2500):
        save_round(tmp_path, snapshot(i), best=i == 1000, tiered=True)
        assert read("latest.pt")["round"] == i
        assert read("latest.pt")["restart"]
        lite = read(f"weights_{i}.pt")
        assert lite["weights_only"] and not ({"restart", "actor_optimizers"} & lite.keys())
        for key in ("actor", "ema", "model", "critic", "fpm"):
            assert lite[key]["net"].item() == i
    assert read("best.pt")["round"] == 1000 and read("best.pt")["restart"]
    assert not list(tmp_path.glob("models_*.pt"))
    assert read("previous.pt")["round"] == 2000 and read("previous.pt")["restart"]
    with pytest.raises(SystemExit):
        parse_training_args(["--resume", str(tmp_path / "weights_500.pt"), "out"])
    save_round(tmp_path, snapshot(2513), tiered=True, final=True, best=True)
    for alias in ("latest.pt", "best.pt"):
        assert (tmp_path / alias).samefile(tmp_path / "models_2513.pt")
    assert read("previous.pt")["round"] == 2500


def test_milestone_survives_rotation(tmp_path):
    for i in (4500, 5000, 5500, 6000):
        save_round(tmp_path, snapshot(i), best=i == 4500, tiered=True)
    for name, step in (("best", 4500), ("models_5000", 5000), ("previous", 5500), ("latest", 6000)):
        cp = torch.load(tmp_path / f"{name}.pt", weights_only=True)
        assert cp["round"] == step and cp["restart"]


def test_legacy(tmp_path):
    save_round(tmp_path, snapshot(500), best=True)
    assert (tmp_path / "models_500.pt").samefile(tmp_path / "best.pt")
    assert not list(tmp_path.glob("weights*"))


def test_resume_summary(tmp_path):
    cfg = dict(first_round=5001, save_every=500, eval_every=500, tiered_checkpoints=True,
               checkpoint_policy="5000-last-two")
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    (tmp_path / "metrics.jsonl").write_text("".join(
        json.dumps(dict(round=i, transitions=i, actor_updates=i)) + "\n"
        for i in range(5001, 6001)))
    for i in (5500, 6000):
        save_round(tmp_path, snapshot(i), best=i == 5500, tiered=True, final=i == 6000)
        (tmp_path / f"eval_{i}.json").write_text(json.dumps(
            dict(outcomes=[], progress=dict(new_best=i == 5500, score=[1]))))
    report = summarize(tmp_path)
    assert report["best"] == 5500 and set(report["snapshots"]) == {5500, 6000}
