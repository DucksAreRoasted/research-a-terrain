"""Paired flat transfer audit. Hold the terrain input at its normalized mean."""

import argparse
import copy
import hashlib
import json
from pathlib import Path

import torch

from evaluate_flat import evaluate
from research_a.online.collector import Collector
from research_a.online.env import FlatG1
from research_a.online.low_step import StepActor
from research_a.online.transfer import migrate_e6


class FlatInput:
    def __init__(self, actor):
        self.actor = actor

    def mean(self, history, mask, command):
        terrain = self.actor.extra_norm.mean.expand(len(history), -1)
        return self.actor.mean(history, mask, command, terrain)


class FlatCourse:
    @staticmethod
    def command(s):
        return s[0].new_tensor([.45, 0., 0.]).expand(len(s[0]), -1)

    @staticmethod
    def actor_features(s):
        return s[0].new_zeros(len(s[0]), 102)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--joint", type=Path, nargs="*", default=[])
    p.add_argument("--seeds", type=int, nargs="+", default=[2741, 2742])
    args = p.parse_args()
    base = torch.load(args.base, map_location="cpu", weights_only=True)
    cfg = dict(base["config"], tgi_recipe=True, tgi_feedback=True, course_fused_actor=True)
    probes = {}
    for keep in (False, True):
        name = "history" if keep else "fold"
        actor = StepActor(dict(cfg, keep_history=keep))
        actor.load_state_dict(migrate_e6(base["policy"]["ema"], actor))
        actor = actor.cuda()
        probes[name] = lambda _, a=actor: FlatInput(a)
        calibrated = copy.deepcopy(actor)
        env = FlatG1(128, foot_sensors=True, config=cfg)
        Collector(env, calibrated, seed=109, course=FlatCourse()).collect(64)
        probes[name + "_64"] = lambda _, a=calibrated: FlatInput(a)
        del env
    for path in args.joint:
        ck = torch.load(path, map_location="cpu", weights_only=True)
        for key in ("actor", "ema"):
            actor = StepActor(ck["config"])
            actor.load_state_dict(ck[key])
            name = f"{path.parent.name}_{key}"
            probes[name] = lambda _, a=actor.cuda(): FlatInput(a)
    report = dict(inputs={str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in [args.base, *args.joint]}, batches={})
    for seed in args.seeds:
        rows = list(evaluate(base, probes=probes, seed=seed, steps_limit=1000, speeds=(.45,)))
        report["batches"][seed] = rows[2:]
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
