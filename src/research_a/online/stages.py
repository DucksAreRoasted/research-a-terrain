"""Cumulative flat-ground experiments; absence of a stage preserves old checkpoints."""


STAGES = ("E1", "E2", "E3", "E4", "E5", "E6")


def stage_config(stage):
    if stage not in STAGES:
        raise ValueError(stage)
    tgi = stage != "E1"
    config = {
        "stage": stage,
        "linear_actions": True,
        "normalize": True,
        "tgi_pose": tgi,
        "tgi_optim": tgi,
        "action_noise": 0.1 if tgi else 0.08,
        "imag_noise": 0.2 if tgi else 0.08,
        "force_head": stage in ("E3", "E4", "E5", "E6"),
        "impact": stage in ("E4", "E5", "E6"),
        "wm_per_round": 8,
        "critic_epochs": 5,
        "reward": "tgi_flat_v1",
        "policy_horizon": 32,
        "steps": 2.5 if tgi else 5,
        "warmup_steps": 64 if tgi else 0,
    }
    if stage in ("E5", "E6"):
        config.update(imagined_critic=True, contact_impulse=stage == "E6")
    return config
