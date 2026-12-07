"""Lock a candidate and a held-out evaluation protocol before any test rollouts."""

import hashlib
import json
import shutil

from research_a.terrains.library import config_from_id, generate_patch
from scripts.collect_world_model import ROOT, digest

OUT = ROOT / "selective_stability"
SEEDS = (108, 109, 110, 111, 112)
SHA = "575a8fc2f5d0b5079f405399b029dec7b1941f84c85b7243a30b587b89e5bd8f"


def freeze():
    source = ROOT / "actor_h8_selective"
    dest = OUT / "108"
    dest.mkdir(exist_ok=True, parents=True)
    log = json.loads((source / "training.json").read_text())
    assert digest(source / "best.pt") == log["sha256"] == SHA
    for name in ["best.pt", "training.json", "validation.npz"]:
        if not (dest / name).exists():
            shutil.copyfile(source / name, dest / name)
            (dest / name).chmod(0o444)
        assert digest(source / name) == digest(dest / name)
    patches = json.loads((ROOT.parent / "terrain_library/manifest.json").read_text())[
        "patches"
    ]
    assert len(patches) == len(set(p["sha256_geometry"] for p in patches)) == 420
    selected = {}
    for p in patches:
        if p["split"] != "test" or p["row"] == 9:
            continue
        cfg = config_from_id(p["id"])
        parts, _ = generate_patch(cfg)
        sha = hashlib.sha256(
            b"".join(g.top.astype("<f8").tobytes() for g in parts)
        ).hexdigest()
        assert sha == p["sha256_geometry"]
        selected[p["id"]] = sha
    assert len(selected) == 114
    plan = dict(
        candidate=SHA,
        seeds=SEEDS,
        world=log["world"],
        policy=log["policy"],
        excluded="test_r09 (prior perception/FPM experiments)",
        tiles=selected,
        primary="paired actor minus masked, x and pass rate separately",
        secondary="actor minus base; exclude 108 sensitivity",
        stability="positive mean in at least 4/5 seeds and positive 95% lower bound for joint seed and stratified tile bootstrap, including sensitivity excluding seed 108",
        resamples=10000,
        seed=712,
    )
    path = OUT / "protocol.json"
    content = json.dumps(plan, indent=2, sort_keys=True) + "\n"
    if not path.exists():
        path.write_text(content)
        path.chmod(0o444)
    assert path.read_text() == content
    print(SHA, len(selected))


if __name__ == "__main__":
    freeze()
