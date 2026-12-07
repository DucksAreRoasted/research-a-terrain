"""Encode complete 20 ms transitions and verify cross-split exclusion flags."""

import json

import numpy as np

from experiments.world_model.audit_overlap import fingerprints
from research_a.models.world_model import WorldModelIO
from research_a.replay.buffer import ReplayBuffer
from scripts.collect_world_model import ROOT, SPLITS, digest

DEST = ROOT / "one_step"


def main():
    DEST.mkdir(exist_ok=True)
    io = WorldModelIO()
    report = json.loads((ROOT / "audit.json").read_text())
    train_keys = set()
    for split in SPLITS:
        directory = ROOT / split
        if digest(directory / "buffer.npz") != report[split]["buffer_sha256"]:
            raise ValueError("Buffer mismatch")
        buf = ReplayBuffer.load(directory / "buffer.npz")
        rows = []
        with np.load(directory / "quality_masks.npz") as masks:
            for ep, r in zip(buf.episodes, report[split]["records"], strict=True):
                tid = ep.terrain_id
                assert r["id"] == tid
                n = len(ep)
                items = [ep.get(i) for i in range(n)]
                x, y = io.encode_batch(
                    {k: np.stack([a[k] for a in items]) for k in items[0]}
                )
                ids = fingerprints(x, y)
                shared = masks[tid + "_shared_train"]
                if split == "train":
                    train_keys.update(ids)
                    assert not shared.any()
                else:
                    np.testing.assert_array_equal(
                        shared, [k in train_keys for k in ids]
                    )
                rows.append(
                    {
                        "x": x.astype("f"),
                        "y": y.astype("f"),
                        "state": ep.state[:n],
                        "next_state": ep.state[1 : n + 1],
                        "contact": ep.contact[:n],
                        "step": np.arange(n),
                        "terrain": np.repeat(tid, n),
                        "kind": np.repeat(r["kind"], n),
                        "shared": shared,
                        "zone": masks[tid + "_obstacle"],
                    }
                )
        data = {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}
        np.savez(DEST / f"{split}.npz", **data)
        print(
            split, len(data["x"]), data["shared"].sum(), data["zone"].sum(), flush=True
        )


if __name__ == "__main__":
    main()
