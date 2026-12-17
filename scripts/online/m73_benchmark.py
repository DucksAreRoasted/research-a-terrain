"""Measure the full 72-step auxiliary gradient, without optimization."""

import time
from types import SimpleNamespace

import torch
from m71_train import dataset, groups, sample, setup

from research_a.online.action_support import ActionSupport, sequence
from research_a.online.dynamics import new_model


def main():
    cp, _, _, geo, _ = setup(16000, "train")
    model = new_model("cuda", cp["config"])
    model.load_state_dict(cp["model"])
    data = dataset(16000, "train")
    n = len(data["active"])
    replay = SimpleNamespace(
        capacity=n,
        count=n,
        generation=torch.arange(n, device="cuda"),
        data={**data, "episode": (~data["active"]).long()},
    )
    ix = groups(data)[0][10000:10128]
    b = sample(data, ix)
    b["start"], b["env"] = ix.unbind(1)
    b["step"] = b["start"][:, None]
    seq = sequence(replay, b)
    ref = ActionSupport(model, geo)
    expected = ref.compute(seq)
    for method in [ref, ActionSupport(model, geo, compile_block=True)]:
        actual = method.compute(seq)
        err = torch.linalg.vector_norm(
            torch.stack(
                [(a - b).norm() for a, b in zip(method.total, ref.total, strict=True)]
            )
        ) / torch.linalg.vector_norm(torch.stack([b.norm() for b in ref.total]))
        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(15):
            method.compute(sequence(replay, b))
        torch.cuda.synchronize()
        print(
            "ms",
            1000 * (time.perf_counter() - start) / 15,
            "loss",
            float(expected),
            float(actual),
            "gradient_relative_error",
            float(err),
            flush=True,
        )


if __name__ == "__main__":
    main()
