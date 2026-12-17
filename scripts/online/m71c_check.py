"""No optimizer steps. Check online auxiliary losses against frozen M7.1 data."""

import json
import time
from types import SimpleNamespace

import torch
from m71_train import dataset, groups, sample, setup

from research_a.online.contact_objective import replay_prefix, support_events
from research_a.online.dynamics import new_model, objective, training_losses


def benchmark(step=17000):
    cp, _, _, geo, _s = setup(step, "train")
    model = new_model("cuda", cp["config"])
    model.load_state_dict(cp["model"])
    data = dataset(step, "train")
    pool = groups(data)
    replay = SimpleNamespace(capacity=len(data["active"]), data=data)

    def get(index):
        b = sample(data, index)
        b["start"], b["env"] = index.unbind(1)
        b["step"] = b["start"][:, None]
        b["load_prefix"] = replay_prefix(replay, b)
        return b

    allb = get(pool[0])
    strike, change = support_events(allb["load_prefix"], allb["foot_force"][..., 2])
    assert torch.equal(strike, allb["strike"])
    stats = {
        "eligible": len(pool[0]),
        "transfer_windows": int(change.any((1, 2)).sum()),
    }
    del allb
    gen = torch.Generator(device="cuda").manual_seed(71)
    indices = torch.cat(
        [
            p[torch.randint(len(p), (8, 128), generator=gen, device="cuda")]
            for p in pool
        ],
        1,
    )
    batch = get(indices[0])
    expected = objective(
        model,
        geo,
        batch,
        error_target="successor",
        contact_joint=True,
        contact_variant="relative",
    )[0]
    torch.testing.assert_close(
        expected,
        training_losses(model, geo, batch, error_target="successor", motion="relative")[
            0
        ],
    )
    del expected
    batches = [get(index) for index in indices]
    for mode in ["off", "relative", "transfer"]:

        def compute(mode=mode):
            model.zero_grad(set_to_none=True)
            loss = training_losses(
                model, geo, batch, error_target="successor", motion=mode
            )[0]
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            return torch.stack([loss.detach(), norm])

        for _ in range(3):
            ref = compute()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            val = compute()
        graph.replay()
        torch.testing.assert_close(ref, val)
        times = []
        for _ in range(9):
            torch.cuda.synchronize()
            start = time.perf_counter()
            for other in batches:
                for key in (
                    "state",
                    "previous",
                    "target",
                    "foot_force",
                    "next_contact",
                ):
                    batch[key].copy_(other[key])
                if mode != "off":
                    batch["load_prefix"].copy_(replay_prefix(replay, other))
                graph.replay()
            torch.cuda.synchronize()
            times.append((time.perf_counter() - start) * 1000)
        assert torch.isfinite(val).all()
        stats[mode] = sorted(times[2:])[3]
    for key, v in model.state_dict().items():
        torch.testing.assert_close(v.cpu(), cp["model"][key], atol=0, rtol=0)
    print(json.dumps(stats), flush=True)


if __name__ == "__main__":
    with torch.cuda.stream(torch.cuda.Stream()):
        benchmark()
