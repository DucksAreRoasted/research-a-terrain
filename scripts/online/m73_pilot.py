"""Paired local frozen-actor pilot on archived MuJoCo controls."""

import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

import torch
from m71_train import dataset, groups, sample, setup

from research_a.models.rollout import unpack
from research_a.online.action_support import ActionSupport, rollout_block, sequence
from research_a.online.contact_objective import replay_prefix
from research_a.online.dynamics import new_model, training_losses

OUT = Path("results/btp/m73")


def run(cp, geo, data, indices, enabled, *, feedback=None, output=None):
    output = OUT if output is None else output
    model = new_model("cuda", cp["config"])
    model.load_state_dict(cp["model"])
    opt = torch.optim.AdamW(model.parameters(), lr=1e-5, weight_decay=0.0, fused=True)
    n = len(data["active"])
    replay = SimpleNamespace(
        capacity=n,
        count=n,
        generation=torch.arange(n, device="cuda"),
        data={**data, "episode": (~data["active"]).long()},
    )

    def get(ix):
        b = sample(data, ix)
        b["start"], b["env"] = ix.unbind(1)
        b["step"] = b["start"][:, None]
        b["load_prefix"] = replay_prefix(replay, b)
        return b

    index = indices[0].clone()

    def main():
        opt.zero_grad(set_to_none=True)
        loss = training_losses(
            model, geo, get(index), error_target="successor", motion="transfer"
        )[0]
        loss.backward()
        return loss.detach()

    for _ in range(2):
        main()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        loss = main()
    aux = ActionSupport(model, geo)
    if feedback is not None:
        from research_a.online.feedback_support import FeedbackSupport

        actor, joints, cmd, scans = feedback
        aux = FeedbackSupport(model, geo, actor, joints)

        def closed(ix):
            b = get(ix)
            t, j = ix.unbind(1)
            ticks = t[:, None] + torch.arange(8, device=t.device)
            b["command"] = cmd[ticks, j[:, None]]
            b["feedback_scan"] = scans[ticks, j[:, None]]
            return b

        b = closed(index)
        seq = sequence(replay, b)
        _, measured = aux.compute_feedback(seq, b)
        ref = FeedbackSupport(model, geo, actor, joints, graph=False)
        _, expected = ref.compute_feedback(seq, b)
        torch.testing.assert_close(measured, expected)
        torch.testing.assert_close(aux.total, ref.total, atol=1e-5, rtol=1e-4)
        print("feedback terms", measured.tolist())
        del ref
    elif enabled:
        seq = sequence(replay, get(index))
        with torch.no_grad():
            a = seq[2][:8].clone()
            altered = a.clone()
            altered[:, 12:, 0] += 0.08
            s = unpack(seq[0][:8])
            z = [rollout_block(model, geo, s, seq[1][:8], x)[1] for x in (a, altered)]
            diff = (z[1] - z[0]).abs()
            assert diff[:, :12].max() == 0 and diff[:, 12:].max() > 0
            print(
                "counterfactual max N",
                float(diff[:, :12].max()),
                float(diff[:, 12:].max()),
            )
        ref = ActionSupport(model, geo, graph=False)
        expected = ref.compute(seq)
        result = aux.compute(seq)
        torch.testing.assert_close(result, expected, rtol=0.001, atol=1e-5)
        err = torch.linalg.vector_norm(
            torch.stack(
                [(a - b).norm() for a, b in zip(aux.total, ref.total, strict=True)]
            )
        ) / torch.linalg.vector_norm(torch.stack([b.norm() for b in ref.total]))
        print("graph", float(result), float(err))
        assert err < 0.005
        del ref
    torch.cuda.synchronize()
    start = time.perf_counter()
    logs = []
    feedback_log = []
    for i, ix in enumerate(indices):
        index.copy_(ix)
        graph.replay()
        if enabled and i % 4 == 3:
            seq = sequence(replay, get(ix))
            if feedback is None:
                extra = aux.compute(seq)
            else:
                extra, terms = aux.compute_feedback(seq, closed(ix))
                feedback_log.append(terms)
            gain = aux.merge()
            logs.append(torch.stack([extra, gain, seq[-1]]))
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
    torch.cuda.synchronize()
    stats = {
        "ms": 1000 * (time.perf_counter() - start) / len(indices),
        "loss": loss.item(),
        "aux_gain_fraction": torch.stack(logs).mean(0).tolist() if logs else [],
    }
    tag = "action" if enabled else "transfer"
    if feedback_log:
        tag = "feedback"
        stats["feedback"] = torch.stack(feedback_log).mean(0).tolist()
    print(tag, stats)
    (output / (tag + ".json")).write_text(json.dumps(stats))
    torch.save(dict(cp, model=model.state_dict(), pilot=tag), output / (tag + ".pt"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "step", nargs="?", type=int, default=16000, choices=(13000, 16000, 17000)
    )
    step = parser.parse_args().step
    if step != 16000:
        OUT = OUT / str(step)
    OUT.mkdir(exist_ok=True, parents=True)
    cp, _, _, geo, _ = setup(step, "train")
    data = dataset(step, "train")
    gen = torch.Generator(device="cuda").manual_seed(73)
    indices = torch.cat(
        [
            p[torch.randint(len(p), (256, 128), device="cuda", generator=gen)]
            for p in groups(data)
        ],
        1,
    )
    with torch.cuda.stream(torch.cuda.Stream()):
        torch.cuda.synchronize()
        for enabled in (False, True):
            run(cp, geo, data, indices, enabled)
