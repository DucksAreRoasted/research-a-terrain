"""Use the exact same minibatch indices as the M7.3 pilot."""

import argparse

import torch
from m73_pilot import dataset, groups, run, setup
from m74_scans import ROOT


def pilot(step):
    cp, actor, e, geo, _ = setup(step, "train")
    actor.requires_grad_(False)
    data = dataset(step, "train")
    cmd, scan = torch.load(
        ROOT / f"obs_{step}.pt", map_location="cuda", weights_only=True
    )
    gen = torch.Generator(device="cuda").manual_seed(73)
    indices = torch.cat(
        [
            p[torch.randint(len(p), (256, 128), device="cuda", generator=gen)]
            for p in groups(data)
        ],
        1,
    )
    output = ROOT / str(step)
    output.mkdir(exist_ok=True, parents=True)
    with torch.cuda.stream(torch.cuda.Stream()):
        torch.cuda.synchronize()
        run(
            cp,
            geo,
            data,
            indices,
            True,
            feedback=(actor, e.joints, cmd, scan),
            output=output,
        )
    for k, v in actor.state_dict().items():
        torch.testing.assert_close(v.cpu(), cp["ema"][k], rtol=0, atol=0)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("step", type=int)
    pilot(p.parse_args().step)
