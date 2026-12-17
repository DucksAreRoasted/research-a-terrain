"""Keep both experts and replace the learned interpolation with equal weights."""

import gc

import torch
from m713_blind import BLIND
from m713_route import ROOT, Routed, collect, compare


def main():
    state = torch.load(ROOT / "routed.pt", map_location="cpu", weights_only=True)
    for value in state["router"].values():
        value.zero_()
    for source in BLIND:
        gc.collect()
        torch.cuda.empty_cache()
        collect(
            source,
            weights=state["recovery"],
            tag="fixed713",
            adapter=lambda actor: Routed(actor, state),
        )
    compare("fixed713", [s[2] for s in BLIND], name="fixed713")


if __name__ == "__main__":
    main()
