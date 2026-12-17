"""Extend timing to the preceding step where original anchors exist."""

import json

import numpy as np
from m75_fork import OUT, ROOT, experiment

if __name__ == "__main__":
    v = np.loadtxt(ROOT / "timing/velocities.csv", delimiter=",")
    for case in json.loads((OUT.parent / "m7_0d/regression.json").read_text())["cases"]:
        if case["case"].endswith("_previous"):
            experiment(case, v, offset=case["at"] - case["K"])
