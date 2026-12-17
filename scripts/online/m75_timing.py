"""Follow the same five episodes, probing either leg at preset offsets."""

import json

import numpy as np
from m75_fork import OUT, ROOT, experiment

if __name__ == "__main__":
    (ROOT / "timing").mkdir(exist_ok=True, parents=True)
    reg = json.loads((OUT.parent / "m7_0d/regression.json").read_text())
    cases = {}
    for c in sorted(reg["cases"], key=lambda x: x["at"]):
        cases.setdefault(c["case"].rsplit("_", 1)[0], c)
    assert len(cases) == 5
    v = np.random.default_rng(7529).uniform(-0.03, 0.03, (32, 2))
    np.savetxt(ROOT / "timing/velocities.csv", v, delimiter=",")
    for case in cases.values():
        for offset in (-10, -5, 0, 5, 13):
            path = ROOT / "timing" / f"{case['case']}_{offset}.csv"
            if not path.exists():
                experiment(case, v, offset=offset)
