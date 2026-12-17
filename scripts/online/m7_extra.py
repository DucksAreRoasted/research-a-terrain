"""Separate probes for timeouts and one fall before the first stable terrain stance."""

import numpy as np
from m7_events import OUT, events, lanes
from m7_forks import chunk


def main():
    for path in sorted(OUT.glob("1????_?.npz")):
        step, row = map(int, path.stem.split("_"))
        z = dict(np.load(path))
        items = []
        for j, d in lanes(z):
            if d["passed"][-1]:
                continue
            ev = events(d)
            good = [
                i
                for i, (t, f, u, strong) in enumerate(ev)
                if strong and 1.6 <= d["foot"][u, f, 0] < 6.4 and not d["bad"][u]
            ]
            if d["bad"][-1] and good:
                continue
            if not good:
                good = [i for i, (_, f, u, strong) in enumerate(ev) if strong]
                mode = "approach"
                i = good[-1]
            else:
                mode = "timeout"
                # First stable anchor in the slowest two-second ascent window, no deadline truncation.
                candidates = [
                    idx for idx in good if ev[idx][0] < 945 and ev[idx][0] > 40
                ]
                i = min(
                    candidates,
                    key=lambda idx: (
                        d["pos"][ev[idx][0] + 89, 0] - d["pos"][ev[idx][0] - 10, 0]
                    ),
                )
            t, f, u, _ = ev[i]
            items.append((j, t - 10, f, t, f, u, mode, 2, len(d["bad"])))
        if items:
            chunk(step, row, z, items, OUT / f"fork_{step}_{row}_extra.npz")


if __name__ == "__main__":
    main()
