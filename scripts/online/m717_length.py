from m717_eval import report
from m717_preview import EARLY, HARD, ROOT, collect

if __name__ == "__main__":
    for length in (45, 25):
        for seeds, levels, name in [
            (HARD, (0.96, 0.98, 0.99, 0.97), "hard"),
            (EARLY, (0.93, 0.96, 0.99), "early"),
        ]:
            collect(seeds, levels, preview=length)
            report(ROOT, seeds, name + str(length), preview=length)
