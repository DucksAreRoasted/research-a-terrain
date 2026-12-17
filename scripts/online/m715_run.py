import gc

import torch
from m714_fork import BLIND, run

if __name__ == "__main__":
    for source in BLIND:
        run(source, particles=12)
        gc.collect()
        torch.cuda.empty_cache()
