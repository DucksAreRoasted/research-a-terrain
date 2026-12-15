"""Overlap physical collection with updates, publishing complete ticks after learning."""

import copy
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

import torch


class PendingTicks:
    """Freeze simulator views before reset or the following physics step."""

    def __init__(self, count):
        self.count = count
        self.rows = []

    def append(self, **row):
        self.rows.append({k: value.detach().clone() for k, value in row.items()})
        self.count += 1

    def publish(self, replay, stream=None):
        if replay.count + len(self.rows) != self.count:
            raise RuntimeError("Replay changed during collection")
        for row in self.rows:
            if stream is not None:
                for value in row.values():
                    value.record_stream(stream)
            replay.append(**row)
        self.rows.clear()


class Overlap:
    """One simulator writer. Training never reads mutable simulator or camera state."""

    def __init__(self, collector, ema):
        self.source = collector
        self.ema = ema
        self.sim = copy.copy(collector)
        self.sim.actor = copy.deepcopy(collector.actor).requires_grad_(False)
        self.sim.depth = copy.copy(collector.depth)
        self.sim.depth.predictor = copy.deepcopy(collector.depth.predictor).requires_grad_(False)
        if getattr(collector.depth, "btp", None) is not None:
            self.sim.depth.btp = copy.deepcopy(collector.depth.btp).requires_grad_(False)
        self.sim.depth.coverage = torch.zeros_like(collector.depth.coverage)
        self.sim.depth.fpm_active = collector.depth.fpm_active.clone()
        self.stream = torch.cuda.default_stream(collector.env.device)
        self.train = torch.cuda.Stream(device=collector.env.device)
        self.train.wait_stream(self.stream)
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.future = None

    def __enter__(self):
        self.scope = torch.cuda.stream(self.train)
        self.scope.__enter__()
        return self

    def __exit__(self, *exc):
        self.pool.shutdown(wait=True)
        self.stream.wait_stream(self.train)
        self.source.depth.collection_pending = False
        self.scope.__exit__(*exc)

    def _collect(self, steps, version):
        with torch.cuda.stream(self.stream):
            start = perf_counter()
            stats = self.sim.collect(steps, policy_version=version, update_norm=True)
            self.stream.synchronize()
            return stats, perf_counter() - start

    @torch.no_grad()
    def start(self, steps, version, overlap):
        if self.future is not None:
            raise RuntimeError("Previous collection not published")
        sim, src = self.sim, self.source
        src.depth.collection_pending = True
        sim.replay = PendingTicks(src.replay.count)
        sim.actor.load_state_dict(src.actor.state_dict())
        sim.depth.predictor.load_state_dict(src.depth.predictor.state_dict())
        sim.depth.fpm_active.copy_(src.depth.fpm_active)
        if getattr(src.depth, "btp", None) is not None:
            sim.depth.btp.load_state_dict(src.depth.btp.state_dict())
        if hasattr(src.depth, "fpm_version"):
            sim.depth.fpm_version = src.depth.fpm_version
        sim.depth.coverage.zero_()
        self.stream.wait_stream(self.train)
        self.future = self.pool.submit(self._collect, steps, version)
        if not overlap:
            # Keep capture and compilation isolated, but retain the same replay lag.
            self.future.result()

    @torch.no_grad()
    def finish(self):
        stats, elapsed = self.future.result()
        self.future = None
        self.train.wait_stream(self.stream)
        stats.record_stream(self.train)
        sim, src = self.sim, self.source
        sim.replay.publish(src.replay, self.train)
        src.depth.collection_pending = False
        if src.depth.truth_map is None:
            src.depth.physical_exposures = sim.depth.physical_exposures
            src.depth.generation += 1
        # The collector rebinds history and contact tensors on each step.
        # Publish the current tensors for restart snapshots.
        if hasattr(sim, "active"):
            src.history, src.active = sim.history, sim.active
        src.depth.coverage.add_(sim.depth.coverage)
        for dst, avg, observed in zip(src.actor.buffers(), self.ema.buffers(),
                                      sim.actor.buffers(), strict=True):
            dst.copy_(observed)
            avg.copy_(observed)
        return stats, elapsed
