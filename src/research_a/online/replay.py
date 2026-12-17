"""Single-writer, synchronous device replay. A slot holds all worlds at one tick."""

import torch

FRAME = 96
HISTORY = 5
HORIZON = 8


class OnlineReplay:
    def __init__(self, num_envs, device, capacity=200):
        if capacity < HORIZON + HISTORY - 1 or num_envs < 1:
            raise ValueError("Need space for a window and its causal prefix")
        self.capacity = capacity
        self.num_envs = num_envs
        self.generation = torch.full((capacity,), -1, device=device, dtype=torch.long)
        self.device = self.generation.device
        self.count = 0
        self.data = {}

    @torch.no_grad()
    def append(
        self, *, state, next_state, episode, step, fallen, timeout, frame, **fields
    ):
        row = dict(
            state=state,
            next_state=next_state,
            episode=episode,
            step=step,
            fallen=fallen,
            timeout=timeout,
            frame=frame,
            **fields,
        )
        if self.data and self.data.keys() != row.keys():
            raise ValueError("Replay schema changed")
        if frame.shape != (self.num_envs, FRAME):
            raise ValueError("Expected a single proprioceptive frame per world")
        for key, value in row.items():
            if (
                value.ndim == 0
                or value.device != self.device
                or value.shape[0] != self.num_envs
            ):
                raise ValueError(f"Invalid batch for {key}")
            if self.data and (
                value.shape != self.data[key].shape[1:]
                or value.dtype != self.data[key].dtype
            ):
                raise ValueError(f"Invalid schema for {key}")
        for v, dtype in (
            (episode, torch.long),
            (step, torch.long),
            (fallen, torch.bool),
            (timeout, torch.bool),
        ):
            if v.shape != (self.num_envs,) or v.dtype != dtype:
                raise ValueError("Invalid episode metadata")
        if state.shape != (self.num_envs, 71) or next_state.shape != state.shape:
            raise ValueError("Expected G1 states")
        valid = (episode >= 0) & (step >= 0) & ~(fallen & timeout)
        impulse = row.get("impulse_velocity")
        if impulse is not None and (impulse.shape != (self.num_envs, 6) or impulse.dtype != state.dtype):
            raise ValueError("Expected six root velocity offsets per world")
        if self.count:
            prev = (self.count - 1) % self.capacity
            ended = self.data["fallen"][prev] | self.data["timeout"][prev]
            valid &= episode == self.data["episode"][prev] + ended.long()
            valid &= step == torch.where(ended, 0, self.data["step"][prev] + 1)
            expected = self.data["next_state"][prev]
            if impulse is not None:
                expected = expected.clone()
                expected[:, 36:42] += impulse
                valid &= ~ended | (impulse == 0).all(-1)
            valid &= ended | (state == expected).all(-1)
        if not valid.all():
            raise ValueError("Discontinuous transition or ambiguous termination")
        if not self.data:
            self.data = {
                k: v.new_empty((self.capacity, *v.shape)) for k, v in row.items()
            }
        slot = self.count % self.capacity
        for key, value in row.items():
            self.data[key][slot].copy_(value)
        self.generation[slot] = self.count
        self.count += 1

    @property
    def oldest(self):
        return max(0, self.count - self.capacity)

    def _eligible(self, start, env, horizon):
        # append enforces monotone episodes and consecutive steps in each world.
        first = start % self.capacity
        last = (start + horizon - 1) % self.capacity
        age = self.data["step"][first, env].clamp(max=HISTORY - 1)
        eligible = (
            (start - age >= self.oldest)
            & (start + horizon <= self.count)
            & (self.data["episode"][first, env] == self.data["episode"][last, env])
        )
        # A start immediately after a push is useful. Never ask the model to
        # predict a hidden velocity jump in the interior of a training window.
        if horizon > 1 and "impulse_velocity" in self.data:
            offset = torch.arange(1, horizon, device=self.device)
            slots = (start[..., None] + offset) % self.capacity
            eligible &= (self.data["impulse_velocity"][slots, env[..., None]] == 0).all((-1, -2))
        return eligible

    @torch.no_grad()
    def sample(self, batch_size, *, generator=None, starts_only=False):
        pair = self.sample_indices(batch_size, generator=generator, starts_only=starts_only)
        return None if pair is None else self.read(*pair, starts_only=starts_only)

    @torch.no_grad()
    def sample_indices(self, batch_size, *, generator=None, starts_only=False):
        """Uniform with replacement. None means no complete eligible window."""
        if batch_size < 1:
            raise ValueError("Empty batch")
        # Policy starts depend only on available history, including immediately
        # before a fall or at the newest slot, regardless of logged future length.
        horizon = 1 if starts_only else HORIZON
        n = self.count - self.oldest - horizon + 1
        if n <= 0:
            return None

        def rand(high, size):
            return torch.randint(high, (size,), device=self.device, generator=generator)

        # Usually enough after a single draw. Enumerate only for very short episodes.
        ids = rand(n * self.num_envs, 2 * batch_size)
        starts = ids // self.num_envs + self.oldest
        envs = ids % self.num_envs
        keep = self._eligible(starts, envs, horizon).nonzero().flatten()
        if keep.numel() >= batch_size:
            pick = keep[:batch_size]
            return starts[pick], envs[pick]
        t = torch.arange(n, device=self.device)[:, None] + self.oldest
        e = torch.arange(self.num_envs, device=self.device)
        candidates = self._eligible(t, e, horizon).nonzero()
        if not candidates.numel():
            return None
        offset, env = candidates[rand(len(candidates), batch_size)].unbind(1)
        return offset + self.oldest, env

    @torch.no_grad()
    def read(self, start, env, *, starts_only=False):
        """Absolute ticks, never physical slot indices. Only the last step may end."""
        if start.ndim != 1 or start.shape != env.shape or not start.numel():
            raise ValueError("Expected paired tick and world vectors")
        if any(x.dtype != torch.long or x.device != self.device for x in (start, env)):
            raise ValueError("Expected device-local int64 indices")
        if not self.data or not ((env >= 0) & (env < self.num_envs)).all():
            raise ValueError("Empty replay or invalid world")
        horizon = 1 if starts_only else HORIZON
        if not self._eligible(start, env, horizon).all():
            raise ValueError("Overwritten history, reset or incomplete window")
        ticks = start[:, None] + torch.arange(horizon, device=self.device)
        slots = ticks % self.capacity
        rows = env[:, None]
        age = self.data["step"][slots[:, 0], env]
        lag = torch.arange(HISTORY - 1, -1, -1, device=self.device)
        mask = age[:, None] >= lag
        prefix = start[:, None] - torch.minimum(age[:, None], lag)
        past = prefix % self.capacity
        expected = torch.cat((prefix, ticks), 1)
        indexed = expected % self.capacity
        if not (self.generation[indexed] == expected).all():
            raise RuntimeError("Stale slot")
        if starts_only:
            out = {
                k: self.data[k][slots, rows]
                for k in ("state", "previous", "contact", "command", "route")
                if k in self.data
            }
        else:
            out = {
                k: v[slots, rows]
                for k, v in self.data.items()
                if k not in ("next_state", "frame")
            }
            terminal = self.data["next_state"][slots[:, -1], env]
            out["state"] = torch.cat((out["state"], terminal[:, None]), 1)
        if starts_only and "motion_frame" in self.data:
            out["motion"] = self.data["motion_frame"][past, rows].masked_fill(~mask[..., None], 0)
        history = self.data["frame"][past, rows]
        out.update(
            history=history.masked_fill(~mask[..., None], 0),
            history_mask=mask,
            env=env,
            start=start,
        )
        if not (self.generation[indexed] == expected).all():
            raise RuntimeError("Replay changed during read")
        return out
