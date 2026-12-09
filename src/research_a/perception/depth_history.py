"""Episode-local history on the integer physics clock."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class DepthFrame[T]:
    environment: int
    episode: int
    sequence: int
    exposure_tick: int
    available_tick: int
    payload: T

    def __post_init__(self):
        if not 0 <= self.exposure_tick <= self.available_tick or self.sequence < 0:
            raise ValueError("Invalid depth frame clock or sequence")


def visible_history(frames, *, environment, episode, tick, window_ticks):
    """Rebuild the causal window in exposure order, even for out-of-order arrivals."""
    return tuple(
        sorted(
            (
                f
                for f in frames
                if f.environment == environment
                and f.episode == episode
                and tick - window_ticks < f.exposure_tick <= tick
                and f.available_tick <= tick
            ),
            key=lambda f: (f.exposure_tick, f.sequence),
        )
    )


class DepthHistory:
    def __init__(self, num_envs, window_ticks):
        if num_envs < 1 or window_ticks < 1:
            raise ValueError("Positive environment count and history length required")
        self.window_ticks = window_ticks
        self.tick = -1
        self.episodes = [0] * num_envs
        self._frames = [{} for _ in range(num_envs)]

    def _check_env(self, environment):
        if not 0 <= environment < len(self.episodes):
            raise IndexError("Invalid environment ID")

    def submit(self, frame):
        """Queue a frame, returning False for stale episodes, duplicates and expired input."""
        e = frame.environment
        self._check_env(e)
        history = self._frames[e]
        if (
            frame.episode != self.episodes[e]
            or frame.sequence in history
            or frame.exposure_tick <= self.tick - self.window_ticks
        ):
            return False
        history[frame.sequence] = frame
        return True

    def advance(self, tick):
        if tick < self.tick:
            raise ValueError("History cannot rewind")
        if tick != self.tick:
            self.tick = tick
            for history in self._frames:
                expired = [
                    seq
                    for seq, frame in history.items()
                    if frame.exposure_tick <= tick - self.window_ticks
                ]
                for seq in expired:
                    del history[seq]

    def read(self, environment):
        self._check_env(environment)
        return visible_history(
            self._frames[environment].values(),
            environment=environment,
            episode=self.episodes[environment],
            tick=self.tick,
            window_ticks=self.window_ticks,
        )

    def reset(self, environment):
        self._check_env(environment)
        self.episodes[environment] += 1
        self._frames[environment].clear()
        return self.episodes[environment]
