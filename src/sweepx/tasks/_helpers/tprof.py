"""Per-phase timing of one optimizer step (``SWEEP_TASKS_TPROF=1``)."""
import os
import time


def tprof_enabled() -> bool:
    """True when ``SWEEP_TASKS_TPROF=1`` is set in the environment."""
    return os.environ.get("SWEEP_TASKS_TPROF") == "1"


class StepProfile:
    """Wall time of the phases of one optimizer step, as a context manager.

    The clock starts on entry; ``lap(name)`` books the time since the previous
    mark (the entry, the last ``lap`` or the last ``restart``) under ``name``,
    and a clean exit calls ``report(self)``. Every mark is preceded by
    ``torch.cuda.synchronize()`` so a phase is real GPU time, not kernel launch
    latency.

    ``accumulate=False`` keeps the last value booked under a name (a step with
    several shot chunks reports its last chunk); ``accumulate=True`` sums them.
    ``phases`` are the names booked as 0 from the start.

    Disabled (the default without ``SWEEP_TASKS_TPROF=1``), every method
    returns at once: no synchronize, no clock read, no report.
    """

    def __init__(self, report=None, *, accumulate: bool = False, phases=(),
                 enabled: bool | None = None):
        self.enabled = tprof_enabled() if enabled is None else bool(enabled)
        self.accumulate = accumulate
        self.seconds = dict.fromkeys(phases, 0.0)
        self.total = 0.0          # entry -> the last lap, seconds
        self._report = report
        self._t0 = self._last = 0.0

    def _now(self) -> float:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        return time.perf_counter()

    def __enter__(self):
        if self.enabled:
            self._t0 = self._last = self._now()
        return self

    def restart(self) -> None:
        """Move the mark to now without booking the time since the last one."""
        if self.enabled:
            self._last = self._now()

    def lap(self, name: str) -> None:
        if not self.enabled:
            return
        now = self._now()
        elapsed = now - self._last
        if self.accumulate:
            elapsed += self.seconds.get(name, 0.0)
        self.seconds[name] = elapsed
        self._last = now
        self.total = now - self._t0

    def ms(self, name: str) -> float:
        return self.seconds.get(name, 0.0) * 1000.0

    def __exit__(self, exc_type, exc, tb):
        if self.enabled and exc_type is None and self._report is not None:
            self._report(self)
        return False


# For code shared with paths that are not profiled.
NO_PROFILE = StepProfile(enabled=False)
