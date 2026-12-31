import time
from collections.abc import Iterator
from contextlib import contextmanager

from app.services.job_service import JobService


class TimingCollector:
    """Accumulate wall-clock timings for a job result checkpoint."""

    def __init__(self) -> None:
        self._started = time.perf_counter()
        self._values: dict[str, float] = {}

    def add(self, name: str, seconds: float) -> None:
        if seconds > 0:
            self._values[name] = self._values.get(name, 0.0) + float(seconds)

    @contextmanager
    def measure(self, name: str) -> Iterator[None]:
        started = time.perf_counter()
        try:
            yield
        finally:
            self.add(name, time.perf_counter() - started)

    def summary(self) -> dict[str, float]:
        output = {
            name: round(seconds, 6)
            for name, seconds in sorted(self._values.items())
        }
        output["total_sec"] = round(time.perf_counter() - self._started, 6)
        return output


class CancelChecker:
    """Throttle cancel-status DB reads in hot sampling loops."""

    def __init__(
        self,
        job_service: JobService,
        job_id: int,
        interval_sec: float = 0.5,
    ) -> None:
        self.job_service = job_service
        self.job_id = job_id
        self.interval_sec = max(0.0, float(interval_sec))
        self._last_checked = 0.0
        self._cancelled = False

    def is_cancel_requested(self, *, force: bool = False) -> bool:
        if self._cancelled:
            return True
        now = time.monotonic()
        if not force and now - self._last_checked < self.interval_sec:
            return False
        self._last_checked = now
        self._cancelled = self.job_service.is_cancel_requested(self.job_id)
        return self._cancelled


class ProgressReporter:
    """Write progress only when it changes or enough time has passed."""

    def __init__(
        self,
        job_service: JobService,
        job_id: int,
        min_interval_sec: float = 1.0,
    ) -> None:
        self.job_service = job_service
        self.job_id = job_id
        self.min_interval_sec = max(0.0, float(min_interval_sec))
        self._last_progress: int | None = None
        self._last_step: str | None = None
        self._last_written = 0.0

    def update(
        self, progress: int, step: str, *, force: bool = False
    ) -> bool:
        progress = max(0, min(int(progress), 100))
        now = time.monotonic()
        if (
            not force
            and progress == self._last_progress
            and step == self._last_step
        ):
            return False
        if (
            not force
            and self._last_progress is not None
            and now - self._last_written < self.min_interval_sec
            and progress < 100
        ):
            return False
        self.job_service.update_progress(self.job_id, progress, step)
        self._last_progress = progress
        self._last_step = step
        self._last_written = now
        return True
