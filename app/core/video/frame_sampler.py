from collections.abc import Iterator
from pathlib import Path

from app.core.video.reader import FrameSample, OpenCVVideoReader


class FrameSampler:
    def sample(self, path: Path, interval_sec: float) -> Iterator[FrameSample]:
        with OpenCVVideoReader(path) as reader:
            yield from reader.iter_frames(interval_sec)

    def sample_labeled_ranges(
        self,
        path: Path,
        ranges: list[tuple[str, float, float]],
        interval_sec: float,
    ) -> Iterator[tuple[str, FrameSample]]:
        """Sample each [start, end) range, starting at its first frame."""
        with OpenCVVideoReader(path) as reader:
            for label_type, start_sec, end_sec in ranges:
                for sample in reader.iter_frames_range(
                    start_sec, end_sec, interval_sec
                ):
                    yield label_type, sample
