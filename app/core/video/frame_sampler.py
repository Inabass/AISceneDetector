import shutil
import subprocess
from collections.abc import Iterator
from pathlib import Path

from app.core.config import Settings
from app.core.errors import ValidationAppError
from app.core.video.reader import FrameSample, OpenCVVideoReader

_FRAME_SIZE = 224
_FRAME_BYTES = _FRAME_SIZE * _FRAME_SIZE * 3


class FrameSampler:
    """Sample frames, preferring ffmpeg/NVDEC over full OpenCV decode.

    The ffmpeg path asks ffmpeg for one frame per interval, already
    resized/cropped to the 224x224 RGB input OpenCLIP needs, instead of
    decoding every frame at full resolution in OpenCV. ``auto`` falls
    back to OpenCV when ffmpeg is unavailable or yields no frames.
    """

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or Settings()
        self.mode = str(self.settings.frame_extractor or "auto").lower()
        self.last_backend: str | None = None

    def sample(self, path: Path, interval_sec: float) -> Iterator[FrameSample]:
        yield from self._sample_range(path, 0.0, None, interval_sec)

    def sample_range(
        self,
        path: Path,
        start_sec: float,
        end_sec: float,
        interval_sec: float,
    ) -> Iterator[FrameSample]:
        yield from self._sample_range(path, start_sec, end_sec, interval_sec)

    def sample_labeled_ranges(
        self,
        path: Path,
        ranges: list[tuple[str, float, float]],
        interval_sec: float,
    ) -> Iterator[tuple[str, FrameSample]]:
        """Sample each [start, end) range, starting at its first frame."""
        for label_type, start_sec, end_sec in ranges:
            for sample in self._sample_range(
                path, start_sec, end_sec, interval_sec
            ):
                yield label_type, sample

    def _sample_range(
        self,
        path: Path,
        start_sec: float,
        end_sec: float | None,
        interval_sec: float,
    ) -> Iterator[FrameSample]:
        if interval_sec <= 0:
            raise ValidationAppError(
                message="Frame interval must be positive.",
                detail={"interval_sec": interval_sec},
            )
        if self.mode in {"auto", "ffmpeg"}:
            ffmpeg = self._ffmpeg_path()
            if ffmpeg:
                yielded = 0
                try:
                    for sample in self._sample_ffmpeg(
                        ffmpeg, path, start_sec, end_sec, interval_sec
                    ):
                        yielded += 1
                        self.last_backend = "ffmpeg"
                        yield sample
                except Exception:
                    if yielded or self.mode == "ffmpeg":
                        raise
                if yielded:
                    return
                if self.mode == "ffmpeg":
                    raise ValidationAppError(
                        message="ffmpeg could not sample frames from the video.",
                        detail={"path": str(path)},
                    )
            elif self.mode == "ffmpeg":
                raise ValidationAppError(
                    message="ffmpeg was not found for frame extraction.",
                    suggested_action=(
                        "Install ffmpeg or set AISD_FRAME_EXTRACTOR=opencv."
                    ),
                )
        self.last_backend = "opencv"
        with OpenCVVideoReader(path) as reader:
            if end_sec is None and start_sec <= 0:
                yield from reader.iter_frames(interval_sec)
            else:
                yield from reader.iter_frames_range(
                    start_sec,
                    end_sec if end_sec is not None else float("inf"),
                    interval_sec,
                )

    def _ffmpeg_path(self) -> str | None:
        configured = self.settings.ffmpeg_path
        if configured:
            resolved = shutil.which(configured)
            if resolved:
                return resolved
            return configured if Path(configured).exists() else None
        return shutil.which("ffmpeg")

    def _sample_ffmpeg(
        self,
        ffmpeg: str,
        path: Path,
        start_sec: float,
        end_sec: float | None,
        interval_sec: float,
    ) -> Iterator[FrameSample]:
        import numpy as np

        duration_args: list[str] = []
        if end_sec is not None:
            duration_args = ["-t", f"{max(0.001, end_sec - start_sec):.6f}"]
        video_filter = (
            f"fps=1/{interval_sec:.9g}:round=near,"
            "scale='if(gt(iw,ih),-2,224)':'if(gt(iw,ih),224,-2)',"
            "crop=224:224,format=rgb24"
        )
        # Try NVDEC first; if that process produces nothing, retry with
        # plain ffmpeg before giving up to the OpenCV fallback.
        for hwaccel in (["-hwaccel", "cuda"], []):
            command = [
                ffmpeg,
                "-hide_banner",
                "-loglevel",
                "error",
                *hwaccel,
                "-ss",
                f"{max(0.0, start_sec):.6f}",
                "-i",
                str(path),
                *duration_args,
                "-an",
                "-vf",
                video_filter,
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "pipe:1",
            ]
            process = subprocess.Popen(
                command,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
            )
            index = 0
            try:
                assert process.stdout is not None
                while True:
                    raw = process.stdout.read(_FRAME_BYTES)
                    if not raw:
                        break
                    if len(raw) != _FRAME_BYTES:
                        break
                    timestamp_sec = start_sec + index * interval_sec
                    if end_sec is not None and timestamp_sec >= end_sec:
                        break
                    frame = np.frombuffer(raw, dtype=np.uint8).reshape(
                        _FRAME_SIZE, _FRAME_SIZE, 3
                    ).copy()
                    yield FrameSample(
                        frame_index=index,
                        timestamp_sec=timestamp_sec,
                        rgb_frame=frame,
                    )
                    index += 1
            finally:
                if process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
            if index:
                return
