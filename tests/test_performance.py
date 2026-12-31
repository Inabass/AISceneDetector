import io
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from app.core.ai import openclip_extractor
from app.core.config import Settings
from app.core.video.frame_sampler import FrameSampler
from app.models.detection import DetectionSegment
from app.services.detection_feature_cache import DetectionFeatureCache
from app.services.detection_service import DetectionService
from app.services.export_service import ExportService
from app.services.model_service import ModelService
from app.services.performance import CancelChecker, ProgressReporter
from app.services.pipeline import prefetch_batches


def test_extractor_cache_loads_once(monkeypatch, test_settings) -> None:
    created = []

    class FakeExtractor:
        def __init__(self, settings):
            created.append(settings)

    monkeypatch.setattr(
        openclip_extractor, "OpenCLIPFeatureExtractor", FakeExtractor
    )
    openclip_extractor.clear_extractor_cache()
    try:
        first = openclip_extractor.get_cached_extractor(test_settings)
        second = openclip_extractor.get_cached_extractor(test_settings)
        assert first is second
        assert len(created) == 1
    finally:
        openclip_extractor.clear_extractor_cache()


def test_cancel_and_progress_throttling() -> None:
    class FakeJobs:
        def __init__(self):
            self.cancel_calls = 0
            self.progress_calls = []

        def is_cancel_requested(self, job_id):
            self.cancel_calls += 1
            return False

        def update_progress(self, job_id, progress, step):
            self.progress_calls.append((progress, step))

    jobs = FakeJobs()
    checker = CancelChecker(jobs, 1, interval_sec=60)
    assert checker.is_cancel_requested() is False
    assert checker.is_cancel_requested() is False
    assert jobs.cancel_calls == 1

    progress = ProgressReporter(jobs, 1, min_interval_sec=60)
    assert progress.update(10, "run") is True
    assert progress.update(11, "run") is False
    assert progress.update(11, "run", force=True) is True
    assert jobs.progress_calls == [(10, "run"), (11, "run")]


def test_prefetch_batches_order_and_error() -> None:
    assert list(prefetch_batches(range(5), 2)) == [[0, 1], [2, 3], [4]]

    def broken():
        yield 1
        raise RuntimeError("decode failed")

    with pytest.raises(RuntimeError, match="decode failed"):
        list(prefetch_batches(broken(), 2))


def test_ffmpeg_sampler_reads_raw_224_frames(monkeypatch, tmp_path) -> None:
    frame = bytes([7]) * (224 * 224 * 3)

    class FakeProcess:
        def __init__(self, *args, **kwargs):
            self.stdout = io.BytesIO(frame + frame)
            self.returncode = 0

        def poll(self):
            return 0

        def terminate(self):
            pass

        def wait(self, timeout=None):
            return 0

    monkeypatch.setattr(
        "app.core.video.frame_sampler.subprocess.Popen",
        lambda *args, **kwargs: FakeProcess(),
    )
    settings = Settings(
        storage_root=tmp_path,
        frame_extractor="ffmpeg",
        ffmpeg_path="/bin/true",
    )
    samples = list(FrameSampler(settings).sample(Path("video.mp4"), 2.0))
    assert [sample.timestamp_sec for sample in samples] == [0.0, 2.0]
    assert samples[0].rgb_frame.shape == (224, 224, 3)
    assert int(samples[0].rgb_frame[0, 0, 0]) == 7


def test_detection_feature_cache_round_trip(test_settings) -> None:
    cache = DetectionFeatureCache(test_settings)
    writer = cache.writer(
        "abc123",
        source_sha256="a" * 64,
        frame_interval_sec=1.0,
        extractor_metadata={"extractor": "fake"},
        job_id=1,
    )
    writer.add(
        np.ones((2, 4), dtype=np.float32),
        [(0, 0.0), (30, 1.0)],
    )
    assert writer.finalize() is True
    manifest = cache.load("abc123")
    assert manifest is not None
    batches = list(cache.iter_batches(manifest, 1))
    assert len(batches) == 2
    assert batches[1][1] == [(30, 1.0)]


def test_aggregate_score_stats_match_direct(
    db_session, test_settings, monkeypatch
) -> None:
    vectors = np.array(
        [[1.0, 0.0], [0.0, 1.0], [0.6, 0.8]], dtype=np.float32
    )
    service = ModelService(db_session, test_settings)
    monkeypatch.setattr(
        service, "_iter_vectors", lambda items: iter([vectors])
    )
    aggregate = service._aggregate_features([])
    centroid, count = service._centroid_from_aggregate(aggregate)
    stats = service._score_stats_from_aggregate(aggregate, centroid)
    scores = vectors @ centroid
    assert count == 3
    assert stats["mean"] == pytest.approx(float(scores.mean()))
    assert stats["std"] == pytest.approx(float(scores.std()))


def test_combined_export_command_uses_nvenc_and_three_outputs(
    db_session, test_settings, monkeypatch
) -> None:
    service = ExportService(db_session, test_settings)
    monkeypatch.setattr(
        "app.services.export_service.VideoToolsService.ffmpeg_status",
        lambda self: SimpleNamespace(resolved_path="/usr/bin/ffmpeg"),
    )
    segment = DetectionSegment(
        detection_result_id=1,
        segment_index=1,
        start_sec=10.0,
        end_sec=20.0,
        padded_start_sec=9.5,
        padded_end_sec=20.5,
        duration_sec=11.0,
        score=0.8,
        max_score=0.9,
        average_score=0.85,
        representative_timestamp_sec=15.0,
        start_frame_index=300,
        end_frame_index=600,
        status="detected",
        metadata_json="{}",
    )
    command = service._combined_export_command(
        source_path=Path("source.mp4"),
        output_path=Path("out.mp4"),
        thumbnail_path=Path("thumb.jpg"),
        preview_path=Path("preview.mp4"),
        segment=segment,
        mode="reencode",
        encoder="h264_nvenc",
    )
    assert command.count("h264_nvenc") == 2
    assert "[mainout]" in command
    assert "[prevout]" in command
    assert "[thumbout]" in command
    assert command[-1] == "thumb.jpg"


def test_two_stage_refines_only_candidate_windows(
    db_session, test_settings, monkeypatch
) -> None:
    service = DetectionService(db_session, test_settings)
    calls = []

    def fake_batches(**kwargs):
        calls.append((kwargs["interval"], kwargs.get("ranges")))
        if kwargs["interval"] == 5.0:
            vectors = np.array(
                [[0.0, 1.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float32
            )
            samples = [(0, 0.0), (150, 5.0), (300, 10.0)]
            yield vectors, samples, False
        else:
            vectors = np.array([[1.0, 0.0], [1.0, 0.0]], dtype=np.float32)
            samples = [(0, 0.0), (30, 1.0)]
            yield vectors, samples, False

    monkeypatch.setattr(service, "_iter_detection_batches", fake_batches)
    from app.services.performance import TimingCollector

    class FakeJobs:
        def is_cancel_requested(self, job_id):
            return False

        def update_progress(self, job_id, progress, step):
            pass

    jobs = FakeJobs()
    points, cache_hit, cancelled = service._two_stage_points(
        detection=SimpleNamespace(duration=15.0),
        video_path=Path("source.mp4"),
        interval=1.0,
        coarse_interval=5.0,
        batch_size=16,
        model_payload={
            "positive_centroid": np.array([1.0, 0.0], dtype=np.float32),
            "negative_centroid": None,
        },
        threshold=0.5,
        margin=0.0,
        job_id=1,
        job_service=jobs,
        cancel_checker=CancelChecker(jobs, 1, interval_sec=0),
        progress=ProgressReporter(jobs, 1, min_interval_sec=0),
        timings=TimingCollector(),
    )
    assert cancelled is False
    assert cache_hit is False
    assert calls[0] == (5.0, None)
    assert calls[1][0] == 1.0
    assert calls[1][1] == [(0.0, 10.0)]
    assert [point["timestamp_sec"] for point in points] == [0.0, 1.0, 10.0]
