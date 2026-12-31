"""Regression tests for bugs found in the 2026-12-31 code review."""

import asyncio
import hashlib
import io
import json
import os
from pathlib import Path

import numpy as np
import pytest
from fastapi import UploadFile

from app.core.errors import ConflictError, ValidationAppError
from app.models.detection import DetectionResult, DetectionSegment
from app.models.export import Export
from app.models.feature import Feature
from app.models.job import Job
from app.models.model import AiModel, ModelVersion
from app.models.training_video import TrainingVideo
from app.services.detection_service import DetectionService
from app.services.export_service import ExportService
from app.services.feature_service import FeatureService
from app.services.feedback_service import FeedbackService
from app.services.job_service import JobService
from app.services.model_service import ModelService
from app.services.settings_service import SettingsService
from app.services.storage_maintenance_service import StorageMaintenanceService
from app.services.storage_service import StorageService
from app.services.video_service import VideoService
from app.services.video_tools_service import VideoToolStatus, VideoToolsService


def _model_version(db_session) -> ModelVersion:
    model = AiModel(name="m", description=None)
    db_session.add(model)
    db_session.flush()
    version = ModelVersion(
        model_id=model.id,
        version="v1",
        parent_version_id=None,
        status="ready",
        artifact_path="models/model_1/v1/model.npz",
        feature_set_path="models/model_1/v1/feature_set.json",
        thresholds_json="{}",
        metrics_json="{}",
        extractor_json="{}",
        matcher_json="{}",
        cluster_json="{}",
        classifier_json="{}",
        created_by_job_id=None,
    )
    db_session.add(version)
    db_session.flush()
    model.active_version_id = version.id
    db_session.commit()
    return version


def _detection(db_session, test_settings, version_id: int) -> DetectionResult:
    timeline_rel = "outputs/detections/detection_1/timeline.json"
    timeline_path = test_settings.storage_root / timeline_rel
    timeline_path.parent.mkdir(parents=True, exist_ok=True)
    points = [
        {
            "frame_index": index,
            "timestamp_sec": float(index),
            "confidence": score,
            "margin_score": None,
        }
        for index, score in enumerate([0.0, 0.9, 0.95, 0.1, 0.1])
    ]
    timeline_path.write_text(
        json.dumps(
            {
                "threshold": 0.5,
                "margin": 0.0,
                "frame_interval_sec": 1.0,
                "points": points,
                "summary": {"status": "succeeded", "processed_frames": 5},
            }
        ),
        encoding="utf-8",
    )
    detection = DetectionResult(
        source_video_path="uploads/source.mp4",
        source_filename="source.mp4",
        source_sha256="a" * 64,
        file_size=1024,
        duration=5.0,
        fps=30.0,
        frame_count=150,
        width=640,
        height=360,
        model_version_id=version_id,
        settings_json="{}",
        timeline_path=timeline_rel,
        summary_json=json.dumps({"status": "succeeded", "processed_frames": 5}),
        status="succeeded",
        job_id=None,
    )
    db_session.add(detection)
    db_session.commit()
    return detection


def test_generate_segments_end_to_end_and_regenerate_with_export(
    db_session, test_settings
) -> None:
    version = _model_version(db_session)
    detection = _detection(db_session, test_settings, version.id)
    service = DetectionService(db_session, test_settings)

    segments = service.generate_segments(detection.id)
    assert len(segments) == 1
    assert segments[0].start_sec == 1.0

    export = Export(
        detection_result_id=detection.id,
        segment_id=segments[0].id,
        mode="copy",
        status="succeeded",
        output_path="outputs/exports/detection_1/out.mp4",
        thumbnail_path=None,
        preview_path=None,
        ffmpeg_args_json=None,
        error_message=None,
        asset_error_message=None,
        job_id=None,
    )
    db_session.add(export)
    db_session.commit()

    # Regeneration used to crash (dict attribute access) and, once that
    # is fixed, would violate the exports foreign key.
    regenerated = service.generate_segments(detection.id, threshold_override=0.6)
    assert len(regenerated) == 1
    db_session.refresh(export)
    assert export.segment_id is None
    assert export.output_path == "outputs/exports/detection_1/out.mp4"


def test_generate_segments_rejects_unfinished_detection(
    db_session, test_settings
) -> None:
    version = _model_version(db_session)
    detection = _detection(db_session, test_settings, version.id)
    detection.status = "cancelled"
    db_session.commit()
    with pytest.raises(ValidationAppError):
        DetectionService(db_session, test_settings).generate_segments(detection.id)


def _segment_settings(**overrides):
    values = {
        "smoothing_window_sec": 0.0,
        "merge_gap_sec": 0.0,
        "padding_sec": 0.0,
        "min_segment_duration_sec": 0.0,
        "max_segment_duration_sec": 30.0,
    }
    values.update(overrides)
    return values


def _point(index, score):
    return {
        "frame_index": index,
        "timestamp_sec": float(index),
        "confidence": score,
    }


def test_smoothing_removes_single_frame_spike(db_session, test_settings) -> None:
    service = DetectionService(db_session, test_settings)
    candidates = service._build_segment_candidates(
        points=[_point(0, 0.0), _point(1, 0.9), _point(2, 0.0)],
        frame_interval=1.0,
        threshold=0.5,
        margin=0.0,
        video_duration=10.0,
        settings=_segment_settings(smoothing_window_sec=3.0),
    )
    assert candidates == []


def test_merge_happens_before_min_duration_filter(db_session, test_settings) -> None:
    service = DetectionService(db_session, test_settings)
    candidates = service._build_segment_candidates(
        points=[_point(0, 0.9), _point(1, 0.1), _point(2, 0.9)],
        frame_interval=1.0,
        threshold=0.5,
        margin=0.0,
        video_duration=10.0,
        settings=_segment_settings(merge_gap_sec=1.0, min_segment_duration_sec=2.0),
    )
    assert len(candidates) == 1
    assert candidates[0].duration_sec == 3.0


def test_split_chunks_keep_representative_inside_chunk(
    db_session, test_settings
) -> None:
    service = DetectionService(db_session, test_settings)
    candidates = service._build_segment_candidates(
        points=[_point(index, 0.9) for index in range(10)],
        frame_interval=1.0,
        threshold=0.5,
        margin=0.0,
        video_duration=20.0,
        settings=_segment_settings(padding_sec=10.0, max_segment_duration_sec=5.0),
    )
    assert len(candidates) > 1
    for candidate in candidates:
        assert candidate.start_sec <= candidate.end_sec
        assert (
            candidate.padded_start_sec
            <= candidate.representative_timestamp_sec
            <= candidate.padded_end_sec
        )


def test_queued_cancel_is_not_overwritten_by_start(db_session) -> None:
    service = JobService(db_session)
    job = service.create_job("dummy", {})
    service.request_cancel(job.id)
    assert service.start(job.id, "working") is False
    db_session.refresh(job)
    assert job.status == "cancelled"


def test_cancel_request_wins_over_succeed(db_session) -> None:
    service = JobService(db_session)
    job = service.create_job("dummy", {})
    assert service.start(job.id, "working") is True
    service.request_cancel(job.id)
    service.succeed(job.id, {"done": True})
    db_session.refresh(job)
    assert job.status == "cancelled"


def test_terminal_job_cannot_be_restarted(db_session) -> None:
    service = JobService(db_session)
    job = service.create_job("dummy", {})
    service.start(job.id, "working")
    service.succeed(job.id, {})
    assert service.start(job.id, "working") is False
    db_session.refresh(job)
    assert job.status == "succeeded"


def test_recover_interrupted_jobs(db_session, test_settings) -> None:
    service = JobService(db_session)
    running = service.create_job("model_training", {"model_id": 1})
    service.start(running.id, "working")
    queued = service.create_job("export", {"detection_id": 1})
    done = service.create_job("dummy", {})
    service.start(done.id, "working")
    service.succeed(done.id, {})

    recovered = service.recover_interrupted_jobs()
    assert set(recovered) == {running.id, queued.id}
    for job in (running, queued):
        db_session.refresh(job)
        assert job.status == "failed"
        assert job.error_code == "INTERRUPTED"
    db_session.refresh(done)
    assert done.status == "succeeded"


def test_job_logs_return_latest(db_session) -> None:
    service = JobService(db_session)
    job = service.create_job("dummy", {})
    for index in range(105):
        service.log(job.id, "info", "step", f"log-{index}")
    logs = service.repository.list_logs(job.id, limit=100)
    assert logs[-1].message == "log-104"
    assert logs[0].message == "log-5"


def test_retry_claim_is_single_use(db_session) -> None:
    service = JobService(db_session)
    job = service.create_job("dummy", {})
    service.start(job.id, "working")
    service.fail(job.id, "ERR", "boom")
    assert service.claim_retry(job.id) == "failed"
    assert service.claim_retry(job.id) is None
    service.revert_retry_claim(job.id, "failed")
    assert service.claim_retry(job.id) == "failed"


def test_settings_update_is_atomic_and_validated(db_session, test_settings) -> None:
    service = SettingsService(db_session, test_settings)
    with pytest.raises(ValidationAppError):
        service.set_editable(
            {"default_padding_sec": 1.5, "unknown_key": 1}
        )
    assert service.get("default_padding_sec") is None

    with pytest.raises(ValidationAppError):
        service.set_editable({"default_padding_sec": float("nan")})
    with pytest.raises(ValidationAppError):
        service.set_editable({"default_training_batch_size": 1.9})
    with pytest.raises(ValidationAppError):
        service.set_editable({"default_training_batch_size": True})
    with pytest.raises(ValidationAppError):
        service.set_editable(
            {
                "default_min_segment_duration_sec": 100.0,
                "default_max_segment_duration_sec": 10.0,
            }
        )
    assert service.get("default_padding_sec") is None


def test_cleanup_empty_targets_deletes_nothing(test_settings) -> None:
    service = StorageMaintenanceService(test_settings)
    preview = test_settings.previews_dir / "keep.mp4"
    preview.parent.mkdir(parents=True, exist_ok=True)
    preview.write_bytes(b"x")
    result = service.cleanup(dry_run=False, targets=[], older_than_hours=0)
    assert result["deleted_file_count"] == 0
    assert preview.exists()


def test_cleanup_does_not_follow_symlink_to_uploads(test_settings) -> None:
    service = StorageMaintenanceService(test_settings)
    upload = test_settings.upload_dir / "keep.mp4"
    upload.parent.mkdir(parents=True, exist_ok=True)
    upload.write_bytes(b"important")
    link = test_settings.previews_dir / "link.mp4"
    link.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.symlink(upload, link)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks unavailable")
    service.cleanup(dry_run=False, targets=["previews"], older_than_hours=0)
    assert upload.exists()
    assert upload.read_bytes() == b"important"
    assert not link.exists() and not link.is_symlink()


def test_duplicate_video_with_different_label_conflicts(
    db_session, test_settings
) -> None:
    content = b"\x00\x00\x00\x18ftypmp42" + b"same-content"
    sha256 = hashlib.sha256(content).hexdigest()
    stored = test_settings.upload_dir / "first.mp4"
    stored.parent.mkdir(parents=True, exist_ok=True)
    stored.write_bytes(content)
    video = TrainingVideo(
        label_type="positive",
        original_filename="first.mp4",
        stored_filename="first.mp4",
        path="uploads/first.mp4",
        sha256=sha256,
        file_size=len(content),
        extension=".mp4",
        validation_status="valid",
        processing_status="READY",
    )
    db_session.add(video)
    db_session.commit()

    service = VideoService(db_session, test_settings)
    upload = UploadFile(filename="second.mp4", file=io.BytesIO(content))
    with pytest.raises(ConflictError):
        asyncio.run(service.register_training_video(upload, "negative"))
    assert db_session.query(TrainingVideo).count() == 1


def test_duplicate_video_restores_missing_file(db_session, test_settings) -> None:
    content = b"\x00\x00\x00\x18ftypmp42" + b"same-content"
    sha256 = hashlib.sha256(content).hexdigest()
    video = TrainingVideo(
        label_type="positive",
        original_filename="first.mp4",
        stored_filename="gone.mp4",
        path="uploads/gone.mp4",
        sha256=sha256,
        file_size=len(content),
        extension=".mp4",
        validation_status="valid",
        processing_status="READY",
    )
    db_session.add(video)
    db_session.commit()

    service = VideoService(db_session, test_settings)
    upload = UploadFile(filename="second.mp4", file=io.BytesIO(content))
    restored = asyncio.run(service.register_training_video(upload, "positive"))
    assert restored.id == video.id
    assert (test_settings.storage_root / restored.path).exists()


def test_feedback_upsert_and_segment_required(db_session, test_settings) -> None:
    version = _model_version(db_session)
    detection = _detection(db_session, test_settings, version.id)
    segment = DetectionSegment(
        detection_result_id=detection.id,
        segment_index=1,
        start_sec=1.0,
        end_sec=2.0,
        padded_start_sec=0.5,
        padded_end_sec=2.5,
        duration_sec=2.0,
        score=0.9,
        max_score=0.95,
        average_score=0.9,
        representative_timestamp_sec=1.5,
        start_frame_index=30,
        end_frame_index=60,
        status="detected",
        metadata_json="{}",
    )
    db_session.add(segment)
    db_session.commit()

    service = FeedbackService(db_session, test_settings)
    with pytest.raises(ValidationAppError):
        service.create_feedback(detection.id, "positive")

    first = service.create_feedback(detection.id, "positive", segment_id=segment.id)
    second = service.create_feedback(detection.id, "negative", segment_id=segment.id)
    assert second.id == first.id
    assert second.label == "negative"
    assert len(service.list_feedback(detection_id=detection.id)) == 1


def test_feature_job_rejects_invalid_interval(db_session, test_settings) -> None:
    video = TrainingVideo(
        label_type="positive",
        original_filename="a.mp4",
        stored_filename="a.mp4",
        path="uploads/a.mp4",
        sha256="b" * 64,
        file_size=10,
        extension=".mp4",
        validation_status="valid",
        processing_status="READY",
    )
    db_session.add(video)
    db_session.commit()
    service = FeatureService(db_session, test_settings)
    with pytest.raises(ValidationAppError):
        service.create_training_feature_job(video.id, frame_interval_sec=-1)
    with pytest.raises(ValidationAppError):
        service.create_training_feature_job(
            video.id, frame_interval_sec=float("nan")
        )
    assert db_session.query(Job).count() == 0


def _feature(db_session, test_settings, video, name, extractor) -> Feature:
    manifest_rel = f"features/{name}/manifest.json"
    manifest_path = test_settings.storage_root / manifest_rel
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    chunk_rel = f"features/{name}/features_000000.npy"
    np.save(
        test_settings.storage_root / chunk_rel,
        np.ones((2, 4), dtype=np.float32),
    )
    manifest_path.write_text(
        json.dumps(
            {
                "cache_key": name,
                "frame_count": 2,
                "chunks": [
                    {"path": chunk_rel, "shape": [2, 4], "dtype": "float32"}
                ],
            }
        ),
        encoding="utf-8",
    )
    feature = Feature(
        source_video_id=video.id,
        kind="training_frame_features",
        path=manifest_rel,
        dtype="float32",
        shape_json="[2, 4]",
        frame_interval_sec=1.0,
        extractor_json=json.dumps(extractor),
        cache_key=name,
        status="succeeded",
        frame_count=2,
        created_by_job_id=None,
    )
    db_session.add(feature)
    db_session.commit()
    return feature


def test_default_training_uses_latest_feature_per_video(
    db_session, test_settings
) -> None:
    video = TrainingVideo(
        label_type="positive",
        original_filename="a.mp4",
        stored_filename="a.mp4",
        path="uploads/a.mp4",
        sha256="c" * 64,
        file_size=10,
        extension=".mp4",
        validation_status="valid",
        processing_status="READY",
    )
    db_session.add(video)
    db_session.commit()
    _feature(db_session, test_settings, video, "old", {"model": "old"})
    latest = _feature(db_session, test_settings, video, "new", {"model": "new"})

    items = ModelService(db_session, test_settings)._collect_feature_set()
    assert [item.feature_id for item in items] == [latest.id]


def test_next_version_number_skips_orphan_directory(
    db_session, test_settings
) -> None:
    model = AiModel(name="m", description=None)
    db_session.add(model)
    db_session.commit()
    orphan = test_settings.models_dir / f"model_{model.id}" / "v1"
    orphan.mkdir(parents=True)
    service = ModelService(db_session, test_settings)
    assert service._next_version_number(model.id) == 2


def test_export_paths_are_unique_per_export(db_session, test_settings) -> None:
    version = _model_version(db_session)
    detection = _detection(db_session, test_settings, version.id)
    segment = DetectionSegment(
        detection_result_id=detection.id,
        segment_index=1,
        start_sec=1.0,
        end_sec=2.0,
        padded_start_sec=0.5,
        padded_end_sec=2.5,
        duration_sec=2.0,
        score=0.9,
        max_score=0.95,
        average_score=0.9,
        representative_timestamp_sec=1.5,
        start_frame_index=None,
        end_frame_index=None,
        status="detected",
        metadata_json="{}",
    )
    service = ExportService(db_session, test_settings)
    first = service._output_path(detection, segment, "copy", 1)
    second = service._output_path(detection, segment, "copy", 2)
    assert first != second


def test_safe_filename_truncates_long_names(test_settings) -> None:
    storage = StorageService(test_settings)
    name = storage.safe_filename("a" * 300 + ".mp4")
    assert len(name) <= 125
    assert name.endswith(".mp4")


def test_video_tools_status_reports_missing_tools(client, monkeypatch) -> None:
    monkeypatch.setattr(
        VideoToolsService,
        "all_statuses",
        lambda self: [
            VideoToolStatus(
                name="ffmpeg",
                configured_path=None,
                resolved_path=None,
                available=False,
                version=None,
                error="not_found",
            )
        ],
    )
    response = client.get("/api/v1/system/video-tools")
    assert response.status_code == 200
    assert response.json()["data"][0]["available"] is False


def test_list_limit_is_bounded(client) -> None:
    assert client.get("/api/v1/jobs?limit=-1").status_code == 422
    assert client.get("/api/v1/jobs?limit=100000").status_code == 422


def test_retry_twice_creates_one_job(client, db_session, monkeypatch) -> None:
    monkeypatch.setattr(
        "app.api.v1.jobs.run_model_training_job", lambda job_id: None
    )
    model = AiModel(name="m", description=None)
    db_session.add(model)
    db_session.commit()
    service = JobService(db_session)
    job = service.create_job(
        "model_training",
        {
            "model_id": model.id,
            "parent_version_id": None,
            "threshold": None,
            "feature_ids": None,
            "include_feedback": False,
            "feedback_ids": None,
        },
    )
    service.start(job.id, "working")
    service.fail(job.id, "ERR", "boom")

    first = client.post(f"/api/v1/jobs/{job.id}/retry")
    second = client.post(f"/api/v1/jobs/{job.id}/retry")
    assert first.status_code == 202
    assert second.status_code in {409, 422}
    assert db_session.query(Job).count() == 2


def _bulk_training_video(
    index: int,
    label_type: str = "positive",
    validation_status: str = "valid",
    processing_status: str = "READY",
) -> TrainingVideo:
    return TrainingVideo(
        label_type=label_type,
        original_filename=f"video-{index}.mp4",
        stored_filename=f"video-{index}.mp4",
        path=f"uploads/video-{index}.mp4",
        sha256=f"{index:064x}",
        file_size=10,
        extension=".mp4",
        validation_status=validation_status,
        processing_status=processing_status,
    )


def _bulk_feature(
    video_id: int, cache_key: str, frame_count: int = 3
) -> Feature:
    return Feature(
        source_video_id=video_id,
        kind="training_frame_features",
        path=f"features/{cache_key}/manifest.json",
        dtype="float32",
        shape_json=f"[{frame_count}, 4]",
        frame_interval_sec=1.0,
        extractor_json="{}",
        cache_key=cache_key,
        status="succeeded",
        frame_count=frame_count,
        created_by_job_id=None,
    )


def test_readiness_and_pagination_cover_beyond_first_pages(
    client, db_session
) -> None:
    videos = [
        _bulk_training_video(index, "positive" if index < 55 else "negative")
        for index in range(58)
    ]
    videos.extend(_bulk_training_video(index) for index in range(58, 60))
    db_session.add_all(videos)
    db_session.flush()
    features = []
    for video in videos[:58]:
        # An older, larger feature must not be counted: readiness uses
        # the latest succeeded feature per video, like training does.
        features.append(_bulk_feature(video.id, f"old-{video.id}", 100))
        features.append(_bulk_feature(video.id, f"new-{video.id}", 3))
    db_session.add_all(features)
    db_session.commit()

    response = client.get("/api/v1/training/readiness")
    assert response.status_code == 200
    summary = response.json()["data"]
    assert summary["positive_feature_count"] == 55
    assert summary["negative_feature_count"] == 3
    assert summary["positive_frame_count"] == 165
    assert summary["negative_frame_count"] == 9
    assert summary["usable_video_count"] == 58
    assert summary["total_feature_count"] == 116
    assert summary["missing_feature_video_count"] == 2
    assert summary["warnings"] == []

    first_videos = client.get("/api/v1/training/videos?limit=50").json()["data"]
    rest_videos = client.get(
        "/api/v1/training/videos?limit=50&offset=50"
    ).json()["data"]
    assert len(first_videos) == 50
    assert len(rest_videos) == 10
    assert {item["id"] for item in first_videos}.isdisjoint(
        item["id"] for item in rest_videos
    )

    first_features = client.get("/api/v1/training/features?limit=100").json()[
        "data"
    ]
    rest_features = client.get(
        "/api/v1/training/features?limit=100&offset=100"
    ).json()["data"]
    assert len(first_features) == 100
    assert len(rest_features) == 16
    assert {item["id"] for item in first_features}.isdisjoint(
        item["id"] for item in rest_features
    )


def test_bulk_missing_selects_targets_beyond_first_page(
    client, db_session, monkeypatch
) -> None:
    videos = [_bulk_training_video(index) for index in range(55)]
    videos.append(
        _bulk_training_video(100, validation_status="invalid")
    )
    videos.append(
        _bulk_training_video(101, processing_status="WARNING_OPENCV_UNREADABLE")
    )
    db_session.add_all(videos)
    db_session.flush()
    db_session.add_all(
        _bulk_feature(video.id, f"done-{video.id}") for video in videos[:54]
    )
    db_session.commit()
    monkeypatch.setattr(
        "app.services.feature_service.GpuService.require_cuda_available",
        lambda self: None,
    )
    monkeypatch.setattr(
        "app.api.v1.features.run_training_feature_job",
        lambda job_id: None,
    )

    response = client.post(
        "/api/v1/training/features/bulk-missing", json={}
    )

    assert response.status_code == 202
    data = response.json()["data"]
    assert data["requested_video_ids"] == [videos[54].id]
    assert len(data["jobs"]) == 1
    assert data["failures"] == []


def test_export_defaults_to_reencode() -> None:
    import inspect

    from app.schemas.export import ExportRequest

    assert ExportRequest(detection_id=1).mode == "reencode"
    default = inspect.signature(
        ExportService.create_export_job
    ).parameters["mode"].default
    assert default == "reencode"
