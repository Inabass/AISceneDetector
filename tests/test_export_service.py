import json

import pytest
from sqlalchemy.orm import Session

from app.core.errors import ValidationAppError
from app.models.detection import DetectionResult, DetectionSegment
from app.models.export import Export
from app.models.model import AiModel, ModelVersion
from app.services.export_service import ExportService
from app.services.video_tools_service import VideoToolsService


def _create_model_version(db_session: Session) -> ModelVersion:
    model = AiModel(name="export-test-model", description=None)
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


def _create_detection(
    db_session: Session,
    model_version_id: int,
    *,
    status: str = "succeeded",
    source_sha256: str = "d" * 64,
) -> DetectionResult:
    detection = DetectionResult(
        source_video_path="uploads/source.mp4",
        source_filename="source.mp4",
        source_sha256=source_sha256,
        file_size=1024,
        duration=10.0,
        fps=30.0,
        frame_count=300,
        width=1280,
        height=720,
        model_version_id=model_version_id,
        settings_json="{}",
        timeline_path="outputs/detections/detection_1/timeline.json",
        summary_json="{}",
        status=status,
        job_id=None,
    )
    db_session.add(detection)
    db_session.commit()
    return detection


def _create_segment(
    db_session: Session,
    detection_id: int,
    *,
    segment_index: int,
) -> DetectionSegment:
    segment = DetectionSegment(
        detection_result_id=detection_id,
        segment_index=segment_index,
        start_sec=float(segment_index),
        end_sec=float(segment_index + 1),
        padded_start_sec=float(segment_index) - 0.25,
        padded_end_sec=float(segment_index + 1) + 0.25,
        duration_sec=1.5,
        score=0.8,
        max_score=0.9,
        average_score=0.85,
        representative_timestamp_sec=float(segment_index) + 0.5,
        start_frame_index=segment_index * 30,
        end_frame_index=(segment_index + 1) * 30,
        status="detected",
        metadata_json="{}",
    )
    db_session.add(segment)
    db_session.commit()
    return segment


def _disable_video_tool_check(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(VideoToolsService, "require_available", lambda self: [])


def test_create_export_job_creates_queued_exports(
    db_session: Session,
    test_settings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _disable_video_tool_check(monkeypatch)
    version = _create_model_version(db_session)
    detection = _create_detection(db_session, version.id)
    first = _create_segment(db_session, detection.id, segment_index=1)
    second = _create_segment(db_session, detection.id, segment_index=2)
    service = ExportService(db_session, test_settings)

    job_id = service.create_export_job(
        detection_id=detection.id,
        segment_ids=[second.id, first.id],
        mode="reencode",
    )

    job = service.job_service.repository.get(job_id)
    assert job is not None
    assert job.type == "export"
    assert job.status == "queued"
    assert json.loads(job.params_json) == {
        "detection_id": detection.id,
        "segment_ids": [first.id, second.id],
        "mode": "reencode",
    }

    exports = db_session.query(Export).order_by(Export.id.asc()).all()
    assert len(exports) == 2
    assert [export.segment_id for export in exports] == [first.id, second.id]
    assert {export.mode for export in exports} == {"reencode"}
    assert {export.status for export in exports} == {"queued"}
    assert {export.job_id for export in exports} == {job_id}
    assert all(export.output_path is None for export in exports)
    assert all(export.thumbnail_path is None for export in exports)
    assert all(export.preview_path is None for export in exports)


def test_create_export_job_rejects_non_succeeded_detection(
    db_session: Session,
    test_settings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _disable_video_tool_check(monkeypatch)
    version = _create_model_version(db_session)
    detection = _create_detection(db_session, version.id, status="running")
    _create_segment(db_session, detection.id, segment_index=1)
    service = ExportService(db_session, test_settings)

    with pytest.raises(ValidationAppError) as exc_info:
        service.create_export_job(detection_id=detection.id)

    assert exc_info.value.error_code == "VALIDATION_ERROR"
    assert exc_info.value.detail == {
        "detection_id": detection.id,
        "status": "running",
    }


def test_create_export_job_rejects_segment_from_different_detection(
    db_session: Session,
    test_settings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _disable_video_tool_check(monkeypatch)
    version = _create_model_version(db_session)
    detection = _create_detection(db_session, version.id, source_sha256="e" * 64)
    other_detection = _create_detection(
        db_session,
        version.id,
        source_sha256="f" * 64,
    )
    other_segment = _create_segment(db_session, other_detection.id, segment_index=1)
    service = ExportService(db_session, test_settings)

    with pytest.raises(ValidationAppError) as exc_info:
        service.create_export_job(
            detection_id=detection.id,
            segment_ids=[other_segment.id],
        )

    assert exc_info.value.error_code == "VALIDATION_ERROR"
    assert exc_info.value.detail == {
        "missing_segment_ids": [other_segment.id],
        "detection_id": detection.id,
    }
