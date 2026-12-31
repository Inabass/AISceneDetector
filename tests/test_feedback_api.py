from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from app.models.detection import DetectionResult, DetectionSegment
from app.models.model import AiModel, ModelVersion


def _create_model_version(db_session: Session) -> ModelVersion:
    model = AiModel(name="test-model", description="for feedback tests")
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
    source_sha256: str = "a" * 64,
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
        status="succeeded",
        job_id=None,
    )
    db_session.add(detection)
    db_session.commit()
    return detection


def _create_segment(
    db_session: Session,
    detection_id: int,
    *,
    segment_index: int = 1,
) -> DetectionSegment:
    segment = DetectionSegment(
        detection_result_id=detection_id,
        segment_index=segment_index,
        start_sec=1.0,
        end_sec=2.0,
        padded_start_sec=0.5,
        padded_end_sec=2.5,
        duration_sec=2.0,
        score=0.82,
        max_score=0.91,
        average_score=0.85,
        representative_timestamp_sec=1.5,
        start_frame_index=30,
        end_frame_index=60,
        status="detected",
        metadata_json="{}",
    )
    db_session.add(segment)
    db_session.commit()
    return segment


def test_create_and_list_segment_feedback(
    client: TestClient,
    db_session: Session,
) -> None:
    version = _create_model_version(db_session)
    detection = _create_detection(db_session, version.id)
    segment = _create_segment(db_session, detection.id)

    response = client.post(
        "/api/v1/feedback",
        json={
            "detection_id": detection.id,
            "segment_id": segment.id,
            "label": "positive",
            "memo": "good match",
            "source": "test",
        },
    )

    assert response.status_code == 201
    body = response.json()
    assert body["error"] is None
    data = body["data"]
    assert data["detection_result_id"] == detection.id
    assert data["segment_id"] == segment.id
    assert data["model_version_id"] == version.id
    assert data["label"] == "positive"
    assert data["source"] == "test"
    assert data["memo"] == "good match"
    # Raw scene range, not the padded export range.
    assert data["start_sec"] == 1.0
    assert data["end_sec"] == 2.0
    assert data["score"] == 0.82
    assert data["metadata"]["segment_index"] == 1
    assert data["metadata"]["source_sha256"] == detection.source_sha256

    list_response = client.get(f"/api/v1/feedback?detection_id={detection.id}")
    assert list_response.status_code == 200
    list_body = list_response.json()
    assert list_body["error"] is None
    assert [item["id"] for item in list_body["data"]] == [data["id"]]


def test_feedback_rejects_unknown_label(client: TestClient, db_session: Session) -> None:
    version = _create_model_version(db_session)
    detection = _create_detection(db_session, version.id)

    response = client.post(
        "/api/v1/feedback",
        json={"detection_id": detection.id, "label": "maybe"},
    )

    assert response.status_code == 422
    body = response.json()
    assert body["data"] is None
    assert body["error"]["error_code"] == "REQUEST_VALIDATION_ERROR"
    assert body["error"]["recoverable"] is True
    assert "request_id" in body["error"]


def test_feedback_rejects_segment_from_different_detection(
    client: TestClient,
    db_session: Session,
) -> None:
    version = _create_model_version(db_session)
    detection = _create_detection(db_session, version.id, source_sha256="b" * 64)
    other_detection = _create_detection(
        db_session,
        version.id,
        source_sha256="c" * 64,
    )
    other_segment = _create_segment(db_session, other_detection.id, segment_index=2)

    response = client.post(
        "/api/v1/feedback",
        json={
            "detection_id": detection.id,
            "segment_id": other_segment.id,
            "label": "negative",
        },
    )

    assert response.status_code == 422
    body = response.json()
    assert body["data"] is None
    assert body["error"]["error_code"] == "VALIDATION_ERROR"
    assert body["error"]["detail"] == {
        "detection_id": detection.id,
        "segment_id": other_segment.id,
    }
