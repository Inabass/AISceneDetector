import json

from app.models.feature import Feature
from app.models.training_video import TrainingVideo


def _training_video(label_type: str, filename: str, sha256: str) -> TrainingVideo:
    return TrainingVideo(
        label_type=label_type,
        original_filename=filename,
        stored_filename=filename,
        path=f"uploads/{filename}",
        sha256=sha256,
        file_size=100,
        extension=".mp4",
        duration=10.0,
        fps=30.0,
        frame_count=300,
        width=1280,
        height=720,
        codec="h264",
        pixel_format="yuv420p",
        bitrate=1000,
        rotation=None,
        stream_count=1,
        has_audio=False,
        metadata_json="{}",
        opencv_metadata_json="{}",
        validation_status="valid",
        processing_status="READY",
        validation_error=None,
        duplicate_of_video_id=None,
    )


def _training_video_with_status(
    label_type: str,
    filename: str,
    sha256: str,
    processing_status: str,
) -> TrainingVideo:
    video = _training_video(label_type, filename, sha256)
    video.processing_status = processing_status
    return video


def _feature(video_id: int, cache_key: str, status: str = "succeeded") -> Feature:
    return Feature(
        source_video_id=video_id,
        kind="training_frame_features",
        path=f"features/training_video_{video_id}/{cache_key}/manifest.json",
        dtype="float16",
        shape_json=json.dumps([5, 512]),
        frame_interval_sec=1.0,
        extractor_json=json.dumps(
            {
                "extractor": "openclip",
                "model_name": "ViT-B-32",
                "pretrained": "test",
            },
            ensure_ascii=True,
        ),
        cache_key=cache_key,
        status=status,
        frame_count=5,
        created_by_job_id=None,
    )


def test_list_training_features_returns_metadata_only(client, db_session) -> None:
    video = _training_video("positive", "positive.mp4", "a" * 64)
    db_session.add(video)
    db_session.commit()
    db_session.refresh(video)
    db_session.add(_feature(video.id, "cache-a"))
    db_session.commit()

    response = client.get("/api/v1/training/features")

    assert response.status_code == 200
    payload = response.json()
    assert payload["error"] is None
    assert len(payload["data"]) == 1
    feature = payload["data"][0]
    assert feature["source_video_id"] == video.id
    assert feature["path"].endswith("/manifest.json")
    assert feature["shape"] == [5, 512]
    assert feature["extractor"]["extractor"] == "openclip"
    assert "chunks" not in feature
    assert "vectors" not in feature


def test_list_training_features_filters_by_video_id(client, db_session) -> None:
    first = _training_video("positive", "first.mp4", "b" * 64)
    second = _training_video("negative", "second.mp4", "c" * 64)
    db_session.add_all([first, second])
    db_session.commit()
    db_session.refresh(first)
    db_session.refresh(second)
    db_session.add_all([
        _feature(first.id, "cache-first"),
        _feature(second.id, "cache-second"),
    ])
    db_session.commit()

    response = client.get(f"/api/v1/training/features?video_id={second.id}")

    assert response.status_code == 200
    payload = response.json()
    assert [item["source_video_id"] for item in payload["data"]] == [second.id]
    assert payload["data"][0]["cache_key"] == "cache-second"


def test_bulk_feature_jobs_create_jobs_and_report_failures(
    client,
    db_session,
    monkeypatch,
) -> None:
    ready = _training_video("positive", "ready.mp4", "d" * 64)
    unreadable = _training_video_with_status(
        "positive",
        "unreadable.mp4",
        "e" * 64,
        "WARNING_OPENCV_UNREADABLE",
    )
    db_session.add_all([ready, unreadable])
    db_session.commit()
    db_session.refresh(ready)
    db_session.refresh(unreadable)
    monkeypatch.setattr(
        "app.services.feature_service.GpuService.require_cuda_available",
        lambda self: None,
    )
    monkeypatch.setattr(
        "app.api.v1.features.run_training_feature_job",
        lambda job_id: None,
    )

    response = client.post(
        "/api/v1/training/features/bulk",
        json={
            "video_ids": [unreadable.id, ready.id, ready.id],
            "frame_interval_sec": 1.0,
            "batch_size": 16,
        },
    )

    assert response.status_code == 202
    payload = response.json()
    assert payload["error"] is None
    assert len(payload["data"]["jobs"]) == 1
    job = payload["data"]["jobs"][0]
    assert job["type"] == "training_feature_extraction"
    assert job["status"] == "queued"
    assert len(payload["data"]["failures"]) == 1
    failure = payload["data"]["failures"][0]
    assert failure["video_id"] == unreadable.id
    assert failure["error_code"] == "VALIDATION_ERROR"
    assert failure["message"] == "Training video is not readable by OpenCV."
