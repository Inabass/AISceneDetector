import pytest

from app.core.errors import ValidationAppError
from app.models.job import Job
from app.models.training_video import TrainingVideo
from app.services.feature_service import FeatureService


def _training_video(
    *,
    processing_status: str = "READY",
    validation_status: str = "valid",
) -> TrainingVideo:
    return TrainingVideo(
        label_type="positive",
        original_filename="source.mp4",
        stored_filename="source.mp4",
        path="uploads/source.mp4",
        sha256="a" * 64,
        file_size=1024,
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
        validation_status=validation_status,
        processing_status=processing_status,
        validation_error=None,
        duplicate_of_video_id=None,
    )


def test_feature_job_rejects_opencv_unreadable_video(
    db_session,
    test_settings,
) -> None:
    video = _training_video(processing_status="WARNING_OPENCV_UNREADABLE")
    db_session.add(video)
    db_session.commit()

    service = FeatureService(db_session, test_settings)

    with pytest.raises(ValidationAppError) as exc_info:
        service.create_training_feature_job(video.id)

    assert exc_info.value.error_code == "VALIDATION_ERROR"
    assert exc_info.value.message == "Training video is not readable by OpenCV."
    assert exc_info.value.detail == {
        "video_id": video.id,
        "processing_status": "WARNING_OPENCV_UNREADABLE",
    }
    assert db_session.query(Job).count() == 0


def test_feature_job_rejects_non_ready_video_before_gpu_check(
    db_session,
    test_settings,
) -> None:
    video = _training_video(processing_status="INVALID")
    db_session.add(video)
    db_session.commit()

    service = FeatureService(db_session, test_settings)

    with pytest.raises(ValidationAppError) as exc_info:
        service.create_training_feature_job(video.id)

    assert exc_info.value.error_code == "VALIDATION_ERROR"
    assert exc_info.value.message == "Training video is not ready for feature extraction."
    assert exc_info.value.detail == {
        "video_id": video.id,
        "processing_status": "INVALID",
    }
    assert db_session.query(Job).count() == 0
