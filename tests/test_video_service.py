import asyncio
from io import BytesIO
from pathlib import Path

import pytest
from sqlalchemy.orm import Session
from starlette.datastructures import UploadFile

from app.core.errors import ValidationAppError
from app.core.video.metadata import VideoMetadata
from app.models.training_video import TrainingVideo
from app.services.video_service import VideoService


def _upload(filename: str, content: bytes) -> UploadFile:
    return UploadFile(file=BytesIO(content), filename=filename)


def _video_content(suffix: bytes = b"") -> bytes:
    return b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom" + suffix


def _metadata(
    *,
    opencv_status: str = "ok",
) -> VideoMetadata:
    opencv = {"status": opencv_status}
    if opencv_status == "unavailable":
        opencv["message"] = "OpenCV cannot read this video."
    return VideoMetadata(
        duration=12.5,
        fps=29.97,
        frame_count=375,
        width=1280,
        height=720,
        codec="h264",
        pixel_format="yuv420p",
        bitrate=1_000_000,
        rotation=None,
        stream_count=2,
        has_audio=True,
        raw={"format": {"duration": "12.5"}},
        opencv=opencv,
    )


def test_register_training_video_stores_relative_path(
    db_session: Session,
    test_settings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = VideoService(db_session, test_settings)
    monkeypatch.setattr(service, "_probe_with_opencv_aux", lambda path: _metadata())

    video = asyncio.run(
        service.register_training_video(
            _upload("sample.mp4", _video_content(b"normal")),
            "positive",
        )
    )

    assert video.id is not None
    assert video.label_type == "positive"
    assert video.original_filename == "sample.mp4"
    assert video.extension == ".mp4"
    assert video.validation_status == "valid"
    assert video.processing_status == "READY"
    assert video.validation_error is None
    assert video.duration == 12.5
    assert video.fps == 29.97
    assert video.frame_count == 375
    assert video.path.startswith("uploads/")
    assert not Path(video.path).is_absolute()
    assert (test_settings.storage_root / video.path).exists()


def test_register_training_video_returns_existing_row_for_duplicate_sha256(
    db_session: Session,
    test_settings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = VideoService(db_session, test_settings)
    monkeypatch.setattr(service, "_probe_with_opencv_aux", lambda path: _metadata())
    content = _video_content(b"same-content")

    first = asyncio.run(
        service.register_training_video(_upload("first.mp4", content), "positive")
    )
    duplicate = asyncio.run(
        service.register_training_video(_upload("second.mp4", content), "negative")
    )

    assert duplicate.id == first.id
    assert getattr(duplicate, "_duplicated_response") is True
    assert getattr(duplicate, "_duplicate_source_video_id") == first.id
    assert db_session.query(TrainingVideo).count() == 1
    assert list(test_settings.uploads_dir.glob("*second*")) == []


def test_register_training_video_marks_opencv_unreadable_warning(
    db_session: Session,
    test_settings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = VideoService(db_session, test_settings)
    monkeypatch.setattr(
        service,
        "_probe_with_opencv_aux",
        lambda path: _metadata(opencv_status="unavailable"),
    )

    video = asyncio.run(
        service.register_training_video(
            _upload("opencv-unreadable.mp4", _video_content(b"opencv")),
            "positive",
        )
    )

    assert video.processing_status == "WARNING_OPENCV_UNREADABLE"
    assert video.validation_error == "OpenCV cannot read this video."


def test_register_training_video_rejects_text_like_file(
    db_session: Session,
    test_settings,
) -> None:
    service = VideoService(db_session, test_settings)

    with pytest.raises(ValidationAppError) as exc_info:
        asyncio.run(
            service.register_training_video(
                _upload("fake.mp4", b"this is not a video file\n" * 8),
                "positive",
            )
        )

    assert exc_info.value.error_code == "VALIDATION_ERROR"
    assert "does not look like a video" in exc_info.value.message
    assert db_session.query(TrainingVideo).count() == 0
    assert list(test_settings.uploads_dir.glob("*fake*")) == []
