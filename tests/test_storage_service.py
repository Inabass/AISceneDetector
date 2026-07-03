import pytest

from app.core.errors import ValidationAppError
from app.services.storage_service import StorageService


def test_safe_filename_removes_windows_unsafe_characters(test_settings) -> None:
    service = StorageService(test_settings)

    assert service.safe_filename("CON.MP4") == "CON_file.mp4"
    assert service.safe_filename('bad:name*video.MOV') == "bad_name_video.mov"
    assert service.safe_filename("   .  ") == "uploaded_video"


def test_resolve_storage_path_rejects_absolute_and_traversal(test_settings) -> None:
    service = StorageService(test_settings)

    with pytest.raises(ValidationAppError):
        service.resolve_storage_path("/tmp/outside.mp4")

    with pytest.raises(ValidationAppError):
        service.resolve_storage_path("../outside.mp4")


def test_relative_path_roundtrip_stays_under_storage_root(test_settings) -> None:
    service = StorageService(test_settings)
    path = test_settings.upload_dir / "sample.mp4"

    assert service.relative_path(path) == "uploads/sample.mp4"
    assert service.resolve_storage_path("uploads/sample.mp4") == path.resolve()
