import pytest

from app.core.errors import ValidationAppError
from app.services.settings_service import SettingsService


def test_set_editable_persists_database_value(db_session, test_settings) -> None:
    service = SettingsService(db_session, test_settings)

    values = service.set_editable({"default_training_batch_size": 32})

    stored = {item["key"]: item for item in values}
    assert stored["default_training_batch_size"]["value"] == 32
    assert stored["default_training_batch_size"]["source"] == "database"
    assert service.get_effective("default_training_batch_size", 64) == 32


def test_set_editable_rejects_unknown_key(db_session, test_settings) -> None:
    service = SettingsService(db_session, test_settings)

    with pytest.raises(ValidationAppError) as exc_info:
        service.set_editable({"database_url": "sqlite:///bad.db"})

    assert exc_info.value.error_code == "VALIDATION_ERROR"
    assert exc_info.value.detail == {"key": "database_url"}


def test_set_editable_rejects_out_of_range_value(db_session, test_settings) -> None:
    service = SettingsService(db_session, test_settings)

    with pytest.raises(ValidationAppError) as exc_info:
        service.set_editable({"default_detection_batch_size": 0})

    assert exc_info.value.detail["key"] == "default_detection_batch_size"
    assert exc_info.value.detail["min"] == 1
