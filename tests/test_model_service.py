import json

import pytest

from app.core.errors import ConflictError, ValidationAppError
from app.models.model import ModelVersion
from app.services.model_service import ModelService


def test_model_training_job_stores_normalized_params(
    db_session,
    test_settings,
) -> None:
    service = ModelService(db_session, test_settings)
    model = service.create_model("sample-model", "first model")

    parent = ModelVersion(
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
    db_session.add(parent)
    db_session.commit()

    job_id = service.create_training_job(
        model_id=model.id,
        parent_version_id=parent.id,
        threshold=0.7,
        feature_ids=[3, 1, 3],
        include_feedback=False,
    )

    job = service.job_service.repository.get(job_id)
    assert job is not None
    assert job.type == "model_training"
    assert job.status == "queued"
    params = json.loads(job.params_json)
    assert params == {
        "model_id": model.id,
        "parent_version_id": parent.id,
        "threshold": 0.7,
        "feature_ids": [1, 3],
        "include_feedback": False,
        "feedback_ids": None,
        "base_active_version_id": None,
    }


def test_model_training_rejects_empty_feature_id_list(
    db_session,
    test_settings,
) -> None:
    service = ModelService(db_session, test_settings)
    model = service.create_model("sample-model")

    with pytest.raises(ValidationAppError) as exc_info:
        service.create_training_job(model_id=model.id, feature_ids=[])

    assert exc_info.value.error_code == "VALIDATION_ERROR"
    assert "feature_ids" in exc_info.value.message


def test_model_training_rejects_feedback_ids_without_include_feedback(
    db_session,
    test_settings,
) -> None:
    service = ModelService(db_session, test_settings)
    model = service.create_model("sample-model")

    with pytest.raises(ValidationAppError) as exc_info:
        service.create_training_job(
            model_id=model.id,
            include_feedback=False,
            feedback_ids=[2, 1],
        )

    assert exc_info.value.error_code == "VALIDATION_ERROR"
    assert "include_feedback=true" in exc_info.value.message


def test_model_training_rejects_second_active_job_for_same_model(
    db_session,
    test_settings,
) -> None:
    service = ModelService(db_session, test_settings)
    model = service.create_model("sample-model")
    first_job_id = service.create_training_job(model_id=model.id)

    with pytest.raises(ConflictError) as exc_info:
        service.create_training_job(model_id=model.id)

    assert exc_info.value.error_code == "CONFLICT"
    assert exc_info.value.detail == {
        "model_id": model.id,
        "job_id": first_job_id,
        "status": "queued",
    }
