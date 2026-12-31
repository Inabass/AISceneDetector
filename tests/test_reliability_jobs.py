import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

from app.core.errors import ConflictError, ValidationAppError
from app.models.detection import DetectionResult, DetectionSegment
from app.models.export import Export
from app.models.job import Job
from app.models.model import AiModel, ModelVersion
from app.services.export_service import ExportCancelledError, ExportService
from app.services.job_service import JobService
from app.services.model_service import ModelService, TrainingFeatureItem
from app.services.video_tools_service import VideoToolsService


class _FakeProcess:
    def __init__(self) -> None:
        self.returncode = None
        self.terminated = False
        self.killed = False
        self.communicate_calls = 0

    def communicate(self, timeout=None):
        self.communicate_calls += 1
        if not self.terminated and not self.killed:
            raise subprocess.TimeoutExpired("ffmpeg", timeout)
        self.returncode = -15
        return "", ""

    def poll(self):
        return self.returncode

    def terminate(self) -> None:
        self.terminated = True

    def kill(self) -> None:
        self.killed = True


def test_ffmpeg_cancel_terminates_process(
    db_session, test_settings, monkeypatch
) -> None:
    process = _FakeProcess()
    monkeypatch.setattr(
        "app.services.export_service.subprocess.Popen",
        lambda *args, **kwargs: process,
    )
    service = ExportService(db_session, test_settings)

    class Cancelled:
        def is_cancel_requested(self, job_id):
            return True

    with pytest.raises(ExportCancelledError):
        service._run_ffmpeg(["ffmpeg"], 1, Cancelled())
    assert process.terminated is True


def test_ffmpeg_timeout_terminates_process(
    db_session, test_settings, monkeypatch
) -> None:
    process = _FakeProcess()
    monkeypatch.setattr(
        "app.services.export_service.subprocess.Popen",
        lambda *args, **kwargs: process,
    )
    service = ExportService(db_session, test_settings)

    with pytest.raises(ValidationAppError) as exc_info:
        service._run_ffmpeg(["ffmpeg"], timeout_sec=0.01)
    assert exc_info.value.message == "ffmpeg export timed out."
    assert process.terminated is True


def _model_version(db_session, model, version):
    row = ModelVersion(
        model_id=model.id,
        version=version,
        parent_version_id=None,
        status="ready",
        artifact_path=f"models/model_{model.id}/{version}/model.npz",
        feature_set_path=f"models/model_{model.id}/{version}/feature_set.json",
        thresholds_json="{}",
        metrics_json="{}",
        extractor_json="{}",
        matcher_json="{}",
        cluster_json="{}",
        classifier_json="{}",
        created_by_job_id=None,
    )
    db_session.add(row)
    db_session.commit()
    db_session.refresh(row)
    return row


def test_export_cancel_during_ffmpeg_cancels_and_removes_partial(
    db_session, test_settings, monkeypatch
) -> None:
    monkeypatch.setattr(VideoToolsService, "require_available", lambda self: [])
    model = AiModel(name="export-cancel-model")
    db_session.add(model)
    db_session.flush()
    version = _model_version(db_session, model, "v1")
    detection = DetectionResult(
        source_video_path="uploads/source.mp4",
        source_filename="source.mp4",
        source_sha256="d" * 64,
        file_size=1024,
        duration=10.0,
        fps=30.0,
        frame_count=300,
        width=1280,
        height=720,
        model_version_id=version.id,
        settings_json="{}",
        timeline_path="outputs/detections/detection_1/timeline.json",
        summary_json="{}",
        status="succeeded",
        job_id=None,
    )
    db_session.add(detection)
    db_session.flush()
    segment = DetectionSegment(
        detection_result_id=detection.id,
        segment_index=1,
        start_sec=1.0,
        end_sec=2.0,
        padded_start_sec=0.75,
        padded_end_sec=2.25,
        duration_sec=1.5,
        score=0.8,
        max_score=0.9,
        average_score=0.85,
        representative_timestamp_sec=1.5,
        start_frame_index=30,
        end_frame_index=60,
        status="detected",
        metadata_json="{}",
    )
    db_session.add(segment)
    db_session.commit()

    service = ExportService(db_session, test_settings)
    job_id = service.create_export_job(detection.id, [segment.id])

    def cancel_ffmpeg(command, job_id_arg, job_service):
        Path(command[-1]).write_bytes(b"partial")
        raise ExportCancelledError()

    monkeypatch.setattr(service, "_run_ffmpeg", cancel_ffmpeg)
    monkeypatch.setattr(
        service,
        "_ffmpeg_command",
        lambda **kwargs: ["ffmpeg", str(kwargs["output_path"])],
    )
    service.run_export_job(job_id)

    db_session.expire_all()
    job = db_session.get(Job, job_id)
    export = db_session.query(Export).one()
    assert job.status == "cancelled"
    assert export.status == "cancelled"
    assert not list(test_settings.outputs_dir.rglob("*.mp4"))


def test_model_training_claim_blocks_concurrent_create(
    db_session, test_settings, monkeypatch
) -> None:
    service = ModelService(db_session, test_settings)
    model = service.create_model("claim-model")
    first_job_id = service.create_training_job(model.id)
    db_session.expire_all()
    assert db_session.get(AiModel, model.id).training_job_id == first_job_id

    # Simulate the race where both requests passed the earlier
    # active-job check: the atomic claim must still reject the second.
    monkeypatch.setattr(
        service, "_ensure_no_active_training_job", lambda model_id: None
    )
    with pytest.raises(ConflictError):
        service.create_training_job(model.id)
    assert db_session.query(Job).filter_by(type="model_training").count() == 1


def test_interrupted_training_recovery_releases_claim(
    db_session, test_settings
) -> None:
    service = ModelService(db_session, test_settings)
    model = service.create_model("recovery-model")
    job_id = service.create_training_job(model.id)

    recovered = JobService(db_session).recover_interrupted_jobs()

    assert recovered == [job_id]
    db_session.expire_all()
    assert db_session.get(Job, job_id).status == "failed"
    assert db_session.get(AiModel, model.id).training_job_id is None


def test_rollback_during_training_is_not_overwritten(
    db_session, test_settings, monkeypatch
) -> None:
    service = ModelService(db_session, test_settings)
    model = service.create_model("rollback-model")
    v1 = _model_version(db_session, model, "v1")
    v2 = _model_version(db_session, model, "v2")
    model.active_version_id = v1.id
    db_session.commit()

    job_id = service.create_training_job(model.id)
    # User rolls back while training is queued/running.
    service.rollback(model.id, v2.id)

    item = TrainingFeatureItem(
        source_kind="training_video",
        label_type="positive",
        path="features/fake/manifest.json",
        frame_count=1,
        cache_key="fake",
        extractor_json="{}",
        feature_id=1,
        source_video_id=1,
        sha256="a" * 64,
    )
    monkeypatch.setattr(
        service, "_collect_feature_set", lambda *args, **kwargs: [item]
    )
    monkeypatch.setattr(
        service, "_validate_extractor_compatibility", lambda features: {}
    )
    monkeypatch.setattr(
        service,
        "_centroid",
        lambda items: (np.ones(4, dtype=np.float32), 1),
    )
    monkeypatch.setattr(
        service,
        "_score_stats",
        lambda items, centroid: {"count": 1, "mean": 1.0, "std": 0.0},
    )

    def write_artifacts(*, temp_dir, **kwargs):
        artifact = temp_dir / "model.npz"
        feature_set = temp_dir / "feature_set.json"
        artifact.write_bytes(b"fake")
        feature_set.write_text("{}")
        payload = {
            "thresholds": {"positive": 0.5},
            "metrics": {},
            "matcher": {},
            "cluster": {},
            "classifier": {},
        }
        return artifact, feature_set, payload

    monkeypatch.setattr(service, "_write_artifacts", write_artifacts)
    service.run_model_training_job(job_id)

    db_session.expire_all()
    refreshed = db_session.get(AiModel, model.id)
    job = db_session.get(Job, job_id)
    versions = (
        db_session.query(ModelVersion)
        .filter_by(model_id=model.id)
        .order_by(ModelVersion.id)
        .all()
    )
    assert job.status == "succeeded"
    assert [version.version for version in versions] == ["v1", "v2", "v3"]
    assert refreshed.active_version_id == v2.id
    assert refreshed.training_job_id is None
    assert json.loads(job.checkpoint_json)["active_version_changed"] is False


def test_job_cancel_ui_and_poll_timeout_are_present() -> None:
    html = (
        Path(__file__).resolve().parents[1] / "app" / "web" / "index.html"
    ).read_text(encoding="utf-8")
    assert 'id="cancelJob"' in html
    assert "data-cancel-job" in html
    assert "/cancel`" in html
    assert "JOB_POLL_TIMEOUT_MS" in html
    assert "完了待ちをタイムアウト" in html
