import json

from app.services.job_service import JobService


def test_job_lifecycle_succeeds_with_checkpoint(db_session) -> None:
    service = JobService(db_session)

    job = service.create_job("dummy", {"value": 1})
    assert job.status == "queued"
    assert job.progress == 0
    assert json.loads(job.params_json) == {"value": 1}

    service.start(job.id, "working")
    service.update_progress(job.id, 150, "almost_done")
    service.succeed(job.id, {"done": True})

    db_session.refresh(job)
    assert job.status == "succeeded"
    assert job.progress == 100
    assert job.current_step == "succeeded"
    assert json.loads(job.checkpoint_json) == {"done": True}
    assert job.started_at is not None
    assert job.finished_at is not None


def test_job_cancel_request_and_cancel_checkpoint(db_session) -> None:
    service = JobService(db_session)
    job = service.create_job("dummy", {})

    service.start(job.id, "running")
    service.request_cancel(job.id)

    assert service.is_cancel_requested(job.id) is True

    service.cancel(job.id, {"processed": 3})
    db_session.refresh(job)
    assert job.status == "cancelled"
    assert job.current_step == "cancelled"
    assert json.loads(job.checkpoint_json) == {"processed": 3}
    assert job.finished_at is not None


def test_job_progress_is_clamped(db_session) -> None:
    service = JobService(db_session)
    job = service.create_job("dummy", {})

    service.update_progress(job.id, -10, "low")
    db_session.refresh(job)
    assert job.progress == 0

    service.update_progress(job.id, 101, "high")
    db_session.refresh(job)
    assert job.progress == 100


def test_job_logs_are_persisted_in_order(db_session) -> None:
    service = JobService(db_session)
    job = service.create_job("dummy", {})

    service.log(job.id, "info", "first", "started", {"a": 1})
    service.log(job.id, "warning", "second", "continued")

    logs = service.repository.list_logs(job.id)
    assert [log.level for log in logs] == ["info", "warning"]
    assert [log.step for log in logs] == ["first", "second"]
    assert json.loads(logs[0].details_json) == {"a": 1}
    assert logs[1].details_json is None
