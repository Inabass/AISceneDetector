import json
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import update
from sqlalchemy.orm import Session

from app.db.unit_of_work import UnitOfWork
from app.models.detection import DetectionResult
from app.models.export import Export
from app.models.job import Job, JobLog
from app.models.model import AiModel
from app.repositories.job_repository import JobRepository

ACTIVE_STATUSES = ("queued", "running", "cancel_requested", "retrying")
TERMINAL_STATUSES = ("succeeded", "failed", "cancelled")


class JobService:
    def __init__(self, db: Session) -> None:
        self.db = db
        self.repository = JobRepository(db)

    def create_job(
        self,
        job_type: str,
        params: dict[str, Any],
        *,
        commit: bool = True,
    ) -> Job:
        job = Job(
            type=job_type,
            status="queued",
            progress=0,
            current_step="queued",
            params_json=json.dumps(params, ensure_ascii=True),
        )
        self.repository.add(job)
        self.db.flush()
        if commit:
            self.db.commit()
            self.db.refresh(job)
        return job

    def start(self, job_id: int, step: str) -> bool:
        """Move a queued job to running.

        Returns False when the job must not run: it was cancelled before
        starting, is already running (duplicate runner), or is terminal.
        A cancel requested before start is finalized to ``cancelled`` here
        instead of being overwritten back to ``running``.
        """
        started = self._transition(
            job_id,
            ("queued", "retrying"),
            status="running",
            current_step=step,
            started_at=datetime.now(timezone.utc),
            finished_at=None,
            error_code=None,
            error_message=None,
        )
        if started:
            return True
        self._transition(
            job_id,
            ("cancel_requested",),
            status="cancelled",
            current_step="cancelled",
            finished_at=datetime.now(timezone.utc),
        )
        return False

    def update_progress(self, job_id: int, progress: int, step: str) -> None:
        self._transition(
            job_id,
            ("queued", "retrying", "running", "cancel_requested"),
            progress=max(0, min(progress, 100)),
            current_step=step,
        )

    def update_checkpoint(self, job_id: int, checkpoint: dict[str, Any]) -> None:
        self._transition(
            job_id,
            ACTIVE_STATUSES,
            checkpoint_json=json.dumps(checkpoint, ensure_ascii=True),
        )

    def request_cancel(self, job_id: int) -> None:
        self._require_job(job_id)
        now = datetime.now(timezone.utc)
        # A queued job has no runner to observe the request yet, so cancel
        # it immediately. The scheduled runner will see a terminal state
        # in start() and do nothing.
        if self._transition(
            job_id,
            ("queued", "retrying"),
            status="cancelled",
            current_step="cancelled",
            finished_at=now,
        ):
            return
        self._transition(
            job_id,
            ("running",),
            status="cancel_requested",
            current_step="cancel_requested",
        )

    def is_cancel_requested(self, job_id: int) -> bool:
        self.db.expire_all()
        job = self._require_job(job_id)
        return job.status == "cancel_requested"

    def cancel(self, job_id: int, checkpoint: dict[str, Any] | None = None) -> None:
        self._transition(
            job_id,
            ACTIVE_STATUSES,
            status="cancelled",
            current_step="cancelled",
            checkpoint_json=json.dumps(checkpoint or {}, ensure_ascii=True),
            finished_at=datetime.now(timezone.utc),
        )

    def succeed(self, job_id: int, checkpoint: dict[str, Any] | None = None) -> None:
        checkpoint_json = json.dumps(checkpoint or {}, ensure_ascii=True)
        if self._transition(
            job_id,
            ("running", "queued", "retrying"),
            status="succeeded",
            progress=100,
            current_step="succeeded",
            checkpoint_json=checkpoint_json,
            finished_at=datetime.now(timezone.utc),
        ):
            return
        # A cancel requested near the end wins over success so the job
        # does not silently flip from cancel_requested to succeeded.
        self._transition(
            job_id,
            ("cancel_requested",),
            status="cancelled",
            current_step="cancelled",
            checkpoint_json=checkpoint_json,
            finished_at=datetime.now(timezone.utc),
        )

    def fail(self, job_id: int, error_code: str, message: str) -> None:
        if self._transition(
            job_id,
            ("running", "queued", "retrying"),
            status="failed",
            error_code=error_code,
            error_message=message,
            current_step="failed",
            finished_at=datetime.now(timezone.utc),
        ):
            return
        self._transition(
            job_id,
            ("cancel_requested",),
            status="cancelled",
            current_step="cancelled",
            finished_at=datetime.now(timezone.utc),
        )

    def claim_retry(self, job_id: int) -> str | None:
        """Atomically claim a failed/cancelled job for one retry.

        Returns the original status on success (for reverting if creating
        the retry job fails), or None when another retry already claimed
        it or the job is not retryable.
        """
        self.db.expire_all()
        job = self._require_job(job_id)
        original_status = job.status
        if original_status not in {"failed", "cancelled"}:
            return None
        if self._transition(
            job_id,
            (original_status,),
            status="retrying",
            current_step="retrying",
        ):
            return original_status
        return None

    def revert_retry_claim(self, job_id: int, original_status: str) -> None:
        self._transition(
            job_id,
            ("retrying",),
            status=original_status,
            current_step=original_status,
        )

    def recover_interrupted_jobs(self) -> list[int]:
        """Fail jobs left active by a previous process.

        Jobs run in-process via BackgroundTasks, so anything still active
        at startup will never run again. Failing them (instead of leaving
        them queued/running forever) makes them retryable and unblocks
        guards that reject new work while a job is active. This assumes a
        single server process, which matches the local-only design.
        """
        self.db.expire_all()
        interrupted = [
            job
            for job in self.db.query(Job)
            .filter(Job.status.in_(ACTIVE_STATUSES))
            .all()
        ]
        if not interrupted:
            return []
        job_ids = [job.id for job in interrupted]
        now = datetime.now(timezone.utc)
        with UnitOfWork(self.db):
            self.db.execute(
                update(Job)
                .where(Job.id.in_(job_ids))
                .values(
                    status="failed",
                    current_step="failed",
                    error_code="INTERRUPTED",
                    error_message=(
                        "The server stopped while this job was active. "
                        "Retry the job to run it again."
                    ),
                    finished_at=now,
                )
            )
            self.db.execute(
                update(DetectionResult)
                .where(
                    DetectionResult.job_id.in_(job_ids),
                    DetectionResult.status.in_(("queued", "running")),
                )
                .values(status="failed")
            )
            self.db.execute(
                update(AiModel)
                .where(AiModel.training_job_id.in_(job_ids))
                .values(training_job_id=None)
            )
            self.db.execute(
                update(Export)
                .where(
                    Export.job_id.in_(job_ids),
                    Export.status.in_(("queued", "running")),
                )
                .values(
                    status="failed",
                    error_message="Interrupted by server restart.",
                )
            )
        self.db.expire_all()
        return job_ids

    def log(
        self,
        job_id: int,
        level: str,
        step: str,
        message: str,
        details: dict[str, Any] | None = None,
    ) -> None:
        log = JobLog(
            job_id=job_id,
            level=level,
            step=step,
            message=message,
            details_json=json.dumps(details, ensure_ascii=True) if details else None,
            created_at=datetime.now(timezone.utc),
        )
        with UnitOfWork(self.db):
            self.repository.add_log(log)

    def _transition(
        self,
        job_id: int,
        from_statuses: tuple[str, ...],
        **values: Any,
    ) -> bool:
        result = self.db.execute(
            update(Job)
            .where(Job.id == job_id, Job.status.in_(from_statuses))
            .values(**values)
        )
        self.db.commit()
        self.db.expire_all()
        return bool(result.rowcount)

    def _require_job(self, job_id: int) -> Job:
        job = self.repository.get(job_id)
        if job is None:
            raise ValueError(f"Job not found: {job_id}")
        return job
