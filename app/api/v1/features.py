import json

from fastapi import APIRouter, Query, BackgroundTasks, Depends, Request
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.db.session import get_db
from app.models.feature import Feature
from app.models.job import Job
from app.repositories.job_repository import JobRepository
from app.schemas.feature import (
    FeatureBulkJobData,
    FeatureBulkJobFailure,
    FeatureBulkJobRequest,
    FeatureBulkJobResponse,
    FeatureBulkMissingJobRequest,
    FeatureData,
    FeatureListResponse,
)
from app.schemas.job import FeatureJobRequest, JobData, JobResponse
from app.services.feature_service import FeatureService, run_training_feature_job

router = APIRouter(prefix="/training", tags=["features"])


@router.get("/features", response_model=FeatureListResponse)
def list_training_features(
    request: Request,
    video_id: int | None = None,
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> FeatureListResponse:
    features = FeatureService(db, settings).list_training_features(
        source_video_id=video_id,
        limit=limit,
        offset=offset,
    )
    return FeatureListResponse(
        data=[to_feature_data(feature) for feature in features],
        request_id=getattr(request.state, "request_id", None),
    )


@router.post("/videos/{video_id}/features", response_model=JobResponse, status_code=202)
def create_training_feature_job(
    video_id: int,
    payload: FeatureJobRequest,
    background_tasks: BackgroundTasks,
    request: Request,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> JobResponse:
    job_id = FeatureService(db, settings).create_training_feature_job(
        video_id=video_id,
        frame_interval_sec=payload.frame_interval_sec,
        batch_size=payload.batch_size,
    )
    job = JobRepository(db).get(job_id)
    if job and job.status == "queued":
        background_tasks.add_task(run_training_feature_job, job_id)
    return JobResponse(
        data=to_job_data(job),
        request_id=getattr(request.state, "request_id", None),
    )


@router.post("/features/bulk", response_model=FeatureBulkJobResponse, status_code=202)
def create_training_feature_jobs_bulk(
    payload: FeatureBulkJobRequest,
    background_tasks: BackgroundTasks,
    request: Request,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> FeatureBulkJobResponse:
    data = _create_bulk_feature_jobs(
        video_ids=payload.video_ids,
        frame_interval_sec=payload.frame_interval_sec,
        batch_size=payload.batch_size,
        background_tasks=background_tasks,
        db=db,
        settings=settings,
    )
    return FeatureBulkJobResponse(
        data=data,
        request_id=getattr(request.state, "request_id", None),
    )


@router.post(
    "/features/bulk-missing",
    response_model=FeatureBulkJobResponse,
    status_code=202,
)
def create_missing_training_feature_jobs_bulk(
    payload: FeatureBulkMissingJobRequest,
    background_tasks: BackgroundTasks,
    request: Request,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> FeatureBulkJobResponse:
    # Select targets in the database so videos beyond the first list
    # page are not silently skipped.
    video_ids = FeatureService(db, settings).list_missing_feature_video_ids()
    data = _create_bulk_feature_jobs(
        video_ids=video_ids,
        frame_interval_sec=payload.frame_interval_sec,
        batch_size=payload.batch_size,
        background_tasks=background_tasks,
        db=db,
        settings=settings,
    )
    return FeatureBulkJobResponse(
        data=data,
        request_id=getattr(request.state, "request_id", None),
    )


def _create_bulk_feature_jobs(
    *,
    video_ids: list[int],
    frame_interval_sec: float | None,
    batch_size: int | None,
    background_tasks: BackgroundTasks,
    db: Session,
    settings: Settings,
) -> FeatureBulkJobData:
    service = FeatureService(db, settings)
    job_repository = JobRepository(db)
    requested_video_ids = sorted({int(video_id) for video_id in video_ids})
    jobs: list[JobData] = []
    failures: list[FeatureBulkJobFailure] = []
    for video_id in requested_video_ids:
        try:
            job_id = service.create_training_feature_job(
                video_id=video_id,
                frame_interval_sec=frame_interval_sec,
                batch_size=batch_size,
            )
            job = job_repository.get(job_id)
            if job and job.status == "queued":
                background_tasks.add_task(run_training_feature_job, job_id)
            jobs.append(to_job_data(job))
        except Exception as exc:
            failures.append(
                FeatureBulkJobFailure(
                    video_id=video_id,
                    error_code=getattr(exc, "error_code", exc.__class__.__name__),
                    message=getattr(exc, "message", str(exc)),
                    detail=getattr(exc, "detail", None),
                )
            )
    return FeatureBulkJobData(
        requested_video_ids=requested_video_ids,
        jobs=jobs,
        failures=failures,
    )

def to_job_data(job: Job | None) -> JobData:
    if job is None:
        raise RuntimeError("Job was not created")
    return JobData(
        id=job.id,
        type=job.type,
        status=job.status,
        progress=job.progress,
        current_step=job.current_step,
        error_code=job.error_code,
        error_message=job.error_message,
    )


def to_feature_data(feature: Feature) -> FeatureData:
    return FeatureData(
        id=feature.id,
        source_video_id=feature.source_video_id,
        kind=feature.kind,
        path=feature.path,
        dtype=feature.dtype,
        shape=json.loads(feature.shape_json),
        frame_interval_sec=feature.frame_interval_sec,
        extractor=json.loads(feature.extractor_json),
        cache_key=feature.cache_key,
        status=feature.status,
        label_type=feature.label_type,
        segment_signature=feature.segment_signature,
        frame_count=feature.frame_count,
        created_by_job_id=feature.created_by_job_id,
        created_at=feature.created_at.isoformat(),
    )
