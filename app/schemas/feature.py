from pydantic import BaseModel

from app.schemas.common import ApiResponse
from app.schemas.job import JobData


class FeatureData(BaseModel):
    id: int
    source_video_id: int
    kind: str
    path: str
    dtype: str
    shape: list[int]
    frame_interval_sec: float
    extractor: dict[str, object]
    cache_key: str
    status: str
    frame_count: int
    created_by_job_id: int | None
    created_at: str


class FeatureListResponse(ApiResponse[list[FeatureData]]):
    pass


class FeatureBulkJobRequest(BaseModel):
    video_ids: list[int]
    frame_interval_sec: float | None = None
    batch_size: int | None = None


class FeatureBulkJobFailure(BaseModel):
    video_id: int
    error_code: str
    message: str
    detail: dict[str, object] | None = None


class FeatureBulkJobData(BaseModel):
    jobs: list[JobData]
    failures: list[FeatureBulkJobFailure]


class FeatureBulkJobResponse(ApiResponse[FeatureBulkJobData]):
    pass
