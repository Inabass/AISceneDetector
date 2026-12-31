from pydantic import BaseModel, Field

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
    label_type: str | None = None
    segment_signature: str | None = None
    frame_count: int
    created_by_job_id: int | None
    created_at: str


class FeatureListResponse(ApiResponse[list[FeatureData]]):
    pass


class FeatureBulkJobRequest(BaseModel):
    video_ids: list[int]
    frame_interval_sec: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    batch_size: int | None = Field(default=None, ge=1, le=4096)


class FeatureBulkMissingJobRequest(BaseModel):
    frame_interval_sec: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    batch_size: int | None = Field(default=None, ge=1, le=4096)


class TrainingReadinessData(BaseModel):
    positive_feature_count: int
    negative_feature_count: int
    positive_frame_count: int
    negative_frame_count: int
    usable_video_count: int
    total_feature_count: int
    missing_feature_video_count: int
    warnings: list[str]


class TrainingReadinessResponse(ApiResponse[TrainingReadinessData]):
    pass


class FeatureBulkJobFailure(BaseModel):
    video_id: int
    error_code: str
    message: str
    detail: dict[str, object] | None = None


class FeatureBulkJobData(BaseModel):
    requested_video_ids: list[int] = Field(default_factory=list)
    jobs: list[JobData]
    failures: list[FeatureBulkJobFailure]


class FeatureBulkJobResponse(ApiResponse[FeatureBulkJobData]):
    pass
