from pydantic import BaseModel

from app.schemas.common import ApiResponse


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
