from pydantic import BaseModel, Field

from app.schemas.common import ApiResponse


class TrainingVideoData(BaseModel):
    id: int
    label_type: str
    original_filename: str
    stored_filename: str
    path: str
    sha256: str
    file_size: int
    extension: str
    duration: float | None
    fps: float | None
    frame_count: int | None
    width: int | None
    height: int | None
    codec: str | None
    pixel_format: str | None
    bitrate: int | None
    rotation: int | None
    stream_count: int | None
    has_audio: bool | None
    validation_status: str
    processing_status: str
    validation_error: str | None
    duplicated: bool = False
    duplicate_of_video_id: int | None = None
    preview_url: str | None = None
    segment_count: int = 0


class TrainingVideoResponse(ApiResponse[TrainingVideoData]):
    pass


class TrainingVideoListResponse(ApiResponse[list[TrainingVideoData]]):
    pass


class TrainingVideoSegmentData(BaseModel):
    id: int
    training_video_id: int
    label_type: str
    start_sec: float
    end_sec: float
    memo: str | None = None


class TrainingVideoSegmentRequest(BaseModel):
    label_type: str = Field(pattern="^(positive|negative)$")
    start_sec: float = Field(ge=0, allow_inf_nan=False)
    end_sec: float = Field(gt=0, allow_inf_nan=False)
    memo: str | None = Field(default=None, max_length=500)


class TrainingVideoSegmentResponse(ApiResponse[TrainingVideoSegmentData]):
    pass


class TrainingVideoSegmentListResponse(
    ApiResponse[list[TrainingVideoSegmentData]]
):
    pass


class TrainingVideoSegmentDeleteData(BaseModel):
    deleted_segment_id: int


class TrainingVideoSegmentDeleteResponse(
    ApiResponse[TrainingVideoSegmentDeleteData]
):
    pass
