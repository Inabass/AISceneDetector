import mimetypes

from fastapi import APIRouter, Query, Depends, File, Form, Request, UploadFile
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.db.session import get_db
from app.core.errors import NotFoundError
from app.models.training_segment import TrainingVideoSegment
from app.models.training_video import TrainingVideo
from app.schemas.video import (
    TrainingVideoData,
    TrainingVideoListResponse,
    TrainingVideoResponse,
    TrainingVideoSegmentData,
    TrainingVideoSegmentDeleteData,
    TrainingVideoSegmentDeleteResponse,
    TrainingVideoSegmentListResponse,
    TrainingVideoSegmentRequest,
    TrainingVideoSegmentResponse,
)
from app.schemas.feature import TrainingReadinessData, TrainingReadinessResponse
from app.services.feature_service import FeatureService
from app.services.storage_service import StorageService
from app.services.training_segment_service import TrainingSegmentService
from app.services.video_service import VideoService

router = APIRouter(prefix="/training", tags=["training"])


@router.post("/videos", response_model=TrainingVideoResponse, status_code=201)
async def upload_training_video(
    request: Request,
    label_type: str = Form(...),
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> TrainingVideoResponse:
    video = await VideoService(db, settings).register_training_video(file, label_type)
    return TrainingVideoResponse(
        data=to_training_video_data(video),
        request_id=getattr(request.state, "request_id", None),
    )


@router.get("/videos", response_model=TrainingVideoListResponse)
def list_training_videos(
    request: Request,
    limit: int = Query(default=50, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> TrainingVideoListResponse:
    videos = VideoService(db, settings).list_training_videos(limit, offset)
    segment_counts: dict[int, int] = {}
    for segment in TrainingSegmentService(db).repository.list_for_videos(
        [video.id for video in videos]
    ):
        segment_counts[segment.training_video_id] = (
            segment_counts.get(segment.training_video_id, 0) + 1
        )
    return TrainingVideoListResponse(
        data=[
            to_training_video_data(video, segment_counts.get(video.id, 0))
            for video in videos
        ],
        request_id=getattr(request.state, "request_id", None),
    )


@router.get("/videos/{video_id}/preview", include_in_schema=False)
def preview_training_video(
    video_id: int,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> FileResponse:
    video = VideoService(db, settings).repository.get(video_id)
    if video is None:
        raise NotFoundError(
            message="Training video was not found.",
            detail={"video_id": video_id},
        )
    path = StorageService(settings).resolve_storage_path(video.path)
    if not path.is_file():
        raise NotFoundError(
            message="Training video file was not found.",
            detail={"video_id": video_id},
        )
    media_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    return FileResponse(path, media_type=media_type)


@router.get(
    "/videos/{video_id}/segments",
    response_model=TrainingVideoSegmentListResponse,
)
def list_training_video_segments(
    video_id: int,
    request: Request,
    db: Session = Depends(get_db),
) -> TrainingVideoSegmentListResponse:
    segments = TrainingSegmentService(db).list_segments(video_id)
    return TrainingVideoSegmentListResponse(
        data=[to_segment_data(segment) for segment in segments],
        request_id=getattr(request.state, "request_id", None),
    )


@router.post(
    "/videos/{video_id}/segments",
    response_model=TrainingVideoSegmentResponse,
    status_code=201,
)
def create_training_video_segment(
    video_id: int,
    payload: TrainingVideoSegmentRequest,
    request: Request,
    db: Session = Depends(get_db),
) -> TrainingVideoSegmentResponse:
    segment = TrainingSegmentService(db).create_segment(
        video_id=video_id,
        label_type=payload.label_type,
        start_sec=payload.start_sec,
        end_sec=payload.end_sec,
        memo=payload.memo,
    )
    return TrainingVideoSegmentResponse(
        data=to_segment_data(segment),
        request_id=getattr(request.state, "request_id", None),
    )


@router.put(
    "/videos/{video_id}/segments/{segment_id}",
    response_model=TrainingVideoSegmentResponse,
)
def update_training_video_segment(
    video_id: int,
    segment_id: int,
    payload: TrainingVideoSegmentRequest,
    request: Request,
    db: Session = Depends(get_db),
) -> TrainingVideoSegmentResponse:
    segment = TrainingSegmentService(db).update_segment(
        video_id=video_id,
        segment_id=segment_id,
        label_type=payload.label_type,
        start_sec=payload.start_sec,
        end_sec=payload.end_sec,
        memo=payload.memo,
    )
    return TrainingVideoSegmentResponse(
        data=to_segment_data(segment),
        request_id=getattr(request.state, "request_id", None),
    )


@router.delete(
    "/videos/{video_id}/segments/{segment_id}",
    response_model=TrainingVideoSegmentDeleteResponse,
)
def delete_training_video_segment(
    video_id: int,
    segment_id: int,
    request: Request,
    db: Session = Depends(get_db),
) -> TrainingVideoSegmentDeleteResponse:
    TrainingSegmentService(db).delete_segment(video_id, segment_id)
    return TrainingVideoSegmentDeleteResponse(
        data=TrainingVideoSegmentDeleteData(deleted_segment_id=segment_id),
        request_id=getattr(request.state, "request_id", None),
    )


def to_segment_data(segment: TrainingVideoSegment) -> TrainingVideoSegmentData:
    return TrainingVideoSegmentData(
        id=segment.id,
        training_video_id=segment.training_video_id,
        label_type=segment.label_type,
        start_sec=segment.start_sec,
        end_sec=segment.end_sec,
        memo=segment.memo,
    )


@router.get("/readiness", response_model=TrainingReadinessResponse)
def training_readiness(
    request: Request,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> TrainingReadinessResponse:
    summary = FeatureService(db, settings).training_readiness()
    return TrainingReadinessResponse(
        data=TrainingReadinessData(**summary),
        request_id=getattr(request.state, "request_id", None),
    )


def to_training_video_data(
    video: TrainingVideo, segment_count: int = 0
) -> TrainingVideoData:
    return TrainingVideoData(
        id=video.id,
        label_type=video.label_type,
        original_filename=video.original_filename,
        stored_filename=video.stored_filename,
        path=video.path,
        sha256=video.sha256,
        file_size=video.file_size,
        extension=video.extension,
        duration=video.duration,
        fps=video.fps,
        frame_count=video.frame_count,
        width=video.width,
        height=video.height,
        codec=video.codec,
        pixel_format=video.pixel_format,
        bitrate=video.bitrate,
        rotation=video.rotation,
        stream_count=video.stream_count,
        has_audio=video.has_audio,
        validation_status=video.validation_status,
        processing_status=video.processing_status,
        validation_error=video.validation_error,
        duplicated=bool(getattr(video, "_duplicated_response", False)),
        duplicate_of_video_id=getattr(
            video,
            "_duplicate_source_video_id",
            video.duplicate_of_video_id,
        ),
        preview_url=f"/api/v1/training/videos/{video.id}/preview",
        segment_count=segment_count,
    )
