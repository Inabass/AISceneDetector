import math

from sqlalchemy.orm import Session

from app.core.errors import ConflictError, NotFoundError, ValidationAppError
from app.models.training_segment import TrainingVideoSegment
from app.models.training_video import TrainingVideo
from app.repositories.training_segment_repository import (
    TrainingSegmentRepository,
)
from app.repositories.training_video_repository import TrainingVideoRepository
from app.db.unit_of_work import UnitOfWork


class TrainingSegmentService:
    def __init__(self, db: Session) -> None:
        self.db = db
        self.repository = TrainingSegmentRepository(db)
        self.video_repository = TrainingVideoRepository(db)

    def list_segments(self, video_id: int) -> list[TrainingVideoSegment]:
        self._require_video(video_id)
        return self.repository.list_for_video(video_id)

    def create_segment(
        self,
        video_id: int,
        label_type: str,
        start_sec: float,
        end_sec: float,
        memo: str | None = None,
    ) -> TrainingVideoSegment:
        video = self._require_video(video_id)
        values = self._validate_values(video, label_type, start_sec, end_sec, memo)
        self._ensure_no_overlap(video_id, values[1], values[2])
        segment = TrainingVideoSegment(
            training_video_id=video_id,
            label_type=values[0],
            start_sec=values[1],
            end_sec=values[2],
            memo=values[3],
        )
        with UnitOfWork(self.db):
            self.repository.add(segment)
        self.db.refresh(segment)
        return segment

    def update_segment(
        self,
        video_id: int,
        segment_id: int,
        label_type: str,
        start_sec: float,
        end_sec: float,
        memo: str | None = None,
    ) -> TrainingVideoSegment:
        video = self._require_video(video_id)
        segment = self._require_segment(video_id, segment_id)
        values = self._validate_values(video, label_type, start_sec, end_sec, memo)
        self._ensure_no_overlap(
            video_id, values[1], values[2], exclude_segment_id=segment_id
        )
        with UnitOfWork(self.db):
            segment.label_type = values[0]
            segment.start_sec = values[1]
            segment.end_sec = values[2]
            segment.memo = values[3]
        self.db.refresh(segment)
        return segment

    def delete_segment(self, video_id: int, segment_id: int) -> None:
        self._require_video(video_id)
        segment = self._require_segment(video_id, segment_id)
        with UnitOfWork(self.db):
            self.repository.delete(segment)

    def _require_video(self, video_id: int) -> TrainingVideo:
        video = self.video_repository.get(video_id)
        if video is None:
            raise NotFoundError(
                message="Training video was not found.",
                detail={"video_id": video_id},
            )
        return video

    def _require_segment(
        self, video_id: int, segment_id: int
    ) -> TrainingVideoSegment:
        segment = self.repository.get(segment_id)
        if segment is None or segment.training_video_id != video_id:
            raise NotFoundError(
                message="Training video segment was not found.",
                detail={"video_id": video_id, "segment_id": segment_id},
            )
        return segment

    def _validate_values(
        self,
        video: TrainingVideo,
        label_type: str,
        start_sec: float,
        end_sec: float,
        memo: str | None,
    ) -> tuple[str, float, float, str | None]:
        if label_type not in {"positive", "negative"}:
            raise ValidationAppError(
                message="label_type must be positive or negative.",
                detail={"label_type": label_type},
            )
        start = float(start_sec)
        end = float(end_sec)
        if not math.isfinite(start) or not math.isfinite(end):
            raise ValidationAppError(
                message="Segment times must be finite numbers.",
                detail={"start_sec": start_sec, "end_sec": end_sec},
            )
        start = round(start, 3)
        end = round(end, 3)
        if start < 0 or end <= start:
            raise ValidationAppError(
                message="Segment must satisfy 0 <= start_sec < end_sec.",
                detail={"start_sec": start, "end_sec": end},
            )
        if video.duration is not None and end > float(video.duration) + 0.001:
            raise ValidationAppError(
                message="Segment end exceeds the video duration.",
                detail={
                    "end_sec": end,
                    "duration": float(video.duration),
                },
            )
        normalized_memo = memo.strip() if memo else None
        return label_type, start, end, normalized_memo or None

    def _ensure_no_overlap(
        self,
        video_id: int,
        start_sec: float,
        end_sec: float,
        exclude_segment_id: int | None = None,
    ) -> None:
        for segment in self.repository.list_for_video(video_id):
            if segment.id == exclude_segment_id:
                continue
            if start_sec < segment.end_sec and segment.start_sec < end_sec:
                raise ConflictError(
                    message="Training video segments must not overlap.",
                    detail={
                        "overlapping_segment_id": segment.id,
                        "label_type": segment.label_type,
                        "start_sec": segment.start_sec,
                        "end_sec": segment.end_sec,
                    },
                    suggested_action=(
                        "Adjust the range so positive and negative "
                        "segments do not overlap."
                    ),
                )
