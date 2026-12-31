from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models.training_segment import TrainingVideoSegment
from app.repositories.base import Repository


class TrainingSegmentRepository(Repository[TrainingVideoSegment]):
    def __init__(self, db: Session) -> None:
        super().__init__(db)

    def add(self, segment: TrainingVideoSegment) -> TrainingVideoSegment:
        self.db.add(segment)
        return segment

    def get(self, segment_id: int) -> TrainingVideoSegment | None:
        return self.db.get(TrainingVideoSegment, segment_id)

    def list_for_video(
        self, training_video_id: int
    ) -> list[TrainingVideoSegment]:
        return list(
            self.db.execute(
                select(TrainingVideoSegment)
                .where(
                    TrainingVideoSegment.training_video_id
                    == training_video_id
                )
                .order_by(
                    TrainingVideoSegment.start_sec.asc(),
                    TrainingVideoSegment.id.asc(),
                )
            ).scalars()
        )

    def list_for_videos(
        self, training_video_ids: list[int]
    ) -> list[TrainingVideoSegment]:
        if not training_video_ids:
            return []
        return list(
            self.db.execute(
                select(TrainingVideoSegment)
                .where(
                    TrainingVideoSegment.training_video_id.in_(
                        training_video_ids
                    )
                )
                .order_by(
                    TrainingVideoSegment.training_video_id.asc(),
                    TrainingVideoSegment.start_sec.asc(),
                    TrainingVideoSegment.id.asc(),
                )
            ).scalars()
        )

    def list_all(self) -> list[TrainingVideoSegment]:
        return list(
            self.db.execute(
                select(TrainingVideoSegment).order_by(
                    TrainingVideoSegment.training_video_id.asc(),
                    TrainingVideoSegment.start_sec.asc(),
                    TrainingVideoSegment.id.asc(),
                )
            ).scalars()
        )

    def delete(self, segment: TrainingVideoSegment) -> None:
        self.db.delete(segment)
