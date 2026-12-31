from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models.training_video import TrainingVideo
from app.repositories.base import Repository


class TrainingVideoRepository(Repository[TrainingVideo]):
    def __init__(self, db: Session) -> None:
        super().__init__(db)

    def add(self, video: TrainingVideo) -> TrainingVideo:
        self.db.add(video)
        return video

    def get(self, video_id: int) -> TrainingVideo | None:
        return self.db.get(TrainingVideo, video_id)

    def get_by_sha256(self, sha256: str) -> TrainingVideo | None:
        return self.db.execute(
            select(TrainingVideo)
            .where(TrainingVideo.sha256 == sha256)
            .order_by(TrainingVideo.created_at.asc())
            .limit(1)
        ).scalar_one_or_none()

    def list_recent(
        self, limit: int = 50, offset: int = 0
    ) -> list[TrainingVideo]:
        return list(
            self.db.execute(
                select(TrainingVideo)
                .order_by(
                    TrainingVideo.created_at.desc(),
                    TrainingVideo.id.desc(),
                )
                .limit(limit)
                .offset(offset)
            ).scalars()
        )


    def list_valid_ready(self) -> list[TrainingVideo]:
        return list(
            self.db.execute(
                select(TrainingVideo)
                .where(
                    TrainingVideo.validation_status == "valid",
                    TrainingVideo.processing_status == "READY",
                )
                .order_by(TrainingVideo.id.asc())
            ).scalars()
        )
