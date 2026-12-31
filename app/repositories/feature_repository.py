from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.models.feature import Feature
from app.models.training_video import TrainingVideo
from app.repositories.base import Repository


class FeatureRepository(Repository[Feature]):
    def __init__(self, db: Session) -> None:
        super().__init__(db)

    def add(self, feature: Feature) -> Feature:
        self.db.add(feature)
        return feature

    def get(self, feature_id: int) -> Feature | None:
        return self.db.get(Feature, feature_id)

    def get_succeeded_by_cache_key(self, cache_key: str) -> Feature | None:
        return self.db.execute(
            select(Feature)
            .where(Feature.cache_key == cache_key, Feature.status == "succeeded")
            .order_by(Feature.created_at.desc())
            .limit(1)
        ).scalar_one_or_none()

    def list_training_features(
        self,
        source_video_id: int | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[Feature]:
        statement = select(Feature).where(Feature.kind == "training_frame_features")
        if source_video_id is not None:
            statement = statement.where(Feature.source_video_id == source_video_id)
        return list(
            self.db.execute(
                statement.order_by(
                    Feature.created_at.desc(),
                    Feature.id.desc(),
                )
                .limit(limit)
                .offset(offset)
            ).scalars()
        )

    def list_succeeded_training_features(
        self,
        feature_ids: list[int] | None = None,
    ) -> list[tuple[Feature, TrainingVideo]]:
        conditions = [
            Feature.kind == "training_frame_features",
            Feature.status == "succeeded",
            TrainingVideo.validation_status == "valid",
            TrainingVideo.processing_status == "READY",
        ]
        if feature_ids is not None:
            conditions.append(Feature.id.in_(feature_ids))
        return list(
            self.db.execute(
                select(Feature, TrainingVideo)
                .join(TrainingVideo, TrainingVideo.id == Feature.source_video_id)
                .where(*conditions)
                .order_by(Feature.created_at.desc(), Feature.id.desc())
            ).all()
        )

    def count_training_features(self) -> int:
        return int(
            self.db.execute(
                select(func.count(Feature.id)).where(
                    Feature.kind == "training_frame_features"
                )
            ).scalar_one()
        )
