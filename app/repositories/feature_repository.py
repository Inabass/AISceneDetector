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

    def training_readiness(self) -> dict[str, int]:
        """Aggregate over every video, not just the first list page.

        Readiness counts the latest succeeded feature per valid, ready
        video, matching what default model training uses.
        """
        latest_feature_ids = (
            select(func.max(Feature.id))
            .where(
                Feature.kind == "training_frame_features",
                Feature.status == "succeeded",
            )
            .group_by(Feature.source_video_id)
        )
        rows = self.db.execute(
            select(
                TrainingVideo.label_type,
                func.count(Feature.id),
                func.coalesce(func.sum(Feature.frame_count), 0),
            )
            .join(TrainingVideo, TrainingVideo.id == Feature.source_video_id)
            .where(
                Feature.id.in_(latest_feature_ids),
                TrainingVideo.validation_status == "valid",
                TrainingVideo.processing_status == "READY",
            )
            .group_by(TrainingVideo.label_type)
        ).all()
        by_label = {
            label: (int(count), int(frame_count))
            for label, count, frame_count in rows
        }
        positive_count, positive_frames = by_label.get("positive", (0, 0))
        negative_count, negative_frames = by_label.get("negative", (0, 0))
        total_feature_count = int(
            self.db.execute(
                select(func.count(Feature.id)).where(
                    Feature.kind == "training_frame_features"
                )
            ).scalar_one()
        )
        return {
            "positive_feature_count": positive_count,
            "negative_feature_count": negative_count,
            "positive_frame_count": positive_frames,
            "negative_frame_count": negative_frames,
            "usable_video_count": positive_count + negative_count,
            "total_feature_count": total_feature_count,
            "missing_feature_video_count": len(
                self.list_missing_feature_video_ids()
            ),
        }

    def list_missing_feature_video_ids(self) -> list[int]:
        succeeded_video_ids = select(Feature.source_video_id).where(
            Feature.kind == "training_frame_features",
            Feature.status == "succeeded",
        )
        return list(
            self.db.execute(
                select(TrainingVideo.id)
                .where(
                    TrainingVideo.validation_status == "valid",
                    TrainingVideo.processing_status == "READY",
                    TrainingVideo.id.not_in(succeeded_video_ids),
                )
                .order_by(TrainingVideo.id.asc())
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
                .order_by(TrainingVideo.label_type.asc(), Feature.created_at.desc())
            ).all()
        )
