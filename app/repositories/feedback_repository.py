from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models.feedback import DetectionFeedback
from app.repositories.base import Repository


class FeedbackRepository(Repository[DetectionFeedback]):
    def __init__(self, db: Session) -> None:
        super().__init__(db)

    def add(self, feedback: DetectionFeedback) -> DetectionFeedback:
        self.db.add(feedback)
        return feedback

    def get(self, feedback_id: int) -> DetectionFeedback | None:
        return self.db.get(DetectionFeedback, feedback_id)

    def get_by_segment(self, segment_id: int) -> DetectionFeedback | None:
        return self.db.execute(
            select(DetectionFeedback)
            .where(DetectionFeedback.segment_id == segment_id)
            .order_by(DetectionFeedback.id.desc())
            .limit(1)
        ).scalar_one_or_none()

    def list_recent(
        self,
        limit: int = 100,
        detection_id: int | None = None,
        segment_id: int | None = None,
        label: str | None = None,
    ) -> list[DetectionFeedback]:
        statement = select(DetectionFeedback)
        if detection_id is not None:
            statement = statement.where(
                DetectionFeedback.detection_result_id == detection_id
            )
        if segment_id is not None:
            statement = statement.where(DetectionFeedback.segment_id == segment_id)
        if label is not None:
            statement = statement.where(DetectionFeedback.label == label)
        statement = statement.order_by(DetectionFeedback.created_at.desc()).limit(limit)
        return list(self.db.execute(statement).scalars())

    def list_for_model_training(
        self,
        feedback_ids: list[int] | None = None,
    ) -> list[DetectionFeedback]:
        conditions = [DetectionFeedback.label.in_(["positive", "negative"])]
        if feedback_ids is not None:
            conditions.append(DetectionFeedback.id.in_(feedback_ids))
        return list(
            self.db.execute(
                select(DetectionFeedback)
                .where(*conditions)
                .order_by(DetectionFeedback.created_at.desc())
            ).scalars()
        )

    def clear_segment_references(self, detection_id: int) -> None:
        feedback_items = self.db.execute(
            select(DetectionFeedback).where(
                DetectionFeedback.detection_result_id == detection_id
            )
        ).scalars()
        for feedback in feedback_items:
            feedback.segment_id = None
