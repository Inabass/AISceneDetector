from sqlalchemy import select, update
from sqlalchemy.orm import Session

from app.models.export import Export
from app.repositories.base import Repository


class ExportRepository(Repository[Export]):
    def __init__(self, db: Session) -> None:
        super().__init__(db)

    def add(self, export: Export) -> Export:
        self.db.add(export)
        return export

    def get(self, export_id: int) -> Export | None:
        return self.db.get(Export, export_id)

    def list_by_job(self, job_id: int) -> list[Export]:
        return list(
            self.db.execute(
                select(Export).where(Export.job_id == job_id).order_by(Export.id.asc())
            ).scalars()
        )

    def list_recent(self, limit: int = 50) -> list[Export]:
        return list(
            self.db.execute(
                select(Export).order_by(Export.created_at.desc()).limit(limit)
            ).scalars()
        )

    def has_active_exports(self, detection_id: int) -> bool:
        return (
            self.db.execute(
                select(Export.id)
                .where(
                    Export.detection_result_id == detection_id,
                    Export.status.in_(("queued", "running")),
                )
                .limit(1)
            ).scalar_one_or_none()
            is not None
        )

    def clear_segment_references(self, detection_id: int) -> None:
        self.db.execute(
            update(Export)
            .where(Export.detection_result_id == detection_id)
            .values(segment_id=None)
        )
