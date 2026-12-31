"""unique training video sha256

Revision ID: 0011_training_video_sha256_unique
Revises: 0010_detection_feedback
Create Date: 2026-12-31 00:00:00
"""
from collections.abc import Sequence

from alembic import op
import sqlalchemy as sa

revision: str = "0011_training_video_sha256_unique"
down_revision: str | None = "0010_detection_feedback"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)
    if "training_videos" not in inspector.get_table_names():
        return
    indexes = inspector.get_indexes("training_videos")
    if any(
        index["name"] == "ix_training_videos_sha256" and index["unique"]
        for index in indexes
    ):
        return
    # Concurrent uploads of the same file could previously create two
    # rows with one sha256. Keep the oldest row per sha256 so the
    # unique index can be created; feature rows are repointed to it.
    if "features" in inspector.get_table_names():
        bind.execute(
            sa.text(
                """
            UPDATE features
            SET source_video_id = (
                SELECT MIN(tv2.id) FROM training_videos tv2
                WHERE tv2.sha256 = (
                    SELECT tv3.sha256 FROM training_videos tv3
                    WHERE tv3.id = features.source_video_id
                )
            )
            WHERE source_video_id IN (
                SELECT id FROM training_videos
                WHERE id NOT IN (
                    SELECT MIN(id) FROM training_videos GROUP BY sha256
                )
            )
                """
            )
        )
    bind.execute(
        sa.text(
            """
            DELETE FROM training_videos
            WHERE id NOT IN (
                SELECT MIN(id) FROM training_videos GROUP BY sha256
            )
            """
        )
    )
    # Replace the plain index with a unique one of the same name so the
    # migrated schema matches the ORM metadata (unique=True, index=True).
    if any(index["name"] == "ix_training_videos_sha256" for index in indexes):
        op.drop_index("ix_training_videos_sha256", table_name="training_videos")
    op.create_index(
        "ix_training_videos_sha256",
        "training_videos",
        ["sha256"],
        unique=True,
    )


def downgrade() -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)
    if "training_videos" not in inspector.get_table_names():
        return
    indexes = inspector.get_indexes("training_videos")
    if any(
        index["name"] == "ix_training_videos_sha256" and index["unique"]
        for index in indexes
    ):
        op.drop_index("ix_training_videos_sha256", table_name="training_videos")
        op.create_index(
            "ix_training_videos_sha256", "training_videos", ["sha256"]
        )
