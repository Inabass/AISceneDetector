"""training video segments and feature labels

Revision ID: 0012_training_video_segments
Revises: 0011_training_video_sha256_unique
Create Date: 2026-12-31 00:00:00
"""
from collections.abc import Sequence

from alembic import op
import sqlalchemy as sa

revision: str = "0012_training_video_segments"
down_revision: str | None = "0011_training_video_sha256_unique"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)
    tables = inspector.get_table_names()
    if "training_video_segments" not in tables:
        op.create_table(
            "training_video_segments",
            sa.Column("id", sa.Integer(), nullable=False),
            sa.Column("training_video_id", sa.Integer(), nullable=False),
            sa.Column("label_type", sa.String(length=16), nullable=False),
            sa.Column("start_sec", sa.Float(), nullable=False),
            sa.Column("end_sec", sa.Float(), nullable=False),
            sa.Column("memo", sa.Text(), nullable=True),
            sa.Column(
                "created_at",
                sa.DateTime(timezone=True),
                nullable=False,
            ),
            sa.Column(
                "updated_at",
                sa.DateTime(timezone=True),
                nullable=False,
            ),
            sa.ForeignKeyConstraint(
                ["training_video_id"],
                ["training_videos.id"],
                ondelete="CASCADE",
            ),
            sa.PrimaryKeyConstraint("id"),
        )
        op.create_index(
            "ix_training_video_segments_id",
            "training_video_segments",
            ["id"],
        )
        op.create_index(
            "ix_training_video_segments_training_video_id",
            "training_video_segments",
            ["training_video_id"],
        )
        op.create_index(
            "ix_training_video_segments_label_type",
            "training_video_segments",
            ["label_type"],
        )
    if "features" in tables:
        columns = {
            column["name"] for column in inspector.get_columns("features")
        }
        if "label_type" not in columns:
            op.add_column(
                "features",
                sa.Column("label_type", sa.String(length=16), nullable=True),
            )
            op.create_index(
                "ix_features_label_type", "features", ["label_type"]
            )
        if "segment_signature" not in columns:
            op.add_column(
                "features",
                sa.Column(
                    "segment_signature", sa.String(length=64), nullable=True
                ),
            )
            op.create_index(
                "ix_features_segment_signature",
                "features",
                ["segment_signature"],
            )


def downgrade() -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)
    tables = inspector.get_table_names()
    if "features" in tables:
        indexes = {
            index["name"] for index in inspector.get_indexes("features")
        }
        columns = {
            column["name"] for column in inspector.get_columns("features")
        }
        if "ix_features_segment_signature" in indexes:
            op.drop_index("ix_features_segment_signature", table_name="features")
        if "segment_signature" in columns:
            op.drop_column("features", "segment_signature")
        if "ix_features_label_type" in indexes:
            op.drop_index("ix_features_label_type", table_name="features")
        if "label_type" in columns:
            op.drop_column("features", "label_type")
    if "training_video_segments" in tables:
        op.drop_table("training_video_segments")
