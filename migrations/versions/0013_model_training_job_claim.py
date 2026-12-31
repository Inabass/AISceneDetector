"""model training job claim

Revision ID: 0013_model_training_job_claim
Revises: 0012_training_video_segments
Create Date: 2026-12-31 00:00:00
"""
from collections.abc import Sequence

from alembic import op
import sqlalchemy as sa

revision: str = "0013_model_training_job_claim"
down_revision: str | None = "0012_training_video_segments"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)
    if "ai_models" not in inspector.get_table_names():
        return
    columns = {column["name"] for column in inspector.get_columns("ai_models")}
    if "training_job_id" not in columns:
        op.add_column(
            "ai_models",
            sa.Column("training_job_id", sa.Integer(), nullable=True),
        )
        op.create_index(
            "ix_ai_models_training_job_id",
            "ai_models",
            ["training_job_id"],
            unique=True,
        )


def downgrade() -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)
    if "ai_models" not in inspector.get_table_names():
        return
    indexes = {index["name"] for index in inspector.get_indexes("ai_models")}
    columns = {column["name"] for column in inspector.get_columns("ai_models")}
    if "ix_ai_models_training_job_id" in indexes:
        op.drop_index("ix_ai_models_training_job_id", table_name="ai_models")
    if "training_job_id" in columns:
        op.drop_column("ai_models", "training_job_id")
