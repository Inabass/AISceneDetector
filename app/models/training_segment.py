from sqlalchemy import Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from app.models.base import Base, TimestampMixin


class TrainingVideoSegment(Base, TimestampMixin):
    __tablename__ = "training_video_segments"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    training_video_id: Mapped[int] = mapped_column(
        ForeignKey("training_videos.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    label_type: Mapped[str] = mapped_column(
        String(16), nullable=False, index=True
    )
    start_sec: Mapped[float] = mapped_column(Float, nullable=False)
    end_sec: Mapped[float] = mapped_column(Float, nullable=False)
    memo: Mapped[str | None] = mapped_column(Text, nullable=True)
