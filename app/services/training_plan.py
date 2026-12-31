import hashlib
import json
from dataclasses import dataclass

from app.models.feature import Feature
from app.models.training_segment import TrainingVideoSegment
from app.models.training_video import TrainingVideo


@dataclass(frozen=True)
class TrainingLabelPlan:
    label_type: str
    # Empty means the whole video (legacy behaviour when a video has no
    # segments). Otherwise these are the [start, end) ranges to sample.
    segments: tuple[tuple[float, float], ...]
    signature: str

    @property
    def is_whole_video(self) -> bool:
        return not self.segments

    def to_params(self) -> dict[str, object]:
        return {
            "label_type": self.label_type,
            "segments": [list(segment) for segment in self.segments],
            "signature": self.signature,
        }


def build_training_label_plans(
    video: TrainingVideo,
    segments: list[TrainingVideoSegment],
) -> list[TrainingLabelPlan]:
    if not segments:
        return [
            TrainingLabelPlan(
                label_type=video.label_type,
                segments=(),
                signature="whole",
            )
        ]
    plans: list[TrainingLabelPlan] = []
    for label_type in ("positive", "negative"):
        ranges = tuple(
            (round(float(segment.start_sec), 3), round(float(segment.end_sec), 3))
            for segment in sorted(
                (item for item in segments if item.label_type == label_type),
                key=lambda item: (item.start_sec, item.id or 0),
            )
        )
        if not ranges:
            continue
        payload = {
            "label_type": label_type,
            "segments": [list(item) for item in ranges],
        }
        signature = hashlib.sha256(
            json.dumps(payload, sort_keys=True, ensure_ascii=True).encode(
                "utf-8"
            )
        ).hexdigest()
        plans.append(
            TrainingLabelPlan(
                label_type=label_type,
                segments=ranges,
                signature=signature,
            )
        )
    return plans


def feature_matches_plan(
    feature: Feature,
    video: TrainingVideo,
    plan: TrainingLabelPlan,
) -> bool:
    if plan.is_whole_video:
        # Features created before segment support have no label or
        # signature; they represent the whole video.
        return (
            feature.label_type in (None, video.label_type)
            and feature.segment_signature in (None, "whole")
        )
    return (
        feature.label_type == plan.label_type
        and feature.segment_signature == plan.signature
    )


def plan_from_params(params: dict[str, object]) -> TrainingLabelPlan:
    segments = tuple(
        (float(segment[0]), float(segment[1]))
        for segment in params.get("segments") or []
    )
    return TrainingLabelPlan(
        label_type=str(params["label_type"]),
        segments=segments,
        signature=str(params["signature"]),
    )
