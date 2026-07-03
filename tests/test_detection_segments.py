import pytest

from app.services.detection_service import DetectionService


def _point(index: int, score: float, margin: float | None = None) -> dict[str, object]:
    point = {
        "frame_index": index,
        "timestamp_sec": float(index),
        "confidence": score,
    }
    if margin is not None:
        point["margin_score"] = margin
    return point


def _settings(**overrides: float) -> dict[str, float]:
    values = {
        "smoothing_window_sec": 0.0,
        "merge_gap_sec": 0.0,
        "padding_sec": 0.0,
        "min_segment_duration_sec": 0.0,
        "max_segment_duration_sec": 30.0,
    }
    values.update(overrides)
    return values


def test_segment_candidates_follow_threshold_and_padding(db_session, test_settings) -> None:
    service = DetectionService(db_session, test_settings)

    candidates = service._build_segment_candidates(
        points=[
            _point(0, 0.2),
            _point(1, 0.8),
            _point(2, 0.9),
            _point(3, 0.1),
        ],
        frame_interval=1.0,
        threshold=0.5,
        margin=0.0,
        video_duration=10.0,
        settings=_settings(padding_sec=0.5),
    )

    assert len(candidates) == 1
    candidate = candidates[0]
    assert candidate.start_sec == 1.0
    assert candidate.end_sec == 3.0
    assert candidate.padded_start_sec == 0.5
    assert candidate.padded_end_sec == 3.5
    assert candidate.duration_sec == 3.0
    assert candidate.representative_timestamp_sec == 2.0
    assert candidate.max_score == pytest.approx(0.9)


def test_segment_candidates_merge_short_gaps(db_session, test_settings) -> None:
    service = DetectionService(db_session, test_settings)

    candidates = service._build_segment_candidates(
        points=[
            _point(0, 0.9),
            _point(1, 0.1),
            _point(2, 0.8),
            _point(3, 0.1),
        ],
        frame_interval=1.0,
        threshold=0.5,
        margin=0.0,
        video_duration=10.0,
        settings=_settings(merge_gap_sec=1.0),
    )

    assert len(candidates) == 1
    candidate = candidates[0]
    assert candidate.start_sec == 0.0
    assert candidate.end_sec == 3.0
    assert candidate.metadata["merged"] is True
    assert candidate.metadata["point_count"] == 2


def test_segment_candidates_respect_margin_score(db_session, test_settings) -> None:
    service = DetectionService(db_session, test_settings)

    candidates = service._build_segment_candidates(
        points=[
            _point(0, 0.9, margin=0.1),
            _point(1, 0.8, margin=0.6),
            _point(2, 0.1, margin=0.0),
        ],
        frame_interval=1.0,
        threshold=0.5,
        margin=0.5,
        video_duration=10.0,
        settings=_settings(),
    )

    assert len(candidates) == 1
    assert candidates[0].start_sec == 1.0
    assert candidates[0].end_sec == 2.0


def test_segment_candidates_split_long_ranges(db_session, test_settings) -> None:
    service = DetectionService(db_session, test_settings)

    candidates = service._build_segment_candidates(
        points=[_point(index, 0.9) for index in range(5)],
        frame_interval=1.0,
        threshold=0.5,
        margin=0.0,
        video_duration=10.0,
        settings=_settings(max_segment_duration_sec=2.0),
    )

    assert len(candidates) == 3
    assert [(item.padded_start_sec, item.padded_end_sec) for item in candidates] == [
        (0.0, 2.0),
        (2.0, 4.0),
        (4.0, 5.0),
    ]
    assert all(item.metadata["split_by_max_duration"] is True for item in candidates)
