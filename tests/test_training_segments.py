import json

import numpy as np

from app.core.ai.feature_extractor import ExtractedFeatures
from app.core.video.frame_sampler import FrameSampler
from app.core.video.reader import FrameSample
from app.models.feature import Feature
from app.models.training_video import TrainingVideo
from app.services.feature_service import FeatureService
from app.services.model_service import ModelService


def _video(db_session, test_settings) -> TrainingVideo:
    upload_dir = test_settings.storage_root / "uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)
    (upload_dir / "source.mp4").write_bytes(b"fake-video")
    video = TrainingVideo(
        label_type="positive",
        original_filename="source.mp4",
        stored_filename="source.mp4",
        path="uploads/source.mp4",
        sha256="a" * 64,
        file_size=10,
        extension=".mp4",
        duration=10.0,
        fps=30.0,
        frame_count=300,
        width=1280,
        height=720,
        codec="h264",
        validation_status="valid",
        processing_status="READY",
    )
    db_session.add(video)
    db_session.commit()
    db_session.refresh(video)
    return video


def _create_segment(client, video_id, label, start, end):
    return client.post(
        f"/api/v1/training/videos/{video_id}/segments",
        json={
            "label_type": label,
            "start_sec": start,
            "end_sec": end,
            "memo": f"{label} scene",
        },
    )


def test_training_segment_crud_overlap_and_preview(
    client, db_session, test_settings
) -> None:
    video = _video(db_session, test_settings)

    positive = _create_segment(client, video.id, "positive", 1, 3)
    negative = _create_segment(client, video.id, "negative", 3, 5)
    overlap = _create_segment(client, video.id, "negative", 2, 4)
    too_long = _create_segment(client, video.id, "positive", 9, 11)

    assert positive.status_code == 201
    assert negative.status_code == 201
    assert overlap.status_code == 409
    assert too_long.status_code == 422

    segment_id = positive.json()["data"]["id"]
    updated = client.put(
        f"/api/v1/training/videos/{video.id}/segments/{segment_id}",
        json={
            "label_type": "positive",
            "start_sec": 0.5,
            "end_sec": 2.5,
            "memo": "updated",
        },
    )
    assert updated.status_code == 200
    assert updated.json()["data"]["memo"] == "updated"

    listed = client.get(f"/api/v1/training/videos/{video.id}/segments")
    assert [item["label_type"] for item in listed.json()["data"]] == [
        "positive",
        "negative",
    ]
    videos = client.get("/api/v1/training/videos").json()["data"]
    assert videos[0]["segment_count"] == 2
    assert videos[0]["preview_url"].endswith(f"/{video.id}/preview")

    preview = client.get(
        f"/api/v1/training/videos/{video.id}/preview",
        headers={"Range": "bytes=0-3"},
    )
    assert preview.status_code == 206
    assert preview.content == b"fake"

    deleted = client.delete(
        f"/api/v1/training/videos/{video.id}/segments/{segment_id}"
    )
    assert deleted.status_code == 200
    remaining = client.get(
        f"/api/v1/training/videos/{video.id}/segments"
    ).json()["data"]
    assert [item["label_type"] for item in remaining] == ["negative"]


class _FakeExtractor:
    def __init__(self, settings) -> None:
        self.settings = settings

    def encode_frames(self, frames):
        vectors = np.ones((len(frames), 4), dtype=np.float32)
        return ExtractedFeatures(
            vectors=vectors,
            dtype=str(vectors.dtype),
            shape=tuple(vectors.shape),
            extractor_metadata=self.metadata(),
        )

    def metadata(self):
        return {"extractor": "fake", "model_name": "test"}

    def clear_memory_after_oom(self) -> None:
        pass


class _FakeSampler:
    def __init__(self, settings=None) -> None:
        self.settings = settings

    def sample_labeled_ranges(self, path, ranges, interval_sec):
        for label, start, end in ranges:
            timestamp = start
            while timestamp < end:
                yield label, FrameSample(
                    frame_index=int(timestamp * 10),
                    timestamp_sec=timestamp,
                    rgb_frame=np.zeros((2, 2, 3), dtype=np.uint8),
                )
                timestamp += interval_sec

    def sample(self, path, interval_sec):
        yield FrameSample(
            frame_index=0,
            timestamp_sec=0.0,
            rgb_frame=np.zeros((2, 2, 3), dtype=np.uint8),
        )


def test_segment_feature_extraction_readiness_and_stale_invalidation(
    client, db_session, test_settings, monkeypatch
) -> None:
    video = _video(db_session, test_settings)
    positive = _create_segment(client, video.id, "positive", 1, 3).json()[
        "data"
    ]
    _create_segment(client, video.id, "negative", 5, 7)
    monkeypatch.setattr(
        "app.services.feature_service.GpuService.require_cuda_available",
        lambda self: None,
    )
    monkeypatch.setattr(
        "app.services.feature_service.get_cached_extractor",
        lambda settings: _FakeExtractor(settings),
    )
    monkeypatch.setattr(
        "app.services.feature_service.FrameSampler", _FakeSampler
    )

    service = FeatureService(db_session, test_settings)
    job_id = service.create_training_feature_job(
        video.id, frame_interval_sec=1.0, batch_size=2
    )
    service.run_training_feature_job(job_id)

    features = db_session.query(Feature).order_by(Feature.id).all()
    assert [feature.label_type for feature in features] == [
        "positive",
        "negative",
    ]
    assert [feature.frame_count for feature in features] == [2, 2]
    assert len({feature.segment_signature for feature in features}) == 2
    manifest = json.loads(
        (test_settings.storage_root / features[0].path).read_text()
    )
    assert manifest["label_type"] == "positive"
    assert manifest["segments"] == [[1.0, 3.0]]

    readiness = service.training_readiness()
    assert readiness["positive_feature_count"] == 1
    assert readiness["negative_feature_count"] == 1
    assert readiness["positive_frame_count"] == 2
    assert readiness["negative_frame_count"] == 2
    assert readiness["missing_feature_video_count"] == 0
    assert service.list_missing_feature_video_ids() == []

    # Changing a segment makes only that label's feature stale.
    response = client.put(
        f"/api/v1/training/videos/{video.id}/segments/{positive['id']}",
        json={
            "label_type": "positive",
            "start_sec": 1,
            "end_sec": 4,
            "memo": None,
        },
    )
    assert response.status_code == 200
    readiness = service.training_readiness()
    assert readiness["positive_feature_count"] == 0
    assert readiness["negative_feature_count"] == 1
    assert service.list_missing_feature_video_ids() == [video.id]
    collected = ModelService(db_session, test_settings)._collect_feature_set()
    assert [item.label_type for item in collected] == ["negative"]

    # The next job reuses the negative cache and extracts positive only.
    job_id = service.create_training_feature_job(
        video.id, frame_interval_sec=1.0, batch_size=2
    )
    service.run_training_feature_job(job_id)
    features = db_session.query(Feature).order_by(Feature.id).all()
    assert len(features) == 3
    assert features[-1].label_type == "positive"
    assert features[-1].frame_count == 3
    readiness = service.training_readiness()
    assert readiness["positive_frame_count"] == 3
    assert readiness["missing_feature_video_count"] == 0


def test_legacy_whole_video_feature_still_counts(
    db_session, test_settings
) -> None:
    video = _video(db_session, test_settings)
    manifest_rel = "features/legacy/manifest.json"
    manifest_path = test_settings.storage_root / manifest_rel
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps({"cache_key": "legacy", "frame_count": 4, "chunks": []})
    )
    db_session.add(
        Feature(
            source_video_id=video.id,
            kind="training_frame_features",
            path=manifest_rel,
            dtype="float32",
            shape_json="[4, 4]",
            frame_interval_sec=1.0,
            extractor_json="{}",
            cache_key="legacy",
            status="succeeded",
            label_type=None,
            segment_signature=None,
            frame_count=4,
            created_by_job_id=None,
        )
    )
    db_session.commit()

    service = FeatureService(db_session, test_settings)
    readiness = service.training_readiness()
    assert readiness["positive_feature_count"] == 1
    assert readiness["positive_frame_count"] == 4
    assert service.list_missing_feature_video_ids() == []


def test_frame_sampler_labeled_ranges(monkeypatch, tmp_path) -> None:
    class FakeReader:
        def __init__(self, path) -> None:
            self.path = path

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, traceback) -> None:
            pass

        def iter_frames_range(self, start, end, interval):
            timestamp = start
            while timestamp < end:
                yield FrameSample(int(timestamp), timestamp, object())
                timestamp += interval

    monkeypatch.setattr(
        "app.core.video.frame_sampler.OpenCVVideoReader", FakeReader
    )
    samples = list(
        FrameSampler().sample_labeled_ranges(
            tmp_path / "source.mp4",
            [("positive", 1.0, 3.0), ("negative", 5.0, 6.0)],
            1.0,
        )
    )
    assert [(label, sample.timestamp_sec) for label, sample in samples] == [
        ("positive", 1.0),
        ("positive", 2.0),
        ("negative", 5.0),
    ]
