import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from sqlalchemy.orm import Session

from app.core.ai.openclip_extractor import OpenCLIPFeatureExtractor, get_cached_extractor, is_cuda_oom
from app.core.config import Settings
from app.core.errors import NotFoundError, ValidationAppError
from app.core.video.frame_sampler import FrameSampler
from app.db.session import SessionLocal
from app.db.unit_of_work import UnitOfWork
from app.models.feature import Feature
from app.models.training_video import TrainingVideo
from app.repositories.feature_repository import FeatureRepository
from app.repositories.training_segment_repository import (
    TrainingSegmentRepository,
)
from app.repositories.training_video_repository import TrainingVideoRepository
from app.services.gpu_service import GpuService
from app.services.job_service import JobService
from app.services.performance import CancelChecker, ProgressReporter, TimingCollector
from app.services.pipeline import prefetch_batches
from app.services.settings_service import SettingsService
from app.services.storage_service import StorageService
from app.services.training_plan import (
    TrainingLabelPlan,
    build_training_label_plans,
    feature_matches_plan,
    plan_from_params,
)


class FeatureService:
    def __init__(self, db: Session, settings: Settings) -> None:
        self.db = db
        self.settings = settings
        self.storage = StorageService(settings)
        self.video_repository = TrainingVideoRepository(db)
        self.feature_repository = FeatureRepository(db)
        self.segment_repository = TrainingSegmentRepository(db)
        self.job_service = JobService(db)
        self.settings_service = SettingsService(db, settings)

    def create_training_feature_job(
        self,
        video_id: int,
        frame_interval_sec: float | None = None,
        batch_size: int | None = None,
    ) -> int:
        video = self._require_extractable_video(video_id)

        interval = (
            float(frame_interval_sec)
            if frame_interval_sec is not None
            else float(
                self.settings_service.get_effective(
                    "default_frame_interval_sec",
                    self.settings.default_frame_interval_sec,
                )
            )
        )
        if not math.isfinite(interval) or interval <= 0:
            raise ValidationAppError(
                message="frame_interval_sec must be a positive finite number.",
                detail={"frame_interval_sec": interval},
            )
        batch = (
            int(batch_size)
            if batch_size is not None
            else int(
                self.settings_service.get_effective(
                    "default_training_batch_size",
                    self.settings.default_training_batch_size,
                )
            )
        )
        if batch <= 0:
            raise ValidationAppError(
                message="batch_size must be positive.",
                detail={"batch_size": batch},
            )

        segments = self.segment_repository.list_for_video(video.id)
        plans = build_training_label_plans(video, segments)
        label_plans: list[dict[str, object]] = []
        for plan in plans:
            cache_key = self.cache_key(video, interval, plan)
            cached = self.feature_repository.get_succeeded_by_cache_key(
                cache_key
            )
            if cached is not None and (
                not feature_matches_plan(cached, video, plan)
                or not self._is_cache_valid(cached)
            ):
                cached = None
            label_plans.append(
                {
                    **plan.to_params(),
                    "cache_key": cache_key,
                    "cached_feature_id": cached.id if cached else None,
                }
            )

        plan_signature = hashlib.sha256(
            json.dumps(
                {
                    "video_id": video.id,
                    "frame_interval_sec": interval,
                    "label_plans": [
                        {
                            "label_type": item["label_type"],
                            "signature": item["signature"],
                        }
                        for item in label_plans
                    ],
                },
                sort_keys=True,
                ensure_ascii=True,
            ).encode("utf-8")
        ).hexdigest()
        needs_extraction = any(
            item["cached_feature_id"] is None for item in label_plans
        )
        if needs_extraction:
            # Two jobs for the same plan write to identical chunk and
            # manifest paths and corrupt each other. Return the active
            # job instead of starting a second extraction.
            active = self._active_job_for_plan(plan_signature)
            if active is not None:
                return active
            GpuService(self.settings).require_cuda_available()

        job = self.job_service.create_job(
            "training_feature_extraction",
            {
                "video_id": video_id,
                "frame_interval_sec": interval,
                "batch_size": batch,
                "plan_signature": plan_signature,
                "label_plans": label_plans,
                # Kept for older job displays / retry compatibility.
                "cache_key": label_plans[0]["cache_key"],
                "cached_feature_id": label_plans[0]["cached_feature_id"]
                if not needs_extraction
                else None,
            },
        )
        if not needs_extraction:
            feature_ids = [
                int(item["cached_feature_id"]) for item in label_plans
            ]
            self.job_service.succeed(
                job.id,
                {
                    "feature_id": feature_ids[0],
                    "feature_ids": feature_ids,
                    "cache_hit": True,
                },
            )
        return job.id

    def list_training_features(
        self,
        source_video_id: int | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[Feature]:
        return self.feature_repository.list_training_features(
            source_video_id=source_video_id,
            limit=limit,
            offset=offset,
        )

    def training_readiness(self) -> dict[str, object]:
        current, missing_video_ids = self._current_features()
        summary: dict[str, object] = {
            "positive_feature_count": 0,
            "negative_feature_count": 0,
            "positive_frame_count": 0,
            "negative_frame_count": 0,
            "usable_video_count": len(
                {video_id for video_id, _label in current}
            ),
            "total_feature_count": (
                self.feature_repository.count_training_features()
            ),
            "missing_feature_video_count": len(missing_video_ids),
        }
        for (_video_id, label_type), feature in current.items():
            summary[f"{label_type}_feature_count"] = (
                int(summary[f"{label_type}_feature_count"]) + 1
            )
            summary[f"{label_type}_frame_count"] = (
                int(summary[f"{label_type}_frame_count"])
                + int(feature.frame_count or 0)
            )
        warnings: list[str] = []
        if summary["positive_feature_count"] == 0:
            warnings.append(
                "positive特徴量がありません。"
                "モデル学習には少なくともpositive特徴量が必要です。"
            )
        if summary["negative_feature_count"] == 0:
            warnings.append(
                "negative特徴量がありません。"
                "学習は可能ですが誤検出を抑えにくくなります。"
            )
        summary["warnings"] = warnings
        return summary

    def list_missing_feature_video_ids(self) -> list[int]:
        _current, missing_video_ids = self._current_features()
        return missing_video_ids

    def _current_features(
        self,
    ) -> tuple[dict[tuple[int, str], Feature], list[int]]:
        videos = self.video_repository.list_valid_ready()
        segments_by_video: dict[int, list] = {}
        for segment in self.segment_repository.list_for_videos(
            [video.id for video in videos]
        ):
            segments_by_video.setdefault(segment.training_video_id, []).append(
                segment
            )
        features = [
            feature
            for feature, _video in (
                self.feature_repository.list_succeeded_training_features()
            )
        ]
        current: dict[tuple[int, str], Feature] = {}
        missing_video_ids: list[int] = []
        for video in videos:
            plans = build_training_label_plans(
                video, segments_by_video.get(video.id, [])
            )
            video_missing = False
            for plan in plans:
                candidates = [
                    feature
                    for feature in features
                    if feature.source_video_id == video.id
                    and feature_matches_plan(feature, video, plan)
                ]
                if not candidates:
                    video_missing = True
                    continue
                current[(video.id, plan.label_type)] = max(
                    candidates, key=lambda feature: feature.id
                )
            if video_missing:
                missing_video_ids.append(video.id)
        return current, missing_video_ids

    def run_training_feature_job(self, job_id: int) -> None:
        job_service = JobService(self.db)
        job = job_service._require_job(job_id)
        params = json.loads(job.params_json or "{}")
        label_plan_params = params.get("label_plans") or []
        if label_plan_params and all(
            item.get("cached_feature_id") for item in label_plan_params
        ):
            return
        if not label_plan_params and params.get("cached_feature_id"):
            return

        try:
            if not job_service.start(job_id, "loading_video"):
                return
            video = self._require_extractable_video(int(params["video_id"]))
            interval = float(params["frame_interval_sec"])
            batch_size = int(params["batch_size"])
            if not label_plan_params:
                # Jobs created before segment support.
                plan = TrainingLabelPlan(
                    label_type=video.label_type,
                    segments=(),
                    signature="whole",
                )
                label_plan_params = [
                    {
                        **plan.to_params(),
                        "cache_key": str(params["cache_key"]),
                        "cached_feature_id": None,
                    }
                ]

            pending: dict[str, dict[str, Any]] = {}
            cached_feature_ids: list[int] = []
            for item in label_plan_params:
                if item.get("cached_feature_id"):
                    cached_feature_ids.append(int(item["cached_feature_id"]))
                    continue
                plan = plan_from_params(item)
                pending[plan.label_type] = {
                    "plan": plan,
                    "cache_key": str(item["cache_key"]),
                    "frame_batch": [],
                    "vector_buffer": [],
                    "buffered_vectors": 0,
                    "frame_indices": [],
                    "timestamps": [],
                    "chunk_files": [],
                    "processed": 0,
                    "dtype": "",
                    "feature_dim": 0,
                }
            if not pending:
                return

            video_path = self.storage.resolve_storage_path(video.path)
            extractor = get_cached_extractor(self.settings)
            sampler = FrameSampler(self.settings)
            current_batch_size = max(1, batch_size)
            timings = TimingCollector()
            cancel_checker = CancelChecker(
                job_service,
                job_id,
                self.settings.job_cancel_poll_interval_sec,
            )
            progress = ProgressReporter(
                job_service,
                job_id,
                self.settings.job_progress_min_interval_sec,
            )

            def write_chunk(label_type: str) -> None:
                state = pending[label_type]
                if not state["vector_buffer"]:
                    return
                vectors = (
                    state["vector_buffer"][0]
                    if len(state["vector_buffer"]) == 1
                    else np.concatenate(state["vector_buffer"], axis=0)
                )
                with timings.measure("cache_write_sec"):
                    state["chunk_files"].append(
                        self._write_feature_chunk(
                            video,
                            state["cache_key"],
                            len(state["chunk_files"]),
                            vectors,
                        )
                    )
                state["vector_buffer"] = []
                state["buffered_vectors"] = 0
                job_service.update_checkpoint(job_id, checkpoint())

            def flush(label_type: str, *, final: bool = False) -> None:
                nonlocal current_batch_size
                state = pending[label_type]
                if state["frame_batch"]:
                    vectors, current_batch_size = (
                        self._encode_with_batch_reduction(
                            extractor,
                            state["frame_batch"],
                            current_batch_size,
                            job_id,
                            job_service,
                            timings,
                        )
                    )
                    state["dtype"] = str(vectors.dtype)
                    state["feature_dim"] = (
                        int(vectors.shape[1])
                        if len(vectors.shape) > 1
                        else 0
                    )
                    state["vector_buffer"].append(vectors)
                    state["buffered_vectors"] += len(vectors)
                    state["processed"] += len(state["frame_batch"])
                    state["frame_batch"] = []
                if final or state["buffered_vectors"] >= max(
                    1, self.settings.feature_chunk_frames
                ):
                    write_chunk(label_type)

            def checkpoint() -> dict[str, object]:
                return {
                    "labels": {
                        label: {
                            "cache_key": state["cache_key"],
                            "frame_count": state["processed"],
                            "chunks": state["chunk_files"],
                        }
                        for label, state in pending.items()
                    }
                }

            ranges = [
                (label, start, end)
                for label, state in pending.items()
                for start, end in state["plan"].segments
            ]
            if ranges:
                samples = sampler.sample_labeled_ranges(
                    video_path, sorted(ranges, key=lambda item: item[1]), interval
                )
            else:
                whole_label = next(iter(pending))
                samples = (
                    (whole_label, sample)
                    for sample in sampler.sample(video_path, interval)
                )

            progress.update(5, "sampling_frames", force=True)
            for batch in prefetch_batches(samples, current_batch_size):
                if cancel_checker.is_cancel_requested():
                    job_service.cancel(
                        job_id,
                        {**checkpoint(), "timings": timings.summary()},
                    )
                    return
                for label_type, sample in batch:
                    state = pending[label_type]
                    state["frame_batch"].append(sample.rgb_frame)
                    state["frame_indices"].append(sample.frame_index)
                    state["timestamps"].append(sample.timestamp_sec)
                    if len(state["frame_batch"]) >= current_batch_size:
                        flush(label_type)
                progress.update(50, "extracting_features")

            for label_type in list(pending):
                flush(label_type, final=True)

            empty_labels = [
                label
                for label, state in pending.items()
                if not state["chunk_files"]
            ]
            if empty_labels:
                raise ValidationAppError(
                    message=(
                        "No frames were sampled for some training labels."
                    ),
                    detail={
                        "video_id": video.id,
                        "frame_interval_sec": interval,
                        "labels": empty_labels,
                    },
                    suggested_action=(
                        "Widen the segment or lower the frame interval."
                    ),
                )

            extractor_metadata = extractor.metadata()
            features: list[Feature] = []
            for label_type, state in pending.items():
                plan: TrainingLabelPlan = state["plan"]
                feature_path = self._feature_output_path(
                    video, state["cache_key"]
                )
                feature_path.parent.mkdir(parents=True, exist_ok=True)
                manifest = {
                    "version": 2,
                    "cache_key": state["cache_key"],
                    "source_video_id": video.id,
                    "label_type": label_type,
                    "segments": [
                        list(segment) for segment in plan.segments
                    ],
                    "segment_signature": plan.signature,
                    "frame_interval_sec": interval,
                    "extractor": extractor_metadata,
                    "dtype": state["dtype"],
                    "shape": [state["processed"], state["feature_dim"]],
                    "frame_count": state["processed"],
                    "chunks": state["chunk_files"],
                    "frame_indices": state["frame_indices"],
                    "timestamps": state["timestamps"],
                }
                feature_path.write_text(
                    json.dumps(manifest, ensure_ascii=True),
                    encoding="utf-8",
                )
                features.append(
                    Feature(
                        source_video_id=video.id,
                        kind="training_frame_features",
                        path=self.storage.relative_path(feature_path),
                        dtype=state["dtype"],
                        shape_json=json.dumps(
                            [state["processed"], state["feature_dim"]],
                            ensure_ascii=True,
                        ),
                        frame_interval_sec=interval,
                        extractor_json=json.dumps(
                            extractor_metadata, ensure_ascii=True
                        ),
                        cache_key=state["cache_key"],
                        status="succeeded",
                        label_type=label_type,
                        segment_signature=plan.signature,
                        frame_count=state["processed"],
                        created_by_job_id=job_id,
                    )
                )
            with UnitOfWork(self.db):
                for feature in features:
                    self.feature_repository.add(feature)
            feature_ids = cached_feature_ids + [feature.id for feature in features]
            job_service.succeed(
                job_id,
                {
                    "feature_id": feature_ids[0],
                    "feature_ids": feature_ids,
                    "cache_hit": False,
                    "frame_count": sum(
                        state["processed"] for state in pending.values()
                    ),
                    "labels": sorted(pending),
                    "timings": timings.summary(),
                },
            )
        except Exception as exc:
            code = getattr(exc, "error_code", exc.__class__.__name__)
            message = getattr(exc, "message", str(exc))
            job_service.fail(job_id, code, message)
            job_service.log(job_id, "error", "feature_extraction", message)

    def cache_key(
        self,
        video: TrainingVideo,
        frame_interval_sec: float,
        plan: TrainingLabelPlan | None = None,
    ) -> str:
        payload: dict[str, object] = {
            "sha256": video.sha256,
            "frame_interval_sec": frame_interval_sec,
            "extractor": "openclip",
            "model_name": self.settings.openclip_model_name,
            "pretrained": self.settings.openclip_pretrained,
            "feature_dtype": self.settings.openclip_feature_dtype,
        }
        if plan is not None and not plan.is_whole_video:
            payload["label_type"] = plan.label_type
            payload["segments"] = [list(item) for item in plan.segments]
            payload["segment_signature"] = plan.signature
        serialized = json.dumps(payload, sort_keys=True, ensure_ascii=True)
        return hashlib.sha256(serialized.encode("utf-8")).hexdigest()

    def _require_extractable_video(self, video_id: int) -> TrainingVideo:
        video = self.video_repository.get(video_id)
        if video is None:
            raise NotFoundError(
                message="Training video was not found.",
                detail={"video_id": video_id},
            )
        if video.processing_status == "WARNING_OPENCV_UNREADABLE":
            raise ValidationAppError(
                message="Training video is not readable by OpenCV.",
                detail={
                    "video_id": video_id,
                    "processing_status": video.processing_status,
                },
                suggested_action="Re-upload a codec OpenCV can read or create a proxy video.",
            )
        if video.processing_status != "READY":
            raise ValidationAppError(
                message="Training video is not ready for feature extraction.",
                detail={
                    "video_id": video_id,
                    "processing_status": video.processing_status,
                },
            )
        return video

    def _feature_output_path(self, video: TrainingVideo, cache_key: str) -> Path:
        return self.storage.ensure_under_root(
            self.settings.features_dir
            / f"training_video_{video.id}"
            / cache_key
            / "manifest.json"
        )

    def _write_feature_chunk(
        self,
        video: TrainingVideo,
        cache_key: str,
        chunk_index: int,
        vectors: np.ndarray,
    ) -> dict[str, Any]:
        chunk_path = self.storage.ensure_under_root(
            self.settings.features_dir
            / f"training_video_{video.id}"
            / cache_key
            / f"features_{chunk_index:06d}.npy"
        )
        chunk_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(chunk_path, vectors)
        return {
            "index": chunk_index,
            "path": self.storage.relative_path(chunk_path),
            "shape": list(vectors.shape),
            "dtype": str(vectors.dtype),
        }

    def _encode_with_batch_reduction(
        self,
        extractor: OpenCLIPFeatureExtractor,
        frame_batch: list[Any],
        current_batch_size: int,
        job_id: int,
        job_service: JobService,
        timings: TimingCollector | None = None,
    ) -> tuple[np.ndarray, int]:
        outputs: list[np.ndarray] = []
        index = 0
        while index < len(frame_batch):
            size = min(current_batch_size, len(frame_batch) - index)
            while True:
                try:
                    subset = frame_batch[index : index + size]
                    encoded = extractor.encode_frames(subset)
                    if timings is not None:
                        for name, seconds in encoded.timings.items():
                            timings.add(name, seconds)
                    outputs.append(encoded.vectors)
                    index += size
                    break
                except Exception as exc:
                    if not is_cuda_oom(exc) or size <= 1:
                        raise
                    extractor.clear_memory_after_oom()
                    size = max(1, size // 2)
                    current_batch_size = size
                    job_service.log(
                        job_id,
                        "warning",
                        "auto_batch_reduction",
                        "CUDA OOM detected. Batch size was reduced.",
                        {"new_batch_size": current_batch_size},
                    )
        return np.concatenate(outputs, axis=0), current_batch_size

    def _active_job_for_plan(self, plan_signature: str) -> int | None:
        for job in self.job_service.repository.list_active_by_type(
            "training_feature_extraction"
        ):
            try:
                params = json.loads(job.params_json or "{}")
            except json.JSONDecodeError:
                continue
            if params.get("plan_signature") == plan_signature:
                return job.id
        return None

    def _is_cache_valid(self, feature: Feature) -> bool:
        try:
            manifest_path = self.storage.resolve_storage_path(feature.path)
            if not manifest_path.exists():
                return False
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest.get("cache_key") != feature.cache_key:
                return False
            chunks = manifest.get("chunks", [])
            if not chunks:
                return False
            total_rows = 0
            for chunk in chunks:
                chunk_path = self.storage.resolve_storage_path(str(chunk["path"]))
                if not chunk_path.exists():
                    return False
                # Existence alone let truncated/corrupt chunks count as a
                # cache hit; verify the .npy header and shape instead.
                vectors = np.load(chunk_path, mmap_mode="r")
                if list(vectors.shape) != list(chunk.get("shape") or []):
                    return False
                if str(vectors.dtype) != str(chunk.get("dtype")):
                    return False
                total_rows += int(vectors.shape[0])
            return total_rows == int(manifest.get("frame_count") or -1)
        except Exception:
            return False


def run_training_feature_job(job_id: int) -> None:
    db = SessionLocal()
    try:
        from app.core.config import get_settings

        FeatureService(db, get_settings()).run_training_feature_job(job_id)
    finally:
        db.close()
