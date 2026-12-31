import hashlib
import json
import math
import re
import shutil
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from sqlalchemy import update
from sqlalchemy.orm import Session

from app.core.ai.openclip_extractor import OpenCLIPFeatureExtractor, get_cached_extractor, is_cuda_oom
from app.core.config import Settings, get_settings
from app.core.errors import ConflictError, NotFoundError, ValidationAppError
from app.core.video.reader import OpenCVVideoReader
from app.db.session import SessionLocal
from app.db.unit_of_work import UnitOfWork
from app.models.feedback import DetectionFeedback
from app.models.feature import Feature
from app.models.model import AiModel, ModelVersion
from app.models.training_video import TrainingVideo
from app.repositories.detection_repository import DetectionRepository
from app.repositories.feedback_repository import FeedbackRepository
from app.repositories.feature_repository import FeatureRepository
from app.repositories.model_repository import ModelRepository
from app.repositories.training_segment_repository import (
    TrainingSegmentRepository,
)
from app.services.gpu_service import GpuService
from app.services.job_service import JobService
from app.services.performance import TimingCollector
from app.services.settings_service import SettingsService
from app.services.storage_service import StorageService
from app.services.training_plan import (
    build_training_label_plans,
    feature_matches_plan,
)


@dataclass(frozen=True)
class TrainingFeatureItem:
    source_kind: str
    label_type: str
    path: str
    frame_count: int
    cache_key: str
    extractor_json: str
    feature_id: int | None = None
    source_video_id: int | None = None
    feedback_id: int | None = None
    sha256: str | None = None


class ModelService:
    def __init__(self, db: Session, settings: Settings) -> None:
        self.db = db
        self.settings = settings
        self.storage = StorageService(settings)
        self.model_repository = ModelRepository(db)
        self.feature_repository = FeatureRepository(db)
        self.segment_repository = TrainingSegmentRepository(db)
        self.feedback_repository = FeedbackRepository(db)
        self.detection_repository = DetectionRepository(db)
        self.job_service = JobService(db)
        self.settings_service = SettingsService(db, settings)

    def create_model(self, name: str, description: str | None = None) -> AiModel:
        model = AiModel(name=name.strip(), description=description)
        if not model.name:
            raise ValidationAppError(
                message="Model name is required.",
                suggested_action="Enter a non-empty model name.",
            )
        with UnitOfWork(self.db):
            self.model_repository.add_model(model)
        self.db.refresh(model)
        return model

    def list_models(self) -> list[AiModel]:
        return self.model_repository.list_models()

    def get_model(self, model_id: int) -> AiModel:
        model = self.model_repository.get_model(model_id)
        if model is None:
            raise NotFoundError(
                message="Model was not found.",
                detail={"model_id": model_id},
            )
        return model

    def list_versions(self, model_id: int) -> list[ModelVersion]:
        self.get_model(model_id)
        return self.model_repository.list_versions(model_id)

    def get_active_version(self, model: AiModel) -> ModelVersion | None:
        return self.model_repository.get_active_version(model)

    def create_training_job(
        self,
        model_id: int,
        parent_version_id: int | None = None,
        threshold: float | None = None,
        feature_ids: list[int] | None = None,
        include_feedback: bool = False,
        feedback_ids: list[int] | None = None,
    ) -> int:
        model = self.get_model(model_id)
        if threshold is not None and (
            not math.isfinite(threshold) or not 0.0 <= threshold <= 1.0
        ):
            raise ValidationAppError(
                message="threshold must be between 0.0 and 1.0.",
                detail={"threshold": threshold},
            )
        self._ensure_no_active_training_job(model.id)
        normalized_feature_ids = self._normalize_feature_ids(feature_ids)
        normalized_feedback_ids = self._normalize_feedback_ids(feedback_ids)
        if normalized_feedback_ids and not include_feedback:
            raise ValidationAppError(
                message="feedback_ids require include_feedback=true.",
                suggested_action="Set include_feedback to true or omit feedback_ids.",
            )
        if include_feedback:
            GpuService(self.settings).require_cuda_available()
        if parent_version_id is not None:
            parent = self.model_repository.get_version(parent_version_id)
            if parent is None or parent.model_id != model.id:
                raise ValidationAppError(
                    message="Parent version does not belong to the model.",
                    detail={
                        "model_id": model_id,
                        "parent_version_id": parent_version_id,
                    },
                )
        # Claim the model atomically in the same transaction as the job
        # row. The earlier check-then-create let two concurrent requests
        # both pass the active-job check and start training.
        job = self.job_service.create_job(
            "model_training",
            {
                "model_id": model_id,
                "parent_version_id": parent_version_id,
                "threshold": threshold,
                "feature_ids": normalized_feature_ids,
                "include_feedback": include_feedback,
                "feedback_ids": normalized_feedback_ids,
                # If the active version changes during training (e.g. a
                # rollback), completion must not overwrite that choice.
                "base_active_version_id": model.active_version_id,
            },
            commit=False,
        )
        claimed = self.db.execute(
            update(AiModel)
            .where(
                AiModel.id == model.id,
                AiModel.training_job_id.is_(None),
            )
            .values(training_job_id=job.id)
        )
        if not claimed.rowcount:
            self.db.rollback()
            self.db.expire_all()
            active_job_id = self.get_model(model_id).training_job_id
            raise ConflictError(
                message="A model training job is already active for this model.",
                detail={"model_id": model_id, "job_id": active_job_id},
                suggested_action="Wait for the active job to finish or cancel it.",
            )
        self.db.commit()
        return job.id

    def _release_training_claim(self, job_id: int) -> None:
        self.db.execute(
            update(AiModel)
            .where(AiModel.training_job_id == job_id)
            .values(training_job_id=None)
        )
        self.db.commit()
        self.db.expire_all()

    def rollback(self, model_id: int, version_id: int) -> AiModel:
        model = self.get_model(model_id)
        version = self.model_repository.get_version(version_id)
        if version is None or version.model_id != model.id:
            raise ValidationAppError(
                message="Rollback target version does not belong to the model.",
                detail={"model_id": model_id, "version_id": version_id},
            )
        if version.status != "ready":
            raise ValidationAppError(
                message="Rollback target version is not ready.",
                detail={"version_id": version_id, "status": version.status},
            )
        with UnitOfWork(self.db):
            model.active_version_id = version.id
        self.job_service.log(
            version.created_by_job_id,
            "info",
            "rollback",
            "Model active version was changed.",
            {"model_id": model.id, "active_version_id": version.id},
        ) if version.created_by_job_id else None
        self.db.refresh(model)
        return model

    def run_model_training_job(self, job_id: int) -> None:
        job_service = JobService(self.db)
        job = job_service._require_job(job_id)
        params = json.loads(job.params_json or "{}")
        temp_dir: Path | None = None
        try:
            if not job_service.start(job_id, "collecting_features"):
                self._release_training_claim(job_id)
                return
            model = self.get_model(int(params["model_id"]))
            parent_version_id = params.get("parent_version_id")
            requested_threshold = params.get("threshold")
            requested_feature_ids = params.get("feature_ids")
            include_feedback = bool(params.get("include_feedback"))
            requested_feedback_ids = params.get("feedback_ids")
            features = self._collect_feature_set(
                requested_feature_ids,
                include_feedback=include_feedback,
                feedback_ids=requested_feedback_ids,
                job_id=job_id,
                job_service=job_service,
            )
            positive_items = [item for item in features if item.label_type == "positive"]
            negative_items = [item for item in features if item.label_type == "negative"]
            if not positive_items:
                raise ValidationAppError(
                    message="At least one positive training feature is required.",
                    suggested_action="Upload a positive video and run feature extraction first.",
                )

            extractor = self._validate_extractor_compatibility(features)
            timings = TimingCollector()
            job_service.update_progress(job_id, 20, "computing_centroids")
            # One pass per label: count/sum/Gram matrix are enough for
            # both the centroid and score mean/variance, so feature
            # chunks are no longer re-read for each statistic.
            with timings.measure("feature_aggregation_sec"):
                positive_aggregate = self._aggregate_features(positive_items)
                negative_aggregate = (
                    self._aggregate_features(negative_items)
                    if negative_items
                    else None
                )
            positive_centroid, positive_count = self._centroid_from_aggregate(
                positive_aggregate
            )
            negative_centroid: np.ndarray | None = None
            negative_count = 0
            if negative_aggregate is not None:
                negative_centroid, negative_count = (
                    self._centroid_from_aggregate(negative_aggregate)
                )

            if job_service.is_cancel_requested(job_id):
                job_service.cancel(job_id, {"stage": "computing_centroids"})
                self._release_training_claim(job_id)
                return

            job_service.update_progress(job_id, 55, "estimating_threshold")
            positive_score_stats = self._score_stats_from_aggregate(
                positive_aggregate, positive_centroid
            )
            threshold = (
                float(requested_threshold)
                if requested_threshold is not None
                else self._initial_threshold(positive_score_stats)
            )
            negative_score_stats = (
                self._score_stats_from_aggregate(
                    negative_aggregate, positive_centroid
                )
                if negative_aggregate is not None
                else {"count": 0, "mean": None, "std": None}
            )
            margin = 0.05 if negative_items else 0.0

            version_number = self._next_version_number(model.id)
            version_name = f"v{version_number}"
            temp_dir, final_dir = self._version_paths(model.id, version_name, job_id)
            shutil.rmtree(temp_dir, ignore_errors=True)
            temp_dir.mkdir(parents=True, exist_ok=True)
            job_service.update_progress(job_id, 75, "saving_artifacts")
            artifact_path, feature_set_path, artifact_payload = self._write_artifacts(
                temp_dir=temp_dir,
                features=features,
                extractor=extractor,
                positive_centroid=positive_centroid,
                negative_centroid=negative_centroid,
                threshold=threshold,
                margin=margin,
                positive_count=positive_count,
                negative_count=negative_count,
                positive_score_stats=positive_score_stats,
                negative_score_stats=negative_score_stats,
            )

            if job_service.is_cancel_requested(job_id):
                shutil.rmtree(temp_dir, ignore_errors=True)
                job_service.cancel(job_id, {"stage": "saving_artifacts"})
                self._release_training_claim(job_id)
                return

            if final_dir.exists():
                raise ValidationAppError(
                    message="Model version artifact directory already exists.",
                    detail={"path": self.storage.relative_path(final_dir)},
                    suggested_action="Retry the training job.",
                )
            final_dir.parent.mkdir(parents=True, exist_ok=True)
            temp_dir.replace(final_dir)
            if job_service.is_cancel_requested(job_id):
                shutil.rmtree(final_dir, ignore_errors=True)
                job_service.cancel(job_id, {"stage": "saving_artifacts"})
                self._release_training_claim(job_id)
                return
            artifact_rel = self.storage.relative_path(final_dir / artifact_path.name)
            feature_set_rel = self.storage.relative_path(final_dir / feature_set_path.name)

            version = ModelVersion(
                model_id=model.id,
                version=version_name,
                parent_version_id=parent_version_id,
                status="ready",
                artifact_path=artifact_rel,
                feature_set_path=feature_set_rel,
                thresholds_json=json.dumps(
                    artifact_payload["thresholds"],
                    ensure_ascii=True,
                ),
                metrics_json=json.dumps(artifact_payload["metrics"], ensure_ascii=True),
                extractor_json=json.dumps(extractor, ensure_ascii=True),
                matcher_json=json.dumps(artifact_payload["matcher"], ensure_ascii=True),
                cluster_json=json.dumps(artifact_payload["cluster"], ensure_ascii=True),
                classifier_json=json.dumps(
                    artifact_payload["classifier"],
                    ensure_ascii=True,
                ),
                created_by_job_id=job_id,
            )
            base_active_version_id = params.get("base_active_version_id")
            with UnitOfWork(self.db):
                self.model_repository.add_version(version)
                self.db.flush()
                active_condition = (
                    AiModel.active_version_id.is_(None)
                    if base_active_version_id is None
                    else AiModel.active_version_id == base_active_version_id
                )
                activated = self.db.execute(
                    update(AiModel)
                    .where(AiModel.id == model.id, active_condition)
                    .values(
                        active_version_id=version.id,
                        training_job_id=None,
                    )
                )
                active_version_changed = bool(activated.rowcount)
                if not active_version_changed:
                    # A rollback (or another activation) happened during
                    # training; keep that choice and only release the
                    # training claim.
                    self.db.execute(
                        update(AiModel)
                        .where(AiModel.training_job_id == job_id)
                        .values(training_job_id=None)
                    )
            self.db.expire_all()
            self.db.refresh(version)
            if not active_version_changed:
                job_service.log(
                    job_id,
                    "warning",
                    "model_training",
                    (
                        "Active version changed during training; "
                        "the new version was not activated."
                    ),
                    {"model_id": model.id, "model_version_id": version.id},
                )
            job_service.succeed(
                job_id,
                {
                    "model_id": model.id,
                    "model_version_id": version.id,
                    "version": version.version,
                    "artifact_path": version.artifact_path,
                    "positive_feature_count": len(positive_items),
                    "negative_feature_count": len(negative_items),
                    "include_feedback": include_feedback,
                    "active_version_changed": active_version_changed,
                    "timings": timings.summary(),
                },
            )
        except Exception as exc:
            if temp_dir is not None:
                shutil.rmtree(temp_dir, ignore_errors=True)
            code = getattr(exc, "error_code", exc.__class__.__name__)
            message = getattr(exc, "message", str(exc))
            job_service.fail(job_id, code, message)
            job_service.log(job_id, "error", "model_training", message)
            self._release_training_claim(job_id)

    def _ensure_no_active_training_job(self, model_id: int) -> None:
        for job in self.job_service.repository.list_active_by_type("model_training"):
            params = json.loads(job.params_json or "{}")
            if params.get("model_id") == model_id:
                raise ConflictError(
                    message="A model training job is already active for this model.",
                    detail={"model_id": model_id, "job_id": job.id, "status": job.status},
                    suggested_action="Wait for the active job to finish or cancel it.",
                )

    def _normalize_feature_ids(self, feature_ids: list[int] | None) -> list[int] | None:
        if feature_ids is None:
            return None
        normalized = sorted({int(feature_id) for feature_id in feature_ids})
        if not normalized:
            raise ValidationAppError(
                message="feature_ids must not be empty when provided.",
                suggested_action="Omit feature_ids to use all completed training features.",
            )
        return normalized

    def _normalize_feedback_ids(self, feedback_ids: list[int] | None) -> list[int] | None:
        if feedback_ids is None:
            return None
        normalized = sorted({int(feedback_id) for feedback_id in feedback_ids})
        if not normalized:
            raise ValidationAppError(
                message="feedback_ids must not be empty when provided.",
                suggested_action="Omit feedback_ids to use all usable feedback.",
            )
        return normalized

    def _collect_feature_set(
        self,
        feature_ids: list[int] | None = None,
        include_feedback: bool = False,
        feedback_ids: list[int] | None = None,
        job_id: int | None = None,
        job_service: JobService | None = None,
    ) -> list[TrainingFeatureItem]:
        feature_rows = self.feature_repository.list_succeeded_training_features(feature_ids)
        segments_by_video: dict[int, list] = {}
        for segment in self.segment_repository.list_for_videos(
            sorted({video.id for _feature, video in feature_rows})
        ):
            segments_by_video.setdefault(segment.training_video_id, []).append(
                segment
            )
        valid_features = []
        for feature, video in feature_rows:
            if not self._feature_manifest_exists(feature):
                continue
            plans = build_training_label_plans(
                video, segments_by_video.get(video.id, [])
            )
            # Features extracted for an older segment layout are stale:
            # training on them would silently use the wrong scenes.
            if not any(
                feature_matches_plan(feature, video, plan) for plan in plans
            ):
                continue
            valid_features.append(self._training_feature_item(feature, video))
        if feature_ids is None:
            # Default training uses the latest feature set per video and
            # label. Mixing every historical extraction double-weights
            # videos that were re-extracted and fails outright when
            # extractor settings changed between extractions.
            seen: set[tuple[int | None, str]] = set()
            latest_features = []
            for item in valid_features:
                key = (item.source_video_id, item.label_type)
                if key in seen:
                    continue
                seen.add(key)
                latest_features.append(item)
            valid_features = latest_features
        if feature_ids is not None:
            found_ids = {item.feature_id for item in valid_features}
            missing_ids = sorted(set(feature_ids) - found_ids)
            if missing_ids:
                raise ValidationAppError(
                    message="Some requested training features are missing or not usable.",
                    detail={"missing_feature_ids": missing_ids},
                    suggested_action="Use succeeded training features with existing manifests.",
                )
        feedback_features: list[TrainingFeatureItem] = []
        if include_feedback:
            feedback_features = self._collect_feedback_feature_set(
                feedback_ids=feedback_ids,
                job_id=job_id,
                job_service=job_service,
            )
        elif feedback_ids is not None:
            raise ValidationAppError(
                message="feedback_ids require include_feedback=true.",
                suggested_action="Set include_feedback to true or omit feedback_ids.",
            )
        all_features = [*valid_features, *feedback_features]
        if not all_features:
            raise ValidationAppError(
                message="No completed training features were found.",
                suggested_action="Run feature extraction for training videos first.",
            )
        return all_features

    def _training_feature_item(
        self,
        feature: Feature,
        video: TrainingVideo,
    ) -> TrainingFeatureItem:
        return TrainingFeatureItem(
            source_kind="training_video",
            label_type=feature.label_type or video.label_type,
            path=feature.path,
            frame_count=feature.frame_count,
            cache_key=feature.cache_key,
            extractor_json=feature.extractor_json,
            feature_id=feature.id,
            source_video_id=video.id,
            sha256=video.sha256,
        )

    def _feature_manifest_exists(self, feature: Feature) -> bool:
        try:
            return self.storage.resolve_storage_path(feature.path).exists()
        except Exception:
            return False

    def _collect_feedback_feature_set(
        self,
        feedback_ids: list[int] | None,
        job_id: int | None,
        job_service: JobService | None,
    ) -> list[TrainingFeatureItem]:
        feedback_items = self.feedback_repository.list_for_model_training(feedback_ids)
        if feedback_ids is not None:
            found_ids = {feedback.id for feedback in feedback_items}
            missing_ids = sorted(set(feedback_ids) - found_ids)
            if missing_ids:
                raise ValidationAppError(
                    message="Some requested feedback items are missing or not usable.",
                    detail={"missing_feedback_ids": missing_ids},
                    suggested_action="Use positive or negative feedback items.",
                )
        items: list[TrainingFeatureItem] = []
        extractor = get_cached_extractor(self.settings) if feedback_items else None
        for feedback in feedback_items:
            item = self._ensure_feedback_feature(
                feedback,
                extractor=extractor,
                job_id=job_id,
                job_service=job_service,
            )
            if item is not None:
                items.append(item)
        if feedback_ids is not None:
            # Explicitly requested feedback must not silently drop out
            # (e.g. its detection is no longer succeeded).
            usable_ids = {item.feedback_id for item in items}
            missing_ids = sorted(set(feedback_ids) - usable_ids)
            if missing_ids:
                raise ValidationAppError(
                    message="Some requested feedback items are not usable for training.",
                    detail={"missing_feedback_ids": missing_ids},
                    suggested_action="Use feedback from succeeded detections.",
                )
        return items

    def _ensure_feedback_feature(
        self,
        feedback: DetectionFeedback,
        extractor: OpenCLIPFeatureExtractor | None,
        job_id: int | None,
        job_service: JobService | None,
    ) -> TrainingFeatureItem | None:
        if feedback.label == "ignore":
            return None
        detection = self.detection_repository.get(feedback.detection_result_id)
        if detection is None or detection.status != "succeeded":
            return None
        segment = (
            self.detection_repository.get_segment(feedback.segment_id)
            if feedback.segment_id is not None
            else None
        )
        if segment is not None and segment.detection_result_id != detection.id:
            return None
        if segment is None and (feedback.start_sec is None or feedback.end_sec is None):
            return None

        if extractor is None:
            extractor = get_cached_extractor(self.settings)
        extractor_metadata = extractor.metadata()
        cache_key = self._feedback_cache_key(feedback, extractor_metadata)
        manifest_path = self._feedback_feature_manifest_path(feedback, cache_key)
        if manifest_path.exists() and self._feedback_manifest_valid(manifest_path):
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            return self._feedback_feature_item(feedback, manifest, cache_key)

        video_path = self.storage.resolve_storage_path(detection.source_video_path)
        timestamps = self._feedback_sample_timestamps(feedback, segment)
        frames = self._read_feedback_frames(video_path, timestamps)
        try:
            vectors = extractor.encode_frames(frames).vectors
        except Exception as exc:
            if is_cuda_oom(exc):
                extractor.clear_memory_after_oom()
            raise
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        chunk_path = manifest_path.with_name("features_000000.npy")
        np.save(chunk_path, vectors)
        manifest = {
            "version": 1,
            "cache_key": cache_key,
            "source": "feedback",
            "feedback_id": feedback.id,
            "detection_result_id": feedback.detection_result_id,
            "segment_id": feedback.segment_id,
            "label_type": feedback.label,
            "extractor": extractor_metadata,
            "dtype": str(vectors.dtype),
            "shape": list(vectors.shape),
            "frame_count": int(vectors.shape[0]),
            "sampling": {
                "strategy": "segment_even_sampling",
                "timestamps_sec": timestamps,
                "max_frames_per_segment": self._feedback_max_frames_per_segment(),
                "min_frame_interval_sec": self._feedback_min_frame_interval_sec(),
            },
            "chunks": [
                {
                    "index": 0,
                    "path": self.storage.relative_path(chunk_path),
                    "shape": list(vectors.shape),
                    "dtype": str(vectors.dtype),
                }
            ],
        }
        manifest_path.write_text(
            json.dumps(manifest, ensure_ascii=True, indent=2),
            encoding="utf-8",
        )
        if job_service is not None and job_id is not None:
            job_service.log(
                job_id,
                "info",
                "feedback_feature",
                "Feedback feature was generated.",
                {"feedback_id": feedback.id, "path": self.storage.relative_path(manifest_path)},
            )
        return self._feedback_feature_item(feedback, manifest, cache_key)

    def _feedback_cache_key(
        self,
        feedback: DetectionFeedback,
        extractor_metadata: dict[str, object],
    ) -> str:
        payload = {
            "feedback_id": feedback.id,
            "detection_result_id": feedback.detection_result_id,
            "segment_id": feedback.segment_id,
            "label": feedback.label,
            "start_sec": feedback.start_sec,
            "end_sec": feedback.end_sec,
            "sampling": {
                "strategy": "segment_even_sampling",
                "max_frames_per_segment": self._feedback_max_frames_per_segment(),
                "min_frame_interval_sec": self._feedback_min_frame_interval_sec(),
            },
            "extractor": extractor_metadata,
        }
        serialized = json.dumps(payload, sort_keys=True, ensure_ascii=True)
        return hashlib.sha256(serialized.encode("utf-8")).hexdigest()

    def _feedback_feature_manifest_path(
        self,
        feedback: DetectionFeedback,
        cache_key: str,
    ) -> Path:
        return self.storage.ensure_under_root(
            self.settings.features_dir
            / "feedback"
            / f"feedback_{feedback.id}"
            / cache_key
            / "manifest.json"
        )

    def _feedback_manifest_valid(self, manifest_path: Path) -> bool:
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            chunks = manifest.get("chunks", [])
            if not chunks:
                return False
            return all(
                self.storage.resolve_storage_path(str(chunk["path"])).exists()
                for chunk in chunks
            )
        except Exception:
            return False

    def _feedback_feature_item(
        self,
        feedback: DetectionFeedback,
        manifest: dict[str, object],
        cache_key: str,
    ) -> TrainingFeatureItem:
        return TrainingFeatureItem(
            source_kind="feedback",
            label_type=feedback.label,
            path=self.storage.relative_path(
                self._feedback_feature_manifest_path(feedback, cache_key)
            ),
            frame_count=int(manifest.get("frame_count") or 1),
            cache_key=cache_key,
            extractor_json=json.dumps(manifest["extractor"], ensure_ascii=True),
            feedback_id=feedback.id,
            sha256=str(json.loads(feedback.metadata_json).get("source_sha256", "")),
        )

    def _feedback_sample_timestamps(
        self,
        feedback: DetectionFeedback,
        segment: Any | None,
    ) -> list[float]:
        if segment is not None:
            # Padding is export context, not part of the labelled scene;
            # sampling it would train on neighbouring content.
            start = float(segment.start_sec)
            end = float(segment.end_sec)
            representative = float(segment.representative_timestamp_sec)
        else:
            start = float(feedback.start_sec or 0.0)
            end = float(feedback.end_sec or start)
            metadata = json.loads(feedback.metadata_json)
            representative = float(
                metadata.get("representative_timestamp_sec")
                or (start + max(0.0, end - start) / 2)
            )
        if end <= start:
            return [round(max(0.0, representative), 6)]
        duration = end - start
        max_frames = max(1, self._feedback_max_frames_per_segment())
        min_interval = max(0.01, self._feedback_min_frame_interval_sec())
        count = min(max_frames, max(1, int(duration / min_interval) + 1))
        if count <= 1:
            return [round(max(0.0, representative), 6)]
        step = duration / (count + 1)
        timestamps = [start + (step * (index + 1)) for index in range(count)]
        if start <= representative <= end:
            middle = len(timestamps) // 2
            timestamps[middle] = representative
        return [round(max(0.0, timestamp), 6) for timestamp in timestamps]

    def _feedback_max_frames_per_segment(self) -> int:
        return int(
            self.settings_service.get_effective(
                "feedback_max_frames_per_segment",
                self.settings.feedback_max_frames_per_segment,
            )
        )

    def _feedback_min_frame_interval_sec(self) -> float:
        return float(
            self.settings_service.get_effective(
                "feedback_min_frame_interval_sec",
                self.settings.feedback_min_frame_interval_sec,
            )
        )

    def _read_feedback_frames(self, video_path: Path, timestamps_sec: list[float]) -> list[object]:
        frames: list[object] = []
        with OpenCVVideoReader(video_path) as reader:
            for timestamp_sec in timestamps_sec:
                reader.seek(timestamp_sec)
                ok, frame = reader.capture.read()
                if not ok:
                    raise ValidationAppError(
                        message="Could not read feedback frame from source video.",
                        detail={"path": str(video_path), "timestamp_sec": timestamp_sec},
                        suggested_action="Check the source video or regenerate detection.",
                    )
                frames.append(reader._cv2.cvtColor(frame, reader._cv2.COLOR_BGR2RGB))
        return frames

    def _validate_extractor_compatibility(
        self,
        features: list[TrainingFeatureItem],
    ) -> dict[str, object]:
        extractor = json.loads(features[0].extractor_json)
        for item in features[1:]:
            current = json.loads(item.extractor_json)
            if current != extractor:
                raise ValidationAppError(
                    message="Training features use mixed extractors.",
                    detail={
                        "source_kind": item.source_kind,
                        "feature_id": item.feature_id,
                        "feedback_id": item.feedback_id,
                    },
                    suggested_action="Regenerate features with the same extractor settings.",
                )
        return extractor

    def _aggregate_features(
        self, items: list[TrainingFeatureItem]
    ) -> dict[str, Any]:
        total: np.ndarray | None = None
        gram: np.ndarray | None = None
        count = 0
        for vectors in self._iter_vectors(items):
            batch = vectors.astype(np.float64, copy=False)
            batch_sum = batch.sum(axis=0)
            batch_gram = batch.T @ batch
            total = batch_sum if total is None else total + batch_sum
            gram = batch_gram if gram is None else gram + batch_gram
            count += int(batch.shape[0])
        if total is None or gram is None or count == 0:
            raise ValidationAppError(
                message="Feature set contains no vectors."
            )
        return {"count": count, "sum": total, "gram": gram}

    @staticmethod
    def _centroid_from_aggregate(
        aggregate: dict[str, Any],
    ) -> tuple[np.ndarray, int]:
        count = int(aggregate["count"])
        centroid = (aggregate["sum"] / count).astype(np.float32)
        norm = float(np.linalg.norm(centroid))
        if norm > 0:
            centroid = centroid / norm
        return centroid, count

    @staticmethod
    def _score_stats_from_aggregate(
        aggregate: dict[str, Any], centroid: np.ndarray
    ) -> dict[str, float | int | None]:
        count = int(aggregate["count"])
        if count == 0:
            return {"count": 0, "mean": None, "std": None}
        center = centroid.astype(np.float64, copy=False)
        mean = float(aggregate["sum"] @ center / count)
        second_moment = float(center @ aggregate["gram"] @ center / count)
        variance = max(0.0, second_moment - mean * mean)
        return {
            "count": count,
            "mean": mean,
            "std": float(np.sqrt(variance)),
        }

    def _iter_vectors(
        self,
        items: list[TrainingFeatureItem],
    ) -> Iterator[np.ndarray]:
        for item in items:
            manifest_path = self.storage.resolve_storage_path(item.path)
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            for chunk in manifest.get("chunks", []):
                chunk_path = self.storage.resolve_storage_path(str(chunk["path"]))
                yield np.load(chunk_path)

    def _initial_threshold(self, positive_score_stats: dict[str, float | int | None]) -> float:
        mean = positive_score_stats.get("mean")
        std = positive_score_stats.get("std")
        if mean is None or std is None:
            return 0.75
        return max(0.1, min(0.95, float(mean) - (2.0 * float(std))))

    def _next_version_number(self, model_id: int) -> int:
        number = self.model_repository.next_version_number(model_id)
        model_dir = self.settings.models_dir / f"model_{model_id}"
        if model_dir.exists():
            # A previous run can leave a version directory behind without
            # a DB row (crash after moving artifacts, before commit).
            # Numbering from DB rows alone then retries the same version
            # and fails on "directory already exists" forever.
            for child in model_dir.iterdir():
                match = re.fullmatch(r"v(\d+)", child.name)
                if match:
                    number = max(number, int(match.group(1)) + 1)
        return number

    def _version_paths(
        self,
        model_id: int,
        version: str,
        job_id: int,
    ) -> tuple[Path, Path]:
        temp_dir = self.storage.ensure_under_root(
            self.settings.temp_dir / f"model_{model_id}_{version}_job_{job_id}"
        )
        final_dir = self.storage.ensure_under_root(
            self.settings.models_dir / f"model_{model_id}" / version
        )
        return temp_dir, final_dir

    def _write_artifacts(
        self,
        temp_dir: Path,
        features: list[TrainingFeatureItem],
        extractor: dict[str, object],
        positive_centroid: np.ndarray,
        negative_centroid: np.ndarray | None,
        threshold: float,
        margin: float,
        positive_count: int,
        negative_count: int,
        positive_score_stats: dict[str, float | int | None],
        negative_score_stats: dict[str, float | int | None],
    ) -> tuple[Path, Path, dict[str, Any]]:
        artifact_path = temp_dir / "model.npz"
        feature_set_path = temp_dir / "feature_set.json"
        metadata_path = temp_dir / "metadata.json"
        np.savez_compressed(
            artifact_path,
            positive_centroid=positive_centroid.astype(np.float32),
            negative_centroid=(
                negative_centroid.astype(np.float32)
                if negative_centroid is not None
                else np.array([], dtype=np.float32)
            ),
        )
        feature_set = {
            "version": 1,
            "features": [
                {
                    "source_kind": item.source_kind,
                    "feature_id": item.feature_id,
                    "feedback_id": item.feedback_id,
                    "source_video_id": item.source_video_id,
                    "label_type": item.label_type,
                    "sha256": item.sha256,
                    "path": item.path,
                    "frame_count": item.frame_count,
                    "cache_key": item.cache_key,
                }
                for item in features
            ],
        }
        feature_set_path.write_text(
            json.dumps(feature_set, ensure_ascii=True, indent=2),
            encoding="utf-8",
        )
        payload = {
            "version": 1,
            "thresholds": {
                "positive": threshold,
                "margin": margin,
            },
            "metrics": {
                "positive_vector_count": positive_count,
                "negative_vector_count": negative_count,
                "positive_score_mean": positive_score_stats["mean"],
                "positive_score_std": positive_score_stats["std"],
                "negative_score_mean": negative_score_stats["mean"],
                "negative_available": bool(negative_count),
            },
            "extractor": extractor,
            "matcher": {
                "type": "cosine_centroid",
                "positive_centroid_key": "positive_centroid",
                "negative_centroid_key": (
                    "negative_centroid" if negative_count else None
                ),
                "score_schema": "positive_similarity_minus_negative_margin",
            },
            "cluster": {
                "type": "single_centroid",
                "cluster_count": 1,
                "sample_counts": [positive_count],
                "thresholds": [threshold],
            },
            "classifier": {
                "classifier_type": "none",
                "reason": "Insufficient explicit classifier training in MVP model generation.",
            },
            "artifact_file": artifact_path.name,
            "feature_set_file": feature_set_path.name,
        }
        metadata_path.write_text(
            json.dumps(payload, ensure_ascii=True, indent=2),
            encoding="utf-8",
        )
        return artifact_path, feature_set_path, payload


def run_model_training_job(job_id: int) -> None:
    db = SessionLocal()
    try:
        ModelService(db, get_settings()).run_model_training_job(job_id)
    finally:
        db.close()
