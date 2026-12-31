import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np

from app.core.config import Settings
from app.services.storage_service import StorageService


def detection_cache_key(
    *,
    source_sha256: str,
    frame_interval_sec: float,
    extractor_metadata: dict[str, Any],
    frame_extractor: str,
) -> str:
    payload = {
        "version": 1,
        "source_sha256": source_sha256,
        "frame_interval_sec": frame_interval_sec,
        "extractor": extractor_metadata,
        "frame_extractor": frame_extractor,
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, ensure_ascii=True).encode("utf-8")
    ).hexdigest()


class DetectionFeatureCache:
    """Cache detection frame features by video/extractor/interval.

    Re-running detection with another model or threshold then only
    rescores cached vectors instead of decoding + OpenCLIP again.
    """

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.storage = StorageService(settings)

    def cache_dir(self, cache_key: str) -> Path:
        return self.storage.ensure_under_root(
            self.settings.features_dir / "detection_cache" / cache_key
        )

    def load(self, cache_key: str) -> dict[str, Any] | None:
        manifest_path = self.cache_dir(cache_key) / "manifest.json"
        try:
            if not manifest_path.exists():
                return None
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest.get("cache_key") != cache_key:
                return None
            chunks = manifest.get("chunks") or []
            timestamps = manifest.get("timestamps") or []
            frame_indices = manifest.get("frame_indices") or []
            total = 0
            for chunk in chunks:
                chunk_path = self.storage.resolve_storage_path(
                    str(chunk["path"])
                )
                vectors = np.load(chunk_path, mmap_mode="r")
                if list(vectors.shape) != list(chunk.get("shape") or []):
                    return None
                if str(vectors.dtype) != str(chunk.get("dtype")):
                    return None
                total += int(vectors.shape[0])
            if (
                total == 0
                or total != int(manifest.get("frame_count") or -1)
                or len(timestamps) != total
                or len(frame_indices) != total
            ):
                return None
            return manifest
        except Exception:
            return None

    def iter_batches(
        self, manifest: dict[str, Any], batch_size: int
    ):
        """Yield (vectors, [(frame_index, timestamp), ...]) batches."""
        timestamps = manifest["timestamps"]
        frame_indices = manifest["frame_indices"]
        offset = 0
        for chunk in manifest["chunks"]:
            chunk_path = self.storage.resolve_storage_path(str(chunk["path"]))
            vectors = np.load(chunk_path)
            for start in range(0, len(vectors), max(1, batch_size)):
                subset = vectors[start : start + batch_size]
                samples = [
                    (
                        int(frame_indices[offset + start + i]),
                        float(timestamps[offset + start + i]),
                    )
                    for i in range(len(subset))
                ]
                yield subset, samples
            offset += len(vectors)

    def writer(
        self,
        cache_key: str,
        *,
        source_sha256: str,
        frame_interval_sec: float,
        extractor_metadata: dict[str, Any],
        job_id: int,
    ) -> "DetectionFeatureCacheWriter":
        return DetectionFeatureCacheWriter(
            self,
            cache_key,
            source_sha256=source_sha256,
            frame_interval_sec=frame_interval_sec,
            extractor_metadata=extractor_metadata,
            job_id=job_id,
        )


class DetectionFeatureCacheWriter:
    def __init__(
        self,
        cache: DetectionFeatureCache,
        cache_key: str,
        *,
        source_sha256: str,
        frame_interval_sec: float,
        extractor_metadata: dict[str, Any],
        job_id: int,
    ) -> None:
        self.cache = cache
        self.cache_key = cache_key
        self.source_sha256 = source_sha256
        self.frame_interval_sec = frame_interval_sec
        self.extractor_metadata = extractor_metadata
        self.final_dir = cache.cache_dir(cache_key)
        self.temp_dir = self.final_dir.with_name(
            f"{cache_key}.tmp-{job_id}"
        )
        shutil.rmtree(self.temp_dir, ignore_errors=True)
        self.temp_dir.mkdir(parents=True, exist_ok=True)
        self._vectors: list[np.ndarray] = []
        self._buffered = 0
        self._chunks: list[dict[str, Any]] = []
        self.frame_indices: list[int] = []
        self.timestamps: list[float] = []
        self.frame_count = 0
        self.dtype = ""
        self.feature_dim = 0

    def add(
        self,
        vectors: np.ndarray,
        samples: list[tuple[int, float]],
    ) -> None:
        if len(vectors) != len(samples):
            raise ValueError("vectors/samples length mismatch")
        self._vectors.append(np.asarray(vectors))
        self._buffered += len(vectors)
        self.frame_indices.extend(frame_index for frame_index, _ in samples)
        self.timestamps.extend(timestamp for _, timestamp in samples)
        self.frame_count += len(vectors)
        self.dtype = str(vectors.dtype)
        self.feature_dim = int(vectors.shape[1]) if vectors.ndim > 1 else 0
        if self._buffered >= max(1, self.cache.settings.feature_chunk_frames):
            self._flush()

    def _flush(self) -> None:
        if not self._vectors:
            return
        vectors = (
            self._vectors[0]
            if len(self._vectors) == 1
            else np.concatenate(self._vectors, axis=0)
        )
        index = len(self._chunks)
        chunk_path = self.temp_dir / f"features_{index:06d}.npy"
        np.save(chunk_path, vectors)
        final_chunk = self.final_dir / chunk_path.name
        self._chunks.append(
            {
                "index": index,
                "path": self.cache.storage.relative_path(final_chunk),
                "shape": list(vectors.shape),
                "dtype": str(vectors.dtype),
            }
        )
        self._vectors = []
        self._buffered = 0

    def finalize(self) -> bool:
        self._flush()
        if self.frame_count == 0:
            self.abort()
            return False
        manifest = {
            "version": 1,
            "cache_key": self.cache_key,
            "source_sha256": self.source_sha256,
            "frame_interval_sec": self.frame_interval_sec,
            "extractor": self.extractor_metadata,
            "dtype": self.dtype,
            "shape": [self.frame_count, self.feature_dim],
            "frame_count": self.frame_count,
            "chunks": self._chunks,
            "frame_indices": self.frame_indices,
            "timestamps": self.timestamps,
        }
        (self.temp_dir / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=True), encoding="utf-8"
        )
        if self.final_dir.exists():
            # Another job populated the same cache first.
            shutil.rmtree(self.temp_dir, ignore_errors=True)
            return False
        self.final_dir.parent.mkdir(parents=True, exist_ok=True)
        self.temp_dir.replace(self.final_dir)
        return True

    def abort(self) -> None:
        shutil.rmtree(self.temp_dir, ignore_errors=True)
