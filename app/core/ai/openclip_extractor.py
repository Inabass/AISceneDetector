import threading
import time
from typing import Any

from app.core.ai.feature_extractor import ExtractedFeatures, FeatureExtractor
from app.core.config import Settings
from app.core.errors import ValidationAppError

_CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
_CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
_CACHE_LOCK = threading.Lock()
_CACHE: dict[tuple[str, str, str], "OpenCLIPFeatureExtractor"] = {}


def extractor_metadata_for_settings(settings: Settings) -> dict[str, Any]:
    return {
        "extractor": "openclip",
        "model_name": settings.openclip_model_name,
        "pretrained": settings.openclip_pretrained,
        "feature_dtype": settings.openclip_feature_dtype,
        "device": "cuda",
    }


def get_cached_extractor(settings: Settings) -> "OpenCLIPFeatureExtractor":
    """Return a process-wide extractor, loading OpenCLIP only once.

    Background jobs run in this process, so recreating the model for
    every feature/detection/feedback job was pure startup overhead.
    """
    key = (
        settings.openclip_model_name,
        settings.openclip_pretrained,
        settings.openclip_feature_dtype,
    )
    with _CACHE_LOCK:
        extractor = _CACHE.get(key)
        if extractor is None:
            extractor = OpenCLIPFeatureExtractor(settings)
            _CACHE[key] = extractor
        return extractor


def clear_extractor_cache() -> None:
    with _CACHE_LOCK:
        _CACHE.clear()


class OpenCLIPFeatureExtractor(FeatureExtractor):
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._encode_lock = threading.Lock()
        try:
            from PIL import Image
            import open_clip
            import torch
        except ImportError as exc:
            raise ValidationAppError(
                message="OpenCLIP, PyTorch, or Pillow is not installed.",
                suggested_action="Install dependencies with setup.bat.",
            ) from exc

        self.Image = Image
        if not torch.cuda.is_available():
            raise ValidationAppError(
                message="CUDA GPU is not available for OpenCLIP feature extraction.",
                suggested_action="Install CUDA-enabled PyTorch and check NVIDIA driver.",
            )

        self.torch = torch
        self.device = torch.device("cuda")
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            settings.openclip_model_name,
            pretrained=settings.openclip_pretrained,
            device=self.device,
        )
        self.model.eval()
        self._mean = torch.tensor(
            _CLIP_MEAN, device=self.device
        ).view(1, 3, 1, 1)
        self._std = torch.tensor(_CLIP_STD, device=self.device).view(
            1, 3, 1, 1
        )

    def encode_frames(self, rgb_frames: list[Any]) -> ExtractedFeatures:
        if not rgb_frames:
            raise ValidationAppError(
                message="No frames were provided for feature extraction."
            )
        # The cached model is shared by background jobs; serialize GPU
        # calls instead of letting concurrent jobs contend/OOM.
        with self._encode_lock:
            return self._encode_frames_locked(rgb_frames)

    def _encode_frames_locked(
        self, rgb_frames: list[Any]
    ) -> ExtractedFeatures:
        started = time.perf_counter()
        batch = self._batch_tensor(rgb_frames)
        preprocess_sec = time.perf_counter() - started

        gpu_started = time.perf_counter()
        with self.torch.inference_mode():
            with self.torch.autocast(device_type="cuda"):
                features = self.model.encode_image(batch)
            features = features / features.norm(dim=-1, keepdim=True)
            if self.settings.openclip_feature_dtype == "float16":
                features = features.to(dtype=self.torch.float16)
            else:
                features = features.to(dtype=self.torch.float32)
            cpu_features = features.detach().cpu().numpy()
        gpu_sec = time.perf_counter() - gpu_started
        return ExtractedFeatures(
            vectors=cpu_features,
            dtype=str(cpu_features.dtype),
            shape=tuple(cpu_features.shape),
            extractor_metadata=self.metadata(),
            timings={
                "preprocess_sec": preprocess_sec,
                "gpu_sec": gpu_sec,
            },
        )

    def _batch_tensor(self, rgb_frames: list[Any]) -> Any:
        """Batch-convert frames, doing resize/crop/normalize on GPU."""
        try:
            import numpy as np

            arrays = [np.asarray(frame) for frame in rgb_frames]
            if (
                arrays
                and all(array.ndim == 3 and array.shape[2] == 3 for array in arrays)
                and len({array.shape for array in arrays}) == 1
            ):
                stacked = np.stack(arrays)
                tensor = self.torch.from_numpy(stacked)
                try:
                    tensor = tensor.pin_memory()
                except RuntimeError:
                    pass
                tensor = tensor.to(self.device, non_blocking=True)
                tensor = tensor.permute(0, 3, 1, 2).float() / 255.0
                return self._gpu_preprocess(tensor)
        except Exception:
            # Fall through to the reference PIL/OpenCLIP transform for
            # unusual frame objects or mixed shapes.
            pass
        images = [
            self.preprocess(self.Image.fromarray(frame)).unsqueeze(0)
            for frame in rgb_frames
        ]
        return self.torch.cat(images, dim=0).to(
            self.device, non_blocking=True
        )

    def _gpu_preprocess(self, tensor: Any) -> Any:
        height, width = int(tensor.shape[2]), int(tensor.shape[3])
        if height != 224 or width != 224:
            scale = 224 / min(height, width)
            resized_height = max(224, round(height * scale))
            resized_width = max(224, round(width * scale))
            tensor = self.torch.nn.functional.interpolate(
                tensor,
                size=(resized_height, resized_width),
                mode="bicubic",
                align_corners=False,
                antialias=True,
            )
            top = (resized_height - 224) // 2
            left = (resized_width - 224) // 2
            tensor = tensor[:, :, top : top + 224, left : left + 224]
        return (tensor - self._mean) / self._std

    def clear_memory_after_oom(self) -> None:
        if self.torch.cuda.is_available():
            self.torch.cuda.empty_cache()

    def metadata(self) -> dict[str, Any]:
        return extractor_metadata_for_settings(self.settings)


def is_cuda_oom(exc: Exception) -> bool:
    message = str(exc).lower()
    return "cuda" in message and "out of memory" in message
