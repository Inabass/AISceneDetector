import sys
from types import SimpleNamespace

import pytest

from app.core.config import Settings
from app.core.errors import ValidationAppError
from app.services.gpu_service import GpuService


class _FakeCuda:
    def __init__(self, *, available: bool) -> None:
        self.available = available

    def is_available(self) -> bool:
        return self.available

    def device_count(self) -> int:
        return 1 if self.available else 0

    def get_device_name(self, index: int) -> str:
        return "NVIDIA Test GPU"

    def memory_allocated(self, index: int) -> int:
        return 1024

    def memory_reserved(self, index: int) -> int:
        return 2048


def _install_fake_torch(monkeypatch: pytest.MonkeyPatch, *, cuda_available: bool) -> None:
    fake_torch = SimpleNamespace(
        __version__="2.test",
        version=SimpleNamespace(cuda="12.test"),
        cuda=_FakeCuda(available=cuda_available),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)


def test_gpu_info_reports_available_cuda(
    test_settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_torch(monkeypatch, cuda_available=True)

    info = GpuService(test_settings).get_info()

    assert info.torch_available is True
    assert info.cuda_available is True
    assert info.cuda_enabled is True
    assert info.device_count == 1
    assert info.device_name == "NVIDIA Test GPU"
    assert info.torch_version == "2.test"
    assert info.cuda_version == "12.test"
    assert info.memory_allocated_bytes == 1024
    assert info.memory_reserved_bytes == 2048


def test_require_cuda_available_rejects_missing_cuda(
    test_settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_torch(monkeypatch, cuda_available=False)

    with pytest.raises(ValidationAppError) as exc_info:
        GpuService(test_settings).require_cuda_available()

    assert exc_info.value.error_code == "VALIDATION_ERROR"
    assert exc_info.value.message == "CUDA GPU is not available."
    assert exc_info.value.detail["torch_available"] is True
    assert exc_info.value.detail["cuda_available"] is False
    assert exc_info.value.recoverable is True


def test_require_cuda_available_rejects_disabled_setting(
    test_settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_torch(monkeypatch, cuda_available=True)
    disabled_settings = test_settings.model_copy(update={"cuda_enabled": False})

    with pytest.raises(ValidationAppError) as exc_info:
        GpuService(disabled_settings).require_cuda_available()

    assert exc_info.value.error_code == "VALIDATION_ERROR"
    assert exc_info.value.message == "CUDA is disabled in settings."
    assert exc_info.value.detail["cuda_enabled"] is False


def test_gpu_api_returns_enveloped_info(
    client,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_torch(monkeypatch, cuda_available=True)

    response = client.get("/api/v1/gpu")

    assert response.status_code == 200
    body = response.json()
    assert body["error"] is None
    assert body["data"]["torch_available"] is True
    assert body["data"]["cuda_available"] is True
    assert body["data"]["device_name"] == "NVIDIA Test GPU"
    assert body["request_id"]
