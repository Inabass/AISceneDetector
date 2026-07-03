from types import SimpleNamespace

import pytest

from app.core.errors import ValidationAppError
from app.services.video_tools_service import VideoToolsService, VideoToolStatus


def test_video_tools_use_configured_paths_before_path_lookup(
    test_settings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[list[str]] = []
    settings = test_settings.model_copy(
        update={
            "ffmpeg_path": r"C:\tools\ffmpeg.exe",
            "ffprobe_path": r"C:\tools\ffprobe.exe",
        }
    )

    monkeypatch.setattr(
        "app.services.video_tools_service.shutil.which",
        lambda name: pytest.fail(f"PATH lookup should not run for {name}"),
    )

    def fake_run(command: list[str], **kwargs: object) -> SimpleNamespace:
        calls.append(command)
        return SimpleNamespace(
            returncode=0,
            stdout=f"{command[0]} version test\nCopyright",
            stderr="",
        )

    monkeypatch.setattr("app.services.video_tools_service.subprocess.run", fake_run)

    statuses = VideoToolsService(settings).require_available()

    assert [status.name for status in statuses] == ["ffmpeg", "ffprobe"]
    assert [status.resolved_path for status in statuses] == [
        r"C:\tools\ffmpeg.exe",
        r"C:\tools\ffprobe.exe",
    ]
    assert all(status.available for status in statuses)
    assert calls == [[r"C:\tools\ffmpeg.exe", "-version"], [r"C:\tools\ffprobe.exe", "-version"]]


def test_video_tools_fallback_to_path_lookup(
    test_settings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    resolved = {
        "ffmpeg": "/usr/local/bin/ffmpeg",
        "ffprobe": "/usr/local/bin/ffprobe",
    }
    monkeypatch.setattr(
        "app.services.video_tools_service.shutil.which",
        lambda name: resolved.get(name),
    )
    monkeypatch.setattr(
        "app.services.video_tools_service.subprocess.run",
        lambda command, **kwargs: SimpleNamespace(
            returncode=0,
            stdout=f"{command[0]} version test\n",
            stderr="",
        ),
    )

    statuses = VideoToolsService(test_settings).require_available()

    assert [status.resolved_path for status in statuses] == [
        "/usr/local/bin/ffmpeg",
        "/usr/local/bin/ffprobe",
    ]
    assert [status.version for status in statuses] == [
        "/usr/local/bin/ffmpeg version test",
        "/usr/local/bin/ffprobe version test",
    ]


def test_video_tools_require_available_reports_missing_tools(
    test_settings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("app.services.video_tools_service.shutil.which", lambda name: None)

    with pytest.raises(ValidationAppError) as exc_info:
        VideoToolsService(test_settings).require_available()

    assert exc_info.value.error_code == "VALIDATION_ERROR"
    assert exc_info.value.message == "Required video tools were not found."
    tools = exc_info.value.detail["tools"]
    assert [tool["name"] for tool in tools] == ["ffmpeg", "ffprobe"]
    assert [tool["available"] for tool in tools] == [False, False]
    assert [tool["error"] for tool in tools] == ["not_found", "not_found"]


def test_video_tools_api_returns_enveloped_status(
    client,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        VideoToolsService,
        "require_available",
        lambda self: [
            VideoToolStatus(
                name="ffmpeg",
                configured_path=None,
                resolved_path="/usr/local/bin/ffmpeg",
                available=True,
                version="ffmpeg version test",
            ),
            VideoToolStatus(
                name="ffprobe",
                configured_path=None,
                resolved_path="/usr/local/bin/ffprobe",
                available=True,
                version="ffprobe version test",
            ),
        ],
    )

    response = client.get("/api/v1/system/video-tools")

    assert response.status_code == 200
    body = response.json()
    assert body["error"] is None
    assert [item["name"] for item in body["data"]] == ["ffmpeg", "ffprobe"]
    assert body["data"][0]["resolved_path"] == "/usr/local/bin/ffmpeg"
    assert body["request_id"]
