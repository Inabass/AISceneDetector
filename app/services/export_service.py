import json
import subprocess
import time
from pathlib import Path
from typing import Any

from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.core.errors import NotFoundError, ValidationAppError
from app.db.session import SessionLocal
from app.db.unit_of_work import UnitOfWork
from app.models.detection import DetectionResult, DetectionSegment
from app.models.export import Export
from app.repositories.detection_repository import DetectionRepository
from app.repositories.export_repository import ExportRepository
from app.services.job_service import JobService
from app.services.performance import TimingCollector
from app.services.storage_service import StorageService
from app.services.video_tools_service import VideoToolsService


class ExportCancelledError(Exception):
    """Raised when ffmpeg is stopped because the job was cancelled."""


class ExportService:
    def __init__(self, db: Session, settings: Settings) -> None:
        self.db = db
        self.settings = settings
        self.storage = StorageService(settings)
        self.export_repository = ExportRepository(db)
        self.detection_repository = DetectionRepository(db)
        self.job_service = JobService(db)

    def create_export_job(
        self,
        detection_id: int,
        segment_ids: list[int] | None = None,
        mode: str = "reencode",
    ) -> int:
        if mode not in {"copy", "reencode"}:
            raise ValidationAppError(
                message="Export mode must be copy or reencode.",
                detail={"mode": mode},
            )
        VideoToolsService(self.settings).require_available()
        detection = self._require_detection(detection_id)
        if detection.status != "succeeded":
            raise ValidationAppError(
                message="Detection result is not ready for export.",
                detail={"detection_id": detection_id, "status": detection.status},
            )
        segments = self._select_segments(detection_id, segment_ids)
        if not segments:
            raise ValidationAppError(
                message="No detection segments are available for export.",
                detail={"detection_id": detection_id, "segment_ids": segment_ids},
                suggested_action="Run detection again or lower the detection threshold.",
            )
        # Job and export rows commit together; a crash between separate
        # commits left a queued job with no export rows.
        with UnitOfWork(self.db):
            job = self.job_service.create_job(
                "export",
                {
                    "detection_id": detection_id,
                    "segment_ids": [segment.id for segment in segments],
                    "mode": mode,
                },
                commit=False,
            )
            for segment in segments:
                self.export_repository.add(
                    Export(
                        detection_result_id=detection_id,
                        segment_id=segment.id,
                        mode=mode,
                        status="queued",
                        output_path=None,
                        thumbnail_path=None,
                        preview_path=None,
                        ffmpeg_args_json=None,
                        error_message=None,
                        asset_error_message=None,
                        job_id=job.id,
                    )
                )
        return job.id

    def get_export(self, export_id: int) -> Export:
        export = self.export_repository.get(export_id)
        if export is None:
            raise NotFoundError(
                message="Export was not found.",
                detail={"export_id": export_id},
            )
        return export

    def list_exports(self, limit: int = 50) -> list[Export]:
        return self.export_repository.list_recent(limit)

    def run_export_job(self, job_id: int) -> None:
        job_service = JobService(self.db)
        job = job_service._require_job(job_id)
        params = json.loads(job.params_json or "{}")
        try:
            if not job_service.start(job_id, "preparing_export"):
                self.db.expire_all()
                if job_service._require_job(job_id).status == "cancelled":
                    with UnitOfWork(self.db):
                        for export in self.export_repository.list_by_job(job_id):
                            if export.status in {"queued", "running"}:
                                export.status = "cancelled"
                return
            detection = self._require_detection(int(params["detection_id"]))
            source_path = self.storage.resolve_storage_path(detection.source_video_path)
            exports = self.export_repository.list_by_job(job_id)
            if not exports:
                raise ValidationAppError(
                    message="No export records were found for the job.",
                    detail={"job_id": job_id},
                )
            completed = 0
            failed = 0
            timings = TimingCollector()
            encoder_used: str | None = None
            for index, export in enumerate(exports, start=1):
                if job_service.is_cancel_requested(job_id):
                    with UnitOfWork(self.db):
                        for pending in exports[index - 1 :]:
                            if pending.status in {"queued", "running"}:
                                pending.status = "cancelled"
                    job_service.cancel(
                        job_id,
                        {"completed": completed, "failed": failed},
                    )
                    return
                output_path = None
                candidate_thumbnail = None
                candidate_preview = None
                try:
                    if export.segment_id is None:
                        raise ValidationAppError(
                            message="Export segment was replaced by regeneration.",
                            detail={"export_id": export.id},
                            suggested_action="Create a new export from the current segments.",
                        )
                    segment = self._require_segment(int(export.segment_id))
                    output_path = self._output_path(
                        detection, segment, export.mode, export.id
                    )
                    output_path.parent.mkdir(parents=True, exist_ok=True)
                    candidate_thumbnail = self._thumbnail_path(
                        detection, segment, export.id
                    )
                    candidate_preview = self._preview_path(
                        detection, segment, export.id
                    )
                    candidate_thumbnail.parent.mkdir(
                        parents=True, exist_ok=True
                    )
                    candidate_preview.parent.mkdir(
                        parents=True, exist_ok=True
                    )
                    encoder = self._select_video_encoder()
                    encoder_used = encoder
                    command = self._combined_export_command(
                        source_path=source_path,
                        output_path=output_path,
                        thumbnail_path=candidate_thumbnail,
                        preview_path=candidate_preview,
                        segment=segment,
                        mode=export.mode,
                        encoder=encoder,
                    )
                    with UnitOfWork(self.db):
                        export.status = "running"
                        export.ffmpeg_args_json = json.dumps(
                            command, ensure_ascii=True
                        )
                    asset_error_message = None
                    thumbnail_path = None
                    preview_path = None
                    try:
                        with timings.measure("ffmpeg_sec"):
                            self._run_ffmpeg(command, job_id, job_service)
                        if candidate_thumbnail.exists():
                            thumbnail_path = candidate_thumbnail
                        if candidate_preview.exists():
                            preview_path = candidate_preview
                        if thumbnail_path is None or preview_path is None:
                            asset_error_message = (
                                "Combined export did not produce all assets."
                            )
                    except ExportCancelledError:
                        raise
                    except Exception as combined_exc:
                        # Preserve the old behaviour as a fallback: main
                        # export first (libx264 if NVENC failed), then
                        # thumbnail/preview as non-fatal assets.
                        job_service.log(
                            job_id,
                            "warning",
                            "export_combined_fallback",
                            getattr(
                                combined_exc, "message", str(combined_exc)
                            ),
                            {"export_id": export.id, "encoder": encoder},
                        )
                        for partial in (
                            output_path,
                            candidate_thumbnail,
                            candidate_preview,
                        ):
                            partial.unlink(missing_ok=True)
                        fallback_encoder = "libx264"
                        encoder_used = fallback_encoder
                        with timings.measure("ffmpeg_sec"):
                            self._run_ffmpeg(
                                self._ffmpeg_command(
                                    source_path=source_path,
                                    output_path=output_path,
                                    start_sec=segment.padded_start_sec,
                                    end_sec=segment.padded_end_sec,
                                    mode=export.mode,
                                    encoder=fallback_encoder,
                                ),
                                job_id,
                                job_service,
                            )
                        try:
                            with timings.measure("ffmpeg_sec"):
                                self._run_ffmpeg(
                                    self._thumbnail_command(
                                        source_path=source_path,
                                        output_path=candidate_thumbnail,
                                        timestamp_sec=(
                                            segment.representative_timestamp_sec
                                        ),
                                    ),
                                    job_id,
                                    job_service,
                                )
                            thumbnail_path = candidate_thumbnail
                            with timings.measure("ffmpeg_sec"):
                                self._run_ffmpeg(
                                    self._preview_command(
                                        source_path=source_path,
                                        output_path=candidate_preview,
                                        start_sec=segment.padded_start_sec,
                                        end_sec=segment.padded_end_sec,
                                        encoder=fallback_encoder,
                                    ),
                                    job_id,
                                    job_service,
                                )
                            preview_path = candidate_preview
                        except ExportCancelledError:
                            raise
                        except Exception as exc:
                            asset_error_message = getattr(
                                exc, "message", str(exc)
                            )
                            job_service.log(
                                job_id,
                                "warning",
                                "export_assets",
                                asset_error_message,
                                {
                                    "export_id": export.id,
                                    "segment_id": export.segment_id,
                                },
                            )
                    if job_service.is_cancel_requested(job_id):
                        raise ExportCancelledError()
                    with UnitOfWork(self.db):
                        export.status = "succeeded"
                        export.output_path = self.storage.relative_path(output_path)
                        export.thumbnail_path = (
                            self.storage.relative_path(thumbnail_path)
                            if thumbnail_path and thumbnail_path.exists()
                            else None
                        )
                        export.preview_path = (
                            self.storage.relative_path(preview_path)
                            if preview_path and preview_path.exists()
                            else None
                        )
                        export.error_message = None
                        export.asset_error_message = asset_error_message
                    completed += 1
                except ExportCancelledError:
                    # Remove partial files from the interrupted export;
                    # earlier completed exports are kept.
                    for partial in (
                        output_path,
                        candidate_thumbnail,
                        candidate_preview,
                    ):
                        if partial is not None:
                            partial.unlink(missing_ok=True)
                    with UnitOfWork(self.db):
                        for pending in exports[index - 1 :]:
                            if pending.status in {"queued", "running"}:
                                pending.status = "cancelled"
                                pending.error_message = None
                    job_service.cancel(
                        job_id,
                        {"completed": completed, "failed": failed},
                    )
                    return
                except Exception as exc:
                    failed += 1
                    with UnitOfWork(self.db):
                        export.status = "failed"
                        export.error_message = getattr(exc, "message", str(exc))
                    job_service.log(
                        job_id,
                        "error",
                        "export_segment",
                        getattr(exc, "message", str(exc)),
                        {"export_id": export.id, "segment_id": export.segment_id},
                    )
                progress = int((index / len(exports)) * 100)
                job_service.update_progress(job_id, progress, "exporting_segments")
            if failed:
                raise ValidationAppError(
                    message="Some export segments failed.",
                    detail={"completed": completed, "failed": failed},
                    suggested_action="Check ffmpeg logs and retry failed exports.",
                )
            job_service.succeed(
                job_id,
                {
                    "completed": completed,
                    "failed": failed,
                    "video_encoder": encoder_used,
                    "timings": timings.summary(),
                },
            )
        except Exception as exc:
            code = getattr(exc, "error_code", exc.__class__.__name__)
            message = getattr(exc, "message", str(exc))
            job_service.fail(job_id, code, message)
            job_service.log(job_id, "error", "export", message)

    def _require_detection(self, detection_id: int) -> DetectionResult:
        detection = self.detection_repository.get(detection_id)
        if detection is None:
            raise NotFoundError(
                message="Detection result was not found.",
                detail={"detection_id": detection_id},
            )
        return detection

    def _require_segment(self, segment_id: int) -> DetectionSegment:
        segment = self.detection_repository.get_segment(segment_id)
        if segment is not None:
            return segment
        raise NotFoundError(
            message="Detection segment was not found.",
            detail={"segment_id": segment_id},
        )

    def _select_segments(
        self,
        detection_id: int,
        segment_ids: list[int] | None,
    ) -> list[DetectionSegment]:
        segments = self.detection_repository.list_segments(detection_id)
        if segment_ids is None:
            return segments
        wanted = set(segment_ids)
        selected = [segment for segment in segments if segment.id in wanted]
        missing = sorted(wanted - {segment.id for segment in selected})
        if missing:
            raise ValidationAppError(
                message="Some segments do not belong to the detection result.",
                detail={"missing_segment_ids": missing, "detection_id": detection_id},
            )
        return selected

    def _output_path(
        self,
        detection: DetectionResult,
        segment: DetectionSegment,
        mode: str,
        export_id: int,
    ) -> Path:
        source_stem = self.storage.safe_filename(Path(detection.source_filename).stem)
        start_ms = int(segment.padded_start_sec * 1000)
        end_ms = int(segment.padded_end_sec * 1000)
        # Include the export id so re-exporting the same segment does not
        # overwrite (or, on failure, destroy) the previous export's file.
        filename = (
            f"{source_stem}_scene_{segment.segment_index:03d}_"
            f"{start_ms}_{end_ms}_{mode}_export{export_id}.mp4"
        )
        return self.storage.ensure_under_root(
            self.settings.outputs_dir
            / "exports"
            / f"detection_{detection.id}"
            / filename
        )

    def _thumbnail_path(
        self,
        detection: DetectionResult,
        segment: DetectionSegment,
        export_id: int,
    ) -> Path:
        source_stem = self.storage.safe_filename(Path(detection.source_filename).stem)
        filename = (
            f"{source_stem}_scene_{segment.segment_index:03d}_export{export_id}.jpg"
        )
        return self.storage.ensure_under_root(
            self.settings.thumbnails_dir / f"detection_{detection.id}" / filename
        )

    def _preview_path(
        self,
        detection: DetectionResult,
        segment: DetectionSegment,
        export_id: int,
    ) -> Path:
        source_stem = self.storage.safe_filename(Path(detection.source_filename).stem)
        filename = (
            f"{source_stem}_scene_{segment.segment_index:03d}"
            f"_preview_export{export_id}.mp4"
        )
        return self.storage.ensure_under_root(
            self.settings.previews_dir / f"detection_{detection.id}" / filename
        )

    def _ffmpeg_command(
        self,
        source_path: Path,
        output_path: Path,
        start_sec: float,
        end_sec: float,
        mode: str,
        encoder: str | None = None,
    ) -> list[str]:
        ffmpeg_status = VideoToolsService(self.settings).ffmpeg_status()
        if not ffmpeg_status.resolved_path:
            raise ValidationAppError(
                message="ffmpeg was not found.",
                suggested_action="Install ffmpeg or configure AISD_FFMPEG_PATH.",
            )
        duration = max(0.01, end_sec - start_sec)
        command = [
            ffmpeg_status.resolved_path,
            "-hide_banner",
            "-y",
            "-ss",
            f"{start_sec:.3f}",
            "-i",
            str(source_path),
            "-t",
            f"{duration:.3f}",
        ]
        if mode == "copy":
            command.extend(["-c", "copy", "-avoid_negative_ts", "make_zero"])
        else:
            command.extend(
                self._video_encoder_args(encoder or self._select_video_encoder(), 20)
            )
            command.extend(
                [
                    "-pix_fmt",
                    "yuv420p",
                    "-c:a",
                    "aac",
                    "-b:a",
                    "160k",
                    "-movflags",
                    "+faststart",
                ]
            )
        command.append(str(output_path))
        return command

    _encoder_cache: dict[str, bool] = {}

    def _select_video_encoder(self) -> str:
        configured = str(
            self.settings.export_video_encoder or "auto"
        ).lower()
        if configured in {"libx264", "x264"}:
            return "libx264"
        if configured in {"nvenc", "h264_nvenc"}:
            return "h264_nvenc"
        ffmpeg_status = VideoToolsService(self.settings).ffmpeg_status()
        ffmpeg = ffmpeg_status.resolved_path
        if not ffmpeg:
            return "libx264"
        cached = self._encoder_cache.get(ffmpeg)
        if cached is None:
            try:
                completed = subprocess.run(
                    [ffmpeg, "-hide_banner", "-encoders"],
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=10,
                    check=False,
                )
                cached = "h264_nvenc" in completed.stdout
            except Exception:
                cached = False
            self._encoder_cache[ffmpeg] = cached
        return "h264_nvenc" if cached else "libx264"

    @staticmethod
    def _video_encoder_args(encoder: str, quality: int) -> list[str]:
        if encoder == "h264_nvenc":
            return [
                "-c:v",
                "h264_nvenc",
                "-preset",
                "p5",
                "-rc",
                "vbr",
                "-cq",
                str(quality),
                "-b:v",
                "0",
            ]
        return [
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            str(quality),
        ]

    def _combined_export_command(
        self,
        *,
        source_path: Path,
        output_path: Path,
        thumbnail_path: Path,
        preview_path: Path,
        segment: DetectionSegment,
        mode: str,
        encoder: str,
    ) -> list[str]:
        """One ffmpeg decode producing main, preview and thumbnail."""
        ffmpeg_status = VideoToolsService(self.settings).ffmpeg_status()
        if not ffmpeg_status.resolved_path:
            raise ValidationAppError(
                message="ffmpeg was not found.",
                suggested_action="Install ffmpeg or configure AISD_FFMPEG_PATH.",
            )
        start_sec = segment.padded_start_sec
        duration = max(0.01, segment.padded_end_sec - start_sec)
        thumb_offset = max(
            0.0, segment.representative_timestamp_sec - start_sec
        )
        preview_filter = (
            "scale=trunc(min(960\\,iw)/2)*2:-2"
        )
        if mode == "copy":
            filter_complex = (
                "[0:v]split=2[prevsrc][thumbsrc];"
                f"[prevsrc]{preview_filter}[prevout];"
                f"[thumbsrc]trim=start={thumb_offset:.3f},"
                "setpts=PTS-STARTPTS,scale=min(640\\,iw):-2[thumbout]"
            )
            main_map = ["-map", "0:v", "-map", "0:a?", "-c", "copy",
                        "-avoid_negative_ts", "make_zero"]
        else:
            filter_complex = (
                "[0:v]split=3[mainout][prevsrc][thumbsrc];"
                f"[prevsrc]{preview_filter}[prevout];"
                f"[thumbsrc]trim=start={thumb_offset:.3f},"
                "setpts=PTS-STARTPTS,scale=min(640\\,iw):-2[thumbout]"
            )
            main_map = [
                "-map",
                "[mainout]",
                "-map",
                "0:a?",
                *self._video_encoder_args(encoder, 20),
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-b:a",
                "160k",
                "-movflags",
                "+faststart",
            ]
        return [
            ffmpeg_status.resolved_path,
            "-hide_banner",
            "-y",
            "-ss",
            f"{start_sec:.3f}",
            "-i",
            str(source_path),
            "-t",
            f"{duration:.3f}",
            "-filter_complex",
            filter_complex,
            *main_map,
            str(output_path),
            "-map",
            "[prevout]",
            "-an",
            *self._video_encoder_args(encoder, 24),
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(preview_path),
            "-map",
            "[thumbout]",
            "-frames:v",
            "1",
            "-q:v",
            "3",
            str(thumbnail_path),
        ]

    def _thumbnail_command(
        self,
        source_path: Path,
        output_path: Path,
        timestamp_sec: float,
    ) -> list[str]:
        ffmpeg_status = VideoToolsService(self.settings).ffmpeg_status()
        if not ffmpeg_status.resolved_path:
            raise ValidationAppError(
                message="ffmpeg was not found.",
                suggested_action="Install ffmpeg or configure AISD_FFMPEG_PATH.",
            )
        return [
            ffmpeg_status.resolved_path,
            "-hide_banner",
            "-y",
            "-ss",
            f"{max(0.0, timestamp_sec):.3f}",
            "-i",
            str(source_path),
            "-frames:v",
            "1",
            "-vf",
            "scale=min(640\\,iw):-2",
            "-q:v",
            "3",
            str(output_path),
        ]

    def _preview_command(
        self,
        source_path: Path,
        output_path: Path,
        start_sec: float,
        end_sec: float,
        encoder: str | None = None,
    ) -> list[str]:
        ffmpeg_status = VideoToolsService(self.settings).ffmpeg_status()
        if not ffmpeg_status.resolved_path:
            raise ValidationAppError(
                message="ffmpeg was not found.",
                suggested_action="Install ffmpeg or configure AISD_FFMPEG_PATH.",
            )
        duration = max(0.01, end_sec - start_sec)
        return [
            ffmpeg_status.resolved_path,
            "-hide_banner",
            "-y",
            "-ss",
            f"{max(0.0, start_sec):.3f}",
            "-i",
            str(source_path),
            "-t",
            f"{duration:.3f}",
            "-an",
            *self._video_encoder_args(
                encoder or self._select_video_encoder(), 24
            ),
            "-pix_fmt",
            "yuv420p",
            "-vf",
            "scale=trunc(min(960\\,iw)/2)*2:-2",
            "-movflags",
            "+faststart",
            str(output_path),
        ]

    def _run_ffmpeg(
        self,
        command: list[str],
        job_id: int | None = None,
        job_service: JobService | None = None,
        timeout_sec: float = 3600,
    ) -> None:
        process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        deadline = time.monotonic() + timeout_sec
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                self._stop_process(process)
                raise ValidationAppError(
                    message="ffmpeg export timed out.",
                    detail={"timeout_sec": timeout_sec},
                    suggested_action=(
                        "Check the source video or export a shorter segment."
                    ),
                )
            try:
                _stdout, stderr = process.communicate(
                    timeout=min(0.5, remaining)
                )
                break
            except subprocess.TimeoutExpired:
                if (
                    job_id is not None
                    and job_service is not None
                    and job_service.is_cancel_requested(job_id)
                ):
                    self._stop_process(process)
                    raise ExportCancelledError() from None
        if process.returncode != 0:
            raise ValidationAppError(
                message="ffmpeg export failed.",
                detail={
                    "returncode": process.returncode,
                    "stderr": (stderr or "")[-4000:],
                },
                suggested_action=(
                    "Retry with reencode mode or inspect the source video."
                ),
            )

    @staticmethod
    def _stop_process(process: subprocess.Popen[str]) -> None:
        if process.poll() is not None:
            return
        process.terminate()
        try:
            process.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.communicate()


def run_export_job(job_id: int) -> None:
    db = SessionLocal()
    try:
        ExportService(db, get_settings()).run_export_job(job_id)
    finally:
        db.close()
