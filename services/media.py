import json
import re
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import imageio_ffmpeg

from schemas import ScreenTextEvent, VideoChapter
from services.cv_extractor import CVConfig, CVExtractionResult, extract_smart_frames_and_ocr
from services.progress import run_threaded_batch


def _get_ffmpeg_bin() -> str:
    return shutil.which("ffmpeg") or imageio_ffmpeg.get_ffmpeg_exe()


@dataclass
class ExtractedFrame:
    timestamp: float
    path: Path


@dataclass
class PreparedMedia:
    video_id: str
    filename: str
    duration_seconds: float
    audio_path: Path
    frames: list[ExtractedFrame]
    screen_text_events: list[ScreenTextEvent] = field(default_factory=list)
    source_url: Optional[str] = None
    title: Optional[str] = None
    chapters: list[VideoChapter] = field(default_factory=list)
    frames_decoded: int = 0
    frames_ocr_checked: int = 0


def get_video_duration(video_path: Path) -> float:
    """Get exact video duration via ffprobe, or parse via ffmpeg if ffprobe isn't installed."""
    ffprobe_bin = shutil.which("ffprobe")
    if ffprobe_bin:
        cmd = [
            ffprobe_bin,
            "-v", "error",
            "-show_entries", "format=duration",
            "-of", "json",
            str(video_path),
        ]
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(f"ffprobe failed: {result.stderr}")
        data = json.loads(result.stdout)
        return float(data["format"]["duration"])

    result = subprocess.run(
        [_get_ffmpeg_bin(), "-i", str(video_path)],
        capture_output=True,
        text=True,
    )
    match = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", result.stderr)
    if not match:
        raise RuntimeError(f"Could not read duration with ffmpeg: {result.stderr}")
    hours, mins, secs = map(float, match.groups())
    return hours * 3600 + mins * 60 + secs


def extract_audio_wav(video_path: Path, output_wav_path: Path) -> Path:
    """Extract 16kHz mono PCM WAV for local ONNX STT (instant stdlib wave+numpy load)."""
    cmd = [
        _get_ffmpeg_bin(),
        "-y",
        "-i", str(video_path),
        "-vn",
        "-acodec", "pcm_s16le",
        "-ar", "16000",
        "-ac", "1",
        str(output_wav_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"FFmpeg audio extraction failed: {result.stderr}")
    return output_wav_path


def extract_audio_mp3(audio_or_video_path: Path, output_mp3_path: Path) -> Path:
    """Compact 16kHz mono MP3 for network-based STT backends (serverless HTTP / ElevenLabs)."""
    cmd = [
        _get_ffmpeg_bin(),
        "-y",
        "-i", str(audio_or_video_path),
        "-vn",
        "-acodec", "libmp3lame",
        "-ar", "16000",
        "-ac", "1",
        "-b:a", "64k",
        str(output_mp3_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"FFmpeg MP3 encoding failed: {result.stderr}")
    return output_mp3_path


def extract_audio_batch(
    jobs: list[dict],
    max_workers: int = 4,
) -> tuple[dict[str, tuple[float, Path]], dict[str, str]]:
    """Fast first pass (~1s/video): get duration + extract 16kHz WAV so CV & STT can run in parallel."""

    def _worker(job: dict) -> tuple[float, Path]:
        duration = get_video_duration(job["video_path"])
        wav_path = extract_audio_wav(job["video_path"], job["audio_path"])
        return duration, wav_path

    return run_threaded_batch(
        items=jobs,
        worker_fn=_worker,
        key_fn=lambda j: j["video_id"],
        desc="[Batch] FFmpeg audio extract",
        max_workers=max_workers,
    )


def extract_visuals_batch(
    jobs: list[dict],
    durations_by_id: dict[str, float],
    cv_config: CVConfig | None = None,
    max_workers: int = 4,
) -> tuple[dict[str, PreparedMedia], dict[str, str]]:
    """Run Smart CV/OCR extraction across a batch (can run concurrently with STT batch)."""

    def _worker(job: dict) -> PreparedMedia:
        vid_id = job["video_id"]
        duration = durations_by_id[vid_id]
        cv_result = extract_smart_frames_and_ocr(
            video_path=job["video_path"],
            frames_dir=job["frames_dir"],
            duration_seconds=duration,
            config=cv_config,
        )
        return PreparedMedia(
            video_id=vid_id,
            filename=job["filename"],
            duration_seconds=duration,
            audio_path=job["audio_path"],
            frames=[ExtractedFrame(timestamp=ts, path=fp) for ts, fp in cv_result.frame_paths],
            screen_text_events=cv_result.screen_text_events,
            source_url=job.get("source_url"),
            title=job.get("title"),
            chapters=job.get("chapters") or [],
            frames_decoded=cv_result.frames_decoded,
            frames_ocr_checked=cv_result.frames_ocr_checked,
        )

    return run_threaded_batch(
        items=jobs,
        worker_fn=_worker,
        key_fn=lambda j: j["video_id"],
        desc="[Batch] Smart CV/OCR",
        max_workers=max_workers,
    )


def prepare_media(
    video_id: str,
    filename: str,
    video_path: Path,
    output_audio_path: Path,
    frames_dir: Path,
    cv_config: CVConfig | None = None,
    source_url: Optional[str] = None,
    title: Optional[str] = None,
    chapters: list[VideoChapter] | None = None,
) -> PreparedMedia:
    """Convenience wrapper: extract 16kHz mono WAV + run smart CV/OCR keyframe funnel."""
    duration = get_video_duration(video_path)
    extract_audio_wav(video_path, output_audio_path)

    cv_result = extract_smart_frames_and_ocr(
        video_path=video_path,
        frames_dir=frames_dir,
        duration_seconds=duration,
        config=cv_config,
    )
    frames = [ExtractedFrame(timestamp=ts, path=fp) for ts, fp in cv_result.frame_paths]

    return PreparedMedia(
        video_id=video_id,
        filename=filename,
        duration_seconds=duration,
        audio_path=output_audio_path,
        frames=frames,
        screen_text_events=cv_result.screen_text_events,
        source_url=source_url,
        title=title,
        chapters=chapters or [],
        frames_decoded=cv_result.frames_decoded,
        frames_ocr_checked=cv_result.frames_ocr_checked,
    )


def prepare_media_batch(
    jobs: list[dict],
    cv_config: CVConfig | None = None,
    max_workers: int = 4,
) -> tuple[dict[str, PreparedMedia], dict[str, str]]:
    """Run audio extraction + smart CV/OCR funnel concurrently across a batch."""

    def _worker(job: dict) -> PreparedMedia:
        return prepare_media(
            video_id=job["video_id"],
            filename=job["filename"],
            video_path=job["video_path"],
            output_audio_path=job["audio_path"],
            frames_dir=job["frames_dir"],
            cv_config=cv_config,
            source_url=job.get("source_url"),
            title=job.get("title"),
            chapters=job.get("chapters"),
        )

    return run_threaded_batch(
        items=jobs,
        worker_fn=_worker,
        key_fn=lambda j: j["video_id"],
        desc="[Batch] Audio + Smart CV/OCR",
        max_workers=max_workers,
    )