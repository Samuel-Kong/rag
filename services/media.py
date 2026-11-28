import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from services.progress import run_threaded_batch


@dataclass
class ExtractedFrame:
    timestamp: float
    path: Path


def get_video_duration(video_path: Path) -> float:
    """Get exact video duration in seconds via ffprobe."""
    cmd = [
        "ffprobe",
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


def extract_audio_and_frames(
    video_path: Path,
    output_audio_path: Path,
    frames_dir: Path,
    frame_interval_seconds: float,
    max_width: int = 640,
) -> list[ExtractedFrame]:
    """
    Single-pass FFmpeg:
    1) Extracts 16kHz mono MP3 audio for ElevenLabs STT.
    2) Extracts compact JPEG frames every `frame_interval_seconds` starting at t=0s.
    """
    frames_dir.mkdir(parents=True, exist_ok=True)
    frame_pattern = str(frames_dir / "frame_%05d.jpg")

    cmd = [
        "ffmpeg",
        "-y",
        "-i", str(video_path),
        # Output 1: Audio for STT
        "-vn",
        "-acodec", "libmp3lame",
        "-ar", "16000",
        "-ac", "1",
        "-b:a", "64k",
        str(output_audio_path),
        # Output 2: Keyframes every X seconds (scaled down for fast LLM payload)
        "-an",
        "-vf", f"fps=1/{frame_interval_seconds}:start_time=0,scale='min({max_width},iw)':-2",
        "-q:v", "6",
        frame_pattern,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"FFmpeg extraction failed: {result.stderr}")

    frame_paths = sorted(frames_dir.glob("frame_*.jpg"))
    return [
        ExtractedFrame(timestamp=round(idx * frame_interval_seconds, 2), path=fp)
        for idx, fp in enumerate(frame_paths)
    ]




@dataclass
class PreparedMedia:
    video_id: str
    filename: str
    duration_seconds: float
    audio_path: Path
    frames: list[ExtractedFrame]


def extract_audio_and_frames_batch(
    jobs: list[dict],
    frame_interval_seconds: float,
    max_workers: int = 4,
) -> tuple[dict[str, PreparedMedia], dict[str, str]]:
    """Run single-pass FFmpeg extraction concurrently across a batch of videos."""

    def _worker(job: dict) -> PreparedMedia:
        duration = get_video_duration(job["video_path"])
        frames = extract_audio_and_frames(
            video_path=job["video_path"],
            output_audio_path=job["audio_path"],
            frames_dir=job["frames_dir"],
            frame_interval_seconds=frame_interval_seconds,
        )
        return PreparedMedia(
            video_id=job["video_id"],
            filename=job["filename"],
            duration_seconds=duration,
            audio_path=job["audio_path"],
            frames=frames,
        )

    return run_threaded_batch(
        items=jobs,
        worker_fn=_worker,
        key_fn=lambda j: j["video_id"],
        desc=f"[Batch] FFmpeg audio+frames ({frame_interval_seconds}s)",
        max_workers=max_workers,
    )