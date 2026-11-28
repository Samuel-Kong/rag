import json
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import imageio_ffmpeg
from services.progress import run_threaded_batch

FFMPEG_BIN = shutil.which("ffmpeg") or imageio_ffmpeg.get_ffmpeg_exe()
FFPROBE_BIN = shutil.which("ffprobe")


@dataclass
class ExtractedFrame:
    timestamp: float
    path: Path


def get_video_duration(video_path: Path) -> float:
    """Get exact video duration via ffprobe, or parse via ffmpeg if ffprobe isn't installed."""
    if FFPROBE_BIN:
        cmd = [
            FFPROBE_BIN,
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

    # Fallback using bundled ffmpeg (no ffprobe required)
    result = subprocess.run(
        [FFMPEG_BIN, "-i", str(video_path)],
        capture_output=True,
        text=True,
    )
    match = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", result.stderr)
    if not match:
        raise RuntimeError(f"Could not read duration with ffmpeg: {result.stderr}")
    hours, mins, secs = map(float, match.groups())
    return hours * 3600 + mins * 60 + secs


def extract_audio_and_frames(
    video_path: Path,
    output_audio_path: Path,
    frames_dir: Path,
    frame_interval_seconds: float,
    max_width: int = 640,
) -> list[ExtractedFrame]:
    frames_dir.mkdir(parents=True, exist_ok=True)
    frame_pattern = str(frames_dir / "frame_%05d.jpg")

    cmd = [
        FFMPEG_BIN,
        "-y",
        "-i", str(video_path),
        # Output 1: Audio for STT
        "-vn",
        "-acodec", "libmp3lame",
        "-ar", "16000",
        "-ac", "1",
        "-b:a", "64k",
        str(output_audio_path),
        # Output 2: Keyframes every X seconds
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