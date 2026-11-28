import os
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional
from urllib.parse import urlparse

import httpx
import imageio_ffmpeg
import yt_dlp

from schemas import VideoChapter
from services.progress import run_threaded_batch

DIRECT_MEDIA_EXTS = {
    ".mp4", ".mov", ".mkv", ".webm", ".m4v", ".avi", ".flv",
    ".mp3", ".wav", ".m4a", ".aac", ".ogg", ".flac",
}

HOSTED_VIDEO_DOMAINS = (
    "youtube.com",
    "youtu.be",
    "youtube-nocookie.com",
    "vimeo.com",
    "dailymotion.com",
    "twitch.tv",
    "facebook.com",
    "fb.watch",
    "rumble.com",
)


@dataclass
class DownloadedVideo:
    video_id: str
    source_url: str
    filename: str
    video_path: Path
    title: Optional[str] = None
    duration_seconds: Optional[float] = None
    chapters: list[VideoChapter] = field(default_factory=list)


def _get_ffmpeg_bin() -> str:
    return shutil.which("ffmpeg") or imageio_ffmpeg.get_ffmpeg_exe()


def _sanitize_filename(name: str, fallback: str = "video") -> str:
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", name).strip(" .")
    return cleaned[:120] if cleaned else fallback


def _is_hosted_video_url(url: str) -> bool:
    host = (urlparse(url).hostname or "").lower()
    return any(host == d or host.endswith(f".{d}") for d in HOSTED_VIDEO_DOMAINS)


def _looks_like_direct_media(url: str, timeout: float = 10.0) -> tuple[bool, str]:
    """Check extension or HEAD Content-Type to detect direct video/audio URLs."""
    parsed = urlparse(url)
    ext = Path(parsed.path).suffix.lower()
    if ext in DIRECT_MEDIA_EXTS:
        return True, ext

    if _is_hosted_video_url(url):
        return False, ".mp4"

    try:
        with httpx.Client(follow_redirects=True, timeout=timeout) as client:
            resp = client.head(url)
            ctype = resp.headers.get("content-type", "").lower().split(";")[0].strip()
            if ctype.startswith(("video/", "audio/")) or ctype == "application/octet-stream":
                ext_map = {
                    "video/mp4": ".mp4",
                    "video/webm": ".webm",
                    "video/quicktime": ".mov",
                    "video/x-matroska": ".mkv",
                    "audio/mpeg": ".mp3",
                    "audio/mp4": ".m4a",
                    "audio/wav": ".wav",
                }
                return True, ext_map.get(ctype, ext or ".mp4")
    except Exception:
        pass

    return False, ".mp4"


def _download_direct_url(
    url: str,
    dest_dir: Path,
    ext: str,
    timeout: float = 300.0,
) -> tuple[Path, str]:
    dest_dir.mkdir(parents=True, exist_ok=True)
    parsed = urlparse(url)
    raw_name = Path(parsed.path).name
    filename = _sanitize_filename(raw_name, fallback=f"video{ext}")
    if not Path(filename).suffix:
        filename = f"{filename}{ext}"

    output_path = dest_dir / f"input{Path(filename).suffix or ext}"
    with httpx.Client(follow_redirects=True, timeout=timeout) as client:
        with client.stream("GET", url) as resp:
            resp.raise_for_status()
            with open(output_path, "wb") as f:
                for chunk in resp.iter_bytes(chunk_size=1024 * 1024):
                    if chunk:
                        f.write(chunk)

    return output_path, filename


def _download_with_ytdlp(
    url: str,
    dest_dir: Path,
    max_height: int | None = None,
) -> tuple[Path, str, Optional[str], Optional[float], list[VideoChapter]]:
    """
    Download video via yt-dlp:
    - Caps video resolution at <=720p (configurable via YTDLP_MAX_HEIGHT)
    - Prefers H.264 (avc1) over AV1 for 3-5x faster CPU decoding on a VPS
    - Extracts title, duration, and YouTube chapters when present
    """
    dest_dir.mkdir(parents=True, exist_ok=True)
    height = max_height or int(os.getenv("YTDLP_MAX_HEIGHT", "720"))
    out_tmpl = str(dest_dir / "input.%(ext)s")

    # Prefer H.264 <=720p for fast CPU PyAV decoding; fallback gracefully to any <=720p or best
    fmt = (
        f"bestvideo[height<={height}][vcodec^=avc1]+bestaudio[ext=m4a]/"
        f"bestvideo[height<={height}][vcodec^=avc1]+bestaudio/"
        f"bestvideo[height<={height}]+bestaudio/"
        f"best[height<={height}]/best"
    )

    ydl_opts: dict = {
        "format": fmt,
        "outtmpl": out_tmpl,
        "merge_output_format": "mp4",
        "ffmpeg_location": _get_ffmpeg_bin(),
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "retries": 3,
        "fragment_retries": 3,
        "concurrent_fragment_downloads": 4,
    }

    cookies_file = os.getenv("YTDLP_COOKIES_FILE")
    if cookies_file and Path(cookies_file).exists():
        ydl_opts["cookiefile"] = cookies_file

    proxy = os.getenv("YTDLP_PROXY")
    if proxy:
        ydl_opts["proxy"] = proxy

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)
        if not info:
            raise RuntimeError(f"yt-dlp returned no metadata for URL: {url}")

        # Handle single-entry playlist wrapper if any
        if "entries" in info and info["entries"]:
            info = info["entries"][0]

        downloaded_path: Optional[Path] = None
        requested = info.get("requested_downloads") or []
        if requested and requested[0].get("filepath"):
            p = Path(requested[0]["filepath"])
            if p.exists():
                downloaded_path = p

        if not downloaded_path:
            # Locate input.* produced by yt-dlp
            candidates = sorted(dest_dir.glob("input.*"))
            media_candidates = [c for c in candidates if not c.name.endswith((".part", ".ytdl"))]
            if not media_candidates:
                raise RuntimeError(f"yt-dlp finished but no media file found in {dest_dir}")
            downloaded_path = media_candidates[0]

        title = info.get("title")
        duration = float(info["duration"]) if info.get("duration") is not None else None
        raw_chapters = info.get("chapters") or []
        chapters = [
            VideoChapter(
                title=str(ch.get("title", "")).strip(),
                start_time=round(float(ch["start_time"]), 2),
                end_time=round(float(ch["end_time"]), 2),
            )
            for ch in raw_chapters
            if ch.get("start_time") is not None and ch.get("end_time") is not None and ch.get("title")
        ]

        safe_title = _sanitize_filename(title or info.get("id") or "video")
        filename = f"{safe_title}{downloaded_path.suffix or '.mp4'}"
        return downloaded_path, filename, title, duration, chapters


def download_video_url(
    video_id: str,
    url: str,
    dest_dir: Path,
    max_height: int | None = None,
) -> DownloadedVideo:
    """Download either a YouTube/hosted video URL or a direct video URL."""
    url = url.strip()
    is_direct, ext = _looks_like_direct_media(url)

    if is_direct:
        video_path, filename = _download_direct_url(url, dest_dir, ext)
        return DownloadedVideo(
            video_id=video_id,
            source_url=url,
            filename=filename,
            video_path=video_path,
            title=Path(filename).stem,
        )

    video_path, filename, title, duration, chapters = _download_with_ytdlp(
        url=url,
        dest_dir=dest_dir,
        max_height=max_height,
    )
    return DownloadedVideo(
        video_id=video_id,
        source_url=url,
        filename=filename,
        video_path=video_path,
        title=title,
        duration_seconds=duration,
        chapters=chapters,
    )


def download_urls_batch(
    jobs: list[dict],
    max_workers: int = 4,
) -> tuple[dict[str, DownloadedVideo], dict[str, str]]:
    """Concurrently download a batch of URL jobs."""

    def _worker(job: dict) -> DownloadedVideo:
        return download_video_url(
            video_id=job["video_id"],
            url=job["url"],
            dest_dir=job["video_dir"],
        )

    return run_threaded_batch(
        items=jobs,
        worker_fn=_worker,
        key_fn=lambda j: j["video_id"],
        desc="[Batch] Downloading URLs",
        max_workers=max_workers,
    )