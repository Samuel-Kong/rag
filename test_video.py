"""
Quick CLI runner to test the GPU + Parallel CV/OCR + Local STT + Gemini pipeline.

Examples:
  # Test CV/OCR + Local GPU Parakeet STT for $0 & save inspection outputs:
  python test_video.py videoplayback.mp4 --skip-gemini --inspect-dir ./debug_out

  # Full end-to-end test on a YouTube URL:
  python test_video.py "https://www.youtube.com/watch?v=YOUR_SERMON_ID" --inspect-dir ./debug_out
"""

import argparse
import json
import shutil
import tempfile
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from dotenv import load_dotenv

from services import chunker, downloader, gemini_service, media, stt
from services.cv_extractor import CVConfig

load_dotenv()


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect Smart CV/OCR + Local STT video pipeline.")
    parser.add_argument("source", help="YouTube URL, direct video URL, or local file path")
    parser.add_argument("--skip-gemini", action="store_true", help="Run only Download + CV/OCR + STT ($0 test)")
    parser.add_argument("--disable-ocr", action="store_true", help="Disable RapidOCR")
    parser.add_argument("--max-frames-per-hour", type=int, default=50)
    parser.add_argument("--inspect-dir", type=str, default=None, help="Directory to save kept frames & JSON output")
    args = parser.parse_args()

    video_id = str(uuid.uuid4())[:8]
    temp_dir = Path(tempfile.mkdtemp(prefix=f"test_{video_id}_"))
    t0_total = time.perf_counter()

    try:
        src = args.source
        is_url = src.startswith(("http://", "https://"))

        t0 = time.perf_counter()
        if is_url:
            print(f"[1/3] Downloading URL: {src}")
            dl = downloader.download_video_url(video_id, src, temp_dir)
            video_path = dl.video_path
            filename = dl.filename
            source_url = dl.source_url
            title = dl.title
            chapters = dl.chapters
            print(f"      Done in {time.perf_counter() - t0:.2f}s -> {filename} ({len(chapters)} chapters)")
        else:
            video_path = Path(src).resolve()
            if not video_path.exists():
                raise FileNotFoundError(f"Local file not found: {video_path}")
            filename = video_path.name
            source_url = None
            title = video_path.stem
            chapters = []
            print(f"[1/3] Using local file: {video_path}")

        t0 = time.perf_counter()
        backend = stt.get_active_stt_backend()
        print(f"[2/3] Extracting audio, then running Smart CV/OCR || STT ({backend}) in PARALLEL...")

        duration_seconds = media.get_video_duration(video_path)
        audio_path = temp_dir / "audio.wav"
        frames_dir = temp_dir / "frames"
        media.extract_audio_wav(video_path, audio_path)

        cv_cfg = CVConfig(
            enable_ocr=not args.disable_ocr,
            max_frames_per_hour=args.max_frames_per_hour,
        )

        def _timed_cv():
            ts = time.perf_counter()
            res = media.extract_smart_frames_and_ocr(video_path, frames_dir, duration_seconds, cv_cfg)
            return res, time.perf_counter() - ts

        def _timed_stt():
            ts = time.perf_counter()
            res = stt.transcribe_audio(audio_path)
            return res, time.perf_counter() - ts

        with ThreadPoolExecutor(max_workers=2) as pool:
            fut_cv = pool.submit(_timed_cv)
            fut_stt = pool.submit(_timed_stt)
            cv_result, cv_sec = fut_cv.result()
            (full_transcript, words), stt_sec = fut_stt.result()

        wall_sec = time.perf_counter() - t0
        prep = media.PreparedMedia(
            video_id=video_id,
            filename=filename,
            duration_seconds=duration_seconds,
            audio_path=audio_path,
            frames=[media.ExtractedFrame(timestamp=ts, path=fp) for ts, fp in cv_result.frame_paths],
            screen_text_events=cv_result.screen_text_events,
            source_url=source_url,
            title=title,
            chapters=chapters,
            frames_decoded=cv_result.frames_decoded,
            frames_ocr_checked=cv_result.frames_ocr_checked,
        )
        rtf = prep.duration_seconds / max(stt_sec, 0.01)
        print(
            f"      Wall time: {wall_sec:.2f}s (CV={cv_sec:.2f}s || STT={stt_sec:.2f}s, {rtf:.1f}x realtime)"
        )
        print(
            f"      duration={prep.duration_seconds:.1f}s | decoded={prep.frames_decoded} "
            f"| ocr_checked={prep.frames_ocr_checked} | kept_frames={len(prep.frames)} "
            f"| ocr_events={len(prep.screen_text_events)} | words={len(words)}"
        )

        print("\n--- Sample OCR Events (first 10) ---")
        for ev in prep.screen_text_events[:10]:
            print(f"  [{ev.start_time:6.1f}s - {ev.end_time:6.1f}s] {ev.text[:140]}")
        print(f"\nTranscript preview: {full_transcript[:300]}...")

        inspect_path = Path(args.inspect_dir) if args.inspect_dir else None
        if inspect_path:
            inspect_path.mkdir(parents=True, exist_ok=True)
            frames_out = inspect_path / "frames"
            if frames_out.exists():
                shutil.rmtree(frames_out)
            shutil.copytree(frames_dir, frames_out)
            (inspect_path / "ocr_events.json").write_text(
                json.dumps([e.model_dump() for e in prep.screen_text_events], indent=2),
                encoding="utf-8",
            )
            (inspect_path / "transcript.txt").write_text(full_transcript, encoding="utf-8")
            (inspect_path / "words.json").write_text(
                json.dumps([w.model_dump() for w in words], indent=2),
                encoding="utf-8",
            )

        if args.skip_gemini:
            print(f"\n[3/3] Skipped Gemini (--skip-gemini). Total elapsed: {time.perf_counter() - t0_total:.2f}s")
            if inspect_path:
                print(f"      Saved inspection artifacts to: {inspect_path.resolve()}")
            return

        t0 = time.perf_counter()
        print("\n[3/3] Running Gemini topic segmentation + chunking...")
        analysis = gemini_service.segment_and_summarize_by_topic(
            words=words,
            frames=prep.frames,
            duration_seconds=prep.duration_seconds,
            screen_text_events=prep.screen_text_events,
            title=prep.title,
            chapters=prep.chapters,
        )
        chunks = chunker.build_topic_chunks(
            video_id=video_id,
            filename=prep.filename,
            duration_seconds=prep.duration_seconds,
            words=words,
            analysis=analysis,
            screen_text_events=prep.screen_text_events,
            source_url=prep.source_url,
        )
        print(f"      Done in {time.perf_counter() - t0:.2f}s | {len(analysis.topics)} topics -> {len(chunks)} chunks")

        print("\n--- Generated Chunks ---")
        for c in chunks:
            print(f"  [{c.start_time:6.1f}s - {c.end_time:6.1f}s] {c.topic} ({len(c.transcript.split())} words)")
            if c.visual_context:
                print(f"      Visual: {c.visual_context[:140]}")

        if inspect_path:
            (inspect_path / "chunks.json").write_text(
                json.dumps([c.model_dump() for c in chunks], indent=2),
                encoding="utf-8",
            )
            print(f"\nSaved all inspection artifacts to: {inspect_path.resolve()}")

        print(f"\nTotal elapsed: {time.perf_counter() - t0_total:.2f}s")

    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()