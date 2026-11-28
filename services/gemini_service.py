import base64
import json
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from google import genai
from google.genai import types
from tqdm import tqdm

from schemas import (
    GeminiTopicSegmentationOutput,
    ScreenTextEvent,
    VideoChapter,
    WordTimestamp,
)
from services.media import ExtractedFrame, PreparedMedia
from services.progress import _progress_enabled, run_threaded_batch
from services.topic_detector import TopicShiftHint, detect_topic_shifts


# Explicit dereferenced schema required by Gemini Batch API JSONL (avoids Pydantic $defs/$ref issues)
GEMINI_TOPIC_RESPONSE_SCHEMA = {
    "type": "OBJECT",
    "required": ["whole_video_summary", "visual_overview", "topics"],
    "properties": {
        "whole_video_summary": {"type": "STRING"},
        "visual_overview": {"type": "STRING"},
        "topics": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "required": [
                    "topic",
                    "start_time",
                    "end_time",
                    "start_quote",
                    "summary",
                    "visual_context",
                ],
                "properties": {
                    "topic": {"type": "STRING"},
                    "start_time": {"type": "NUMBER"},
                    "end_time": {"type": "NUMBER"},
                    "start_quote": {"type": "STRING"},
                    "summary": {"type": "STRING"},
                    "visual_context": {"type": "STRING"},
                },
            },
        },
    },
}


@dataclass
class _AnalysisWindow:
    window_index: int
    total_windows: int
    start_time: float
    end_time: float
    words: list[WordTimestamp]
    frames: list[ExtractedFrame]
    screen_text_events: list[ScreenTextEvent]
    topic_hints: list[TopicShiftHint]
    chapters: list[VideoChapter]


def _get_client() -> genai.Client:
    return genai.Client(api_key=os.environ["GEMINI_API_KEY"])


def _get_model() -> str:
    return os.getenv("GEMINI_MODEL", "gemini-2.5-flash-lite")


def _is_sentence_end(word: str) -> bool:
    cleaned = word.strip().rstrip("\"'”’)]}")
    return cleaned.endswith((".", "?", "!"))


def _snap_word_idx_to_sentence(
    words: list[WordTimestamp],
    target_time: float,
    min_idx: int,
    max_idx: int,
    snap_window: int = 20,
) -> int:
    raw_idx = max_idx
    for i in range(min_idx, max_idx):
        if words[i].start >= target_time:
            raw_idx = i
            break

    if raw_idx <= min_idx or raw_idx >= max_idx:
        return raw_idx
    if _is_sentence_end(words[raw_idx - 1].word):
        return raw_idx

    lo = max(min_idx + 1, raw_idx - snap_window)
    hi = min(max_idx, raw_idx + snap_window + 1)
    candidates = [c for c in range(lo, hi) if _is_sentence_end(words[c - 1].word)]
    if not candidates:
        return raw_idx
    return min(candidates, key=lambda c: abs(words[c].start - target_time))


def _build_analysis_windows(
    words: list[WordTimestamp],
    frames: list[ExtractedFrame],
    duration_seconds: float,
    screen_text_events: list[ScreenTextEvent] | None = None,
    chapters: list[VideoChapter] | None = None,
    topic_hints: list[TopicShiftHint] | None = None,
) -> list[_AnalysisWindow]:
    """
    Keep short videos (<=22 min / <=3,900 words) as 1 window.
    Split long videos into ~18-20 min (~3,200-word) windows cut cleanly at the
    strongest semantic/pause/chapter boundaries so Flash-Lite stays fine-grained
    and never collapses 15-minute chapters into identical (Part 1/5) summaries.
    """
    events = sorted(screen_text_events or [], key=lambda e: e.start_time)
    chaps = sorted(chapters or [], key=lambda c: c.start_time)
    if topic_hints is None:
        topic_hints = detect_topic_shifts(
            words=words,
            screen_text_events=events,
            duration_seconds=duration_seconds,
        )

    win_secs = float(os.getenv("GEMINI_WINDOW_SECONDS", "1200"))   # 20 min
    win_words_target = int(os.getenv("GEMINI_WINDOW_MAX_WORDS", "3300"))

    needs_windowing = (
        bool(words)
        and (duration_seconds > win_secs * 1.15 or len(words) > int(win_words_target * 1.15))
    )

    if not needs_windowing:
        return [
            _AnalysisWindow(
                window_index=0,
                total_windows=1,
                start_time=0.0,
                end_time=duration_seconds,
                words=words,
                frames=frames,
                screen_text_events=events,
                topic_hints=topic_hints,
                chapters=chaps,
            )
        ]

    num_windows = max(
        math.ceil(duration_seconds / win_secs),
        math.ceil(len(words) / win_words_target),
    )
    num_windows = max(2, min(num_windows, 24))

    # Candidate macro-split anchors: semantic shifts + YouTube chapter starts
    anchor_candidates: list[tuple[float, float]] = [(h.timestamp, h.score) for h in topic_hints]
    for ch in chaps:
        if ch.start_time > 60.0:
            anchor_candidates.append((ch.start_time, 0.35))

    n_words = len(words)
    split_indices: list[int] = [0]
    for k in range(1, num_windows):
        ideal_idx = int(round(n_words * k / num_windows))
        ideal_ts = words[min(n_words - 1, ideal_idx)].start

        # Search for strongest semantic/chapter anchor within +-4 min of ideal target
        best_ts = ideal_ts
        best_rank = -1e9
        for cand_ts, score in anchor_candidates:
            dist = abs(cand_ts - ideal_ts)
            if dist <= 240.0:
                rank = score - (dist / 240.0) * 0.12
                if rank > best_rank:
                    best_rank = rank
                    best_ts = cand_ts

        min_idx = split_indices[-1] + 250
        max_idx = n_words - 250 * (num_windows - k)
        if min_idx >= max_idx:
            break

        snapped = _snap_word_idx_to_sentence(words, best_ts, min_idx=min_idx, max_idx=max_idx)
        split_indices.append(snapped)

    split_indices.append(n_words)
    actual_total = len(split_indices) - 1

    windows: list[_AnalysisWindow] = []
    for w_idx in range(actual_total):
        s_i = split_indices[w_idx]
        e_i = split_indices[w_idx + 1]
        w_words = words[s_i:e_i]
        w_start = 0.0 if w_idx == 0 else w_words[0].start
        next_start = duration_seconds if w_idx == actual_total - 1 else words[e_i].start
        w_end = duration_seconds if w_idx == actual_total - 1 else w_words[-1].end

        if w_idx == actual_total - 1:
            w_frames = [f for f in frames if f.timestamp >= w_start]
            w_events = [e for e in events if e.end_time >= w_start]
        else:
            w_frames = [f for f in frames if w_start <= f.timestamp < next_start]
            w_events = [e for e in events if e.end_time >= w_start and e.start_time < next_start]

        w_hints = [h for h in topic_hints if w_start + 25.0 <= h.timestamp <= w_end - 25.0]
        w_chaps = [c for c in chaps if c.end_time >= w_start and c.start_time < next_start]

        windows.append(
            _AnalysisWindow(
                window_index=w_idx,
                total_windows=actual_total,
                start_time=w_start,
                end_time=w_end,
                words=w_words,
                frames=w_frames,
                screen_text_events=w_events,
                topic_hints=w_hints,
                chapters=w_chaps,
            )
        )

    return windows


def _merge_window_outputs(
    window_outputs: list[GeminiTopicSegmentationOutput],
) -> GeminiTopicSegmentationOutput:
    if len(window_outputs) == 1:
        return window_outputs[0]

    all_topics = []
    summaries: list[str] = []
    visuals: list[str] = []

    for out in window_outputs:
        all_topics.extend(out.topics)
        if out.whole_video_summary.strip():
            summaries.append(out.whole_video_summary.strip())
        if out.visual_overview.strip():
            visuals.append(out.visual_overview.strip())

    all_topics.sort(key=lambda t: t.start_time)
    return GeminiTopicSegmentationOutput(
        whole_video_summary=" ".join(summaries),
        visual_overview=" ".join(visuals),
        topics=all_topics,
    )


def format_word_timestamped_transcript(
    words: list[WordTimestamp],
    screen_text_events: list[ScreenTextEvent] | None = None,
) -> str:
    events = sorted(screen_text_events or [], key=lambda e: e.start_time)
    ev_idx = 0

    if not words:
        if not events:
            return ""
        return "\n".join(
            f"[{ev.start_time:.1f}s-{ev.end_time:.1f}s SCREEN_TEXT: \"{ev.text}\"]"
            for ev in events
        )

    parts: list[str] = []
    words_since_marker = 0
    needs_marker = True

    for w in words:
        while ev_idx < len(events) and events[ev_idx].start_time <= w.start:
            ev = events[ev_idx]
            parts.append(f"\n[{ev.start_time:.1f}s-{ev.end_time:.1f}s SCREEN_TEXT: \"{ev.text}\"]\n")
            ev_idx += 1
            needs_marker = True

        if needs_marker or words_since_marker >= 12:
            parts.append(f"[{w.start:.2f}s]")
            words_since_marker = 0
            needs_marker = False
        parts.append(w.word)
        words_since_marker += 1
        if w.word.endswith((".", "?", "!")):
            needs_marker = True

    while ev_idx < len(events):
        ev = events[ev_idx]
        parts.append(f"\n[{ev.start_time:.1f}s-{ev.end_time:.1f}s SCREEN_TEXT: \"{ev.text}\"]")
        ev_idx += 1

    parts.append(f"[END {words[-1].end:.2f}s]")
    return " ".join(parts)


def _format_shift_hints_block(hints: list[TopicShiftHint]) -> str:
    if not hints:
        return (
            "DETECTED TRANSITION ZONES: None strongly detected (this may be a short or single-topic segment; "
            "only split if there is a genuine topic change).\n\n"
        )

    lines = [
        f"DETECTED APPROXIMATE TRANSITION ZONES ({len(hints)} zones flagged via semantic + pause + slide analysis):"
    ]
    for h in hints:
        screen_part = f' | slide/screen: "{h.screen_preview}"' if h.screen_preview else ""
        lines.append(f"  - around {h.timestamp:.0f}s ({h.reason}){screen_part}")
    lines.append(
        "IMPORTANT: These timestamps are APPROXIMATE transition zones (±30s), NOT exact cut points. "
        "Always read the transcript around each zone to set `start_time` and `start_quote` to the TRUE logical "
        "opening sentence of each new speaker, song, testimony, offering, announcement, story, sermon point, or illustration—"
        "never start mid-illustration or let a new topic bleed into a preceding one just to match a zone timestamp.\n"
    )
    return "\n".join(lines) + "\n"


def _build_window_prompt(
    window: _AnalysisWindow,
    total_duration_seconds: float,
    title: Optional[str] = None,
) -> str:
    stamped_transcript = format_word_timestamped_transcript(window.words, window.screen_text_events)

    meta_lines: list[str] = []
    if title:
        meta_lines.append(f"Video Title: {title}")
    if window.total_windows > 1:
        meta_lines.append(
            f"Segment Window: Part {window.window_index + 1} of {window.total_windows} "
            f"(time span {window.start_time:.1f}s – {window.end_time:.1f}s of total {total_duration_seconds:.1f}s video). "
            "Cover ONLY this window's time span completely from its first spoken word to its last."
        )
    if window.chapters:
        ch_str = "; ".join(f"{c.start_time:.0f}s: {c.title}" for c in window.chapters[:25])
        meta_lines.append(
            f"Macro Author Chapters in this span (broad containers—SUBDIVIDE long chapters into distinct 2-5 min subtopics/stories): {ch_str}"
        )
    meta_block = ("\n".join(meta_lines) + "\n\n") if meta_lines else ""
    hints_block = _format_shift_hints_block(window.topic_hints)

    return (
        f"You are analyzing a video segment ({window.start_time:.1f}s to {window.end_time:.1f}s) for a RAG vector database.\n"
        f"{meta_block}"
        "You are given:\n"
        "1. Approximate transition zones flagged by local semantic embeddings, pauses, and slide changes.\n"
        "2. A verbatim spoken transcript annotated with exact word-level timestamps like [12.45s].\n"
        "3. Interleaved `[start-end SCREEN_TEXT: \"...\"]` markers extracted via OCR whenever slides, "
        "scripture verses, lower-thirds, or on-screen text appeared/changed.\n"
        "4. Deduplicated high-signal video keyframes labeled with their exact timestamps.\n\n"
        f"{hints_block}"
        "Task:\n"
        "- Divide this segment into fine-grained, logical, contiguous, strictly chronological topics covering its entire span.\n"
        "- Granularity & Sizing rules (CRITICAL):\n"
        "  * Target crisp ~200 to 450 word self-contained topics (roughly 1.5 to 3.5 minutes).\n"
        "  * NEVER bundle multiple distinct sub-stories, games, or incidents into one giant topic.\n"
        "    For example: split individual pets/animals into separate topics; split individual video game levels "
        "    into separate topics; split distinct sermon illustrations into separate topics.\n"
        "  * Hard ceiling: If a story or point spans more than 450 words, divide it into natural logical phases "
        "    (e.g., 'The Setup / Incident' and 'The Aftermath / Resolution'), each with its OWN distinct topic title, "
        "    start_time, end_time, summary, and visual_context.\n"
        "- Strict alignment rules (CRITICAL):\n"
        "  * Set `start_time` and `end_time` using exact SPOKEN timestamps from the transcript, starting cleanly on the first spoken sentence of that topic and ending cleanly at the end of a sentence.\n"
        "  * Set `start_quote` to the exact first 5 to 8 verbatim SPOKEN words at `start_time` "
        "(NEVER copy from `SCREEN_TEXT` markers for `start_quote`; use empty string only if there is no speech).\n"
        "  * Your `topic`, `summary`, and `visual_context` MUST describe ONLY what actually happens strictly between THIS topic's `start_time` and `end_time`—never reference slides, quotes, or stories from an adjacent topic.\n"
        "  * Fill `visual_context` with relevant on-screen details (slides, exact scripture references, speaker names, "
        "quotes, URLs, diagrams, UI, physical demonstrations) from `SCREEN_TEXT` and frames within that topic's time range.\n"
        "- Also provide a concise `whole_video_summary` and `visual_overview` for this segment.\n\n"
        f"TIMESTAMPED TRANSCRIPT & ON-SCREEN TEXT:\n{stamped_transcript}\n\n"
        "SAMPLED KEYFRAMES:"
    )


def _call_gemini_for_window(
    window: _AnalysisWindow,
    total_duration_seconds: float,
    title: Optional[str] = None,
) -> GeminiTopicSegmentationOutput:
    client = _get_client()
    contents: list = [_build_window_prompt(window, total_duration_seconds, title=title)]

    for frame in window.frames:
        mins, secs = divmod(int(frame.timestamp), 60)
        contents.append(f"Frame at {frame.timestamp:.1f}s ({mins:02d}:{secs:02d}):")
        contents.append(
            types.Part.from_bytes(
                data=frame.path.read_bytes(),
                mime_type="image/jpeg",
            )
        )

    response = client.models.generate_content(
        model=_get_model(),
        contents=contents,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=GeminiTopicSegmentationOutput,
            temperature=0.2,
            max_output_tokens=16384,
        ),
    )
    return response.parsed or GeminiTopicSegmentationOutput.model_validate_json(response.text)


def segment_and_summarize_by_topic(
    words: list[WordTimestamp],
    frames: list[ExtractedFrame],
    duration_seconds: float,
    screen_text_events: list[ScreenTextEvent] | None = None,
    title: Optional[str] = None,
    chapters: list[VideoChapter] | None = None,
    topic_hints: list[TopicShiftHint] | None = None,
) -> GeminiTopicSegmentationOutput:
    """
    Single-video call with automatic semantic windowing:
    - <=22 min: 1 call
    - >22 min: parallel ~20-min windows (~3x faster & far sharper RAG topics at same token cost)
    """
    windows = _build_analysis_windows(
        words=words,
        frames=frames,
        duration_seconds=duration_seconds,
        screen_text_events=screen_text_events,
        chapters=chapters,
        topic_hints=topic_hints,
    )

    if len(windows) == 1:
        return _call_gemini_for_window(windows[0], duration_seconds, title=title)

    print(
        f"  [Gemini] Auto-windowed into {len(windows)} parallel ~20m segments "
        f"({', '.join(f'{w.start_time:.0f}-{w.end_time:.0f}s' for w in windows)})"
    )
    max_win_workers = min(4, len(windows))
    with ThreadPoolExecutor(max_workers=max_win_workers) as pool:
        futures = [
            pool.submit(_call_gemini_for_window, w, duration_seconds, title)
            for w in windows
        ]
        outputs = [f.result() for f in futures]

    return _merge_window_outputs(outputs)


def segment_batch_multithreaded(
    items: list[tuple[PreparedMedia, list[WordTimestamp]]],
    max_workers: int = 4,
) -> tuple[dict[str, GeminiTopicSegmentationOutput], dict[str, str]]:
    """Fast concurrent Gemini calls via ThreadPoolExecutor (no batch queue wait)."""

    def _worker(pair: tuple[PreparedMedia, list[WordTimestamp]]) -> GeminiTopicSegmentationOutput:
        media_item, words = pair
        return segment_and_summarize_by_topic(
            words=words,
            frames=media_item.frames,
            duration_seconds=media_item.duration_seconds,
            screen_text_events=media_item.screen_text_events,
            title=media_item.title,
            chapters=media_item.chapters,
        )

    return run_threaded_batch(
        items=items,
        worker_fn=_worker,
        key_fn=lambda pair: pair[0].video_id,
        desc="[Batch] Gemini (multithreaded)",
        max_workers=max_workers,
    )


def segment_batch_gemini_api(
    batch_id: str,
    items: list[tuple[PreparedMedia, list[WordTimestamp]]],
    temp_dir: Path,
    poll_interval_seconds: float = 10.0,
) -> tuple[dict[str, GeminiTopicSegmentationOutput], dict[str, str]]:
    """
    True Gemini Batch API with automatic windowing:
    - Packs all video windows into ONE single JSONL upload (`key = "{video_id}__w{idx}"`)
    - Polls ONE batch job, then stitches all windows back per `video_id`.
    """
    if not items:
        return {}, {}

    client = _get_client()
    jsonl_path = temp_dir / f"gemini_batch_{batch_id}.jsonl"
    uploaded_jsonl = None

    expected_windows_by_vid: dict[str, int] = {}
    total_requests = 0

    with open(jsonl_path, "w", encoding="utf-8") as f:
        for media_item, words in items:
            windows = _build_analysis_windows(
                words=words,
                frames=media_item.frames,
                duration_seconds=media_item.duration_seconds,
                screen_text_events=media_item.screen_text_events,
                chapters=media_item.chapters,
            )
            expected_windows_by_vid[media_item.video_id] = len(windows)

            for w in windows:
                prompt_text = _build_window_prompt(
                    window=w,
                    total_duration_seconds=media_item.duration_seconds,
                    title=media_item.title,
                )
                parts: list[dict] = [{"text": prompt_text}]
                for frame in w.frames:
                    mins, secs = divmod(int(frame.timestamp), 60)
                    parts.append({"text": f"Frame at {frame.timestamp:.1f}s ({mins:02d}:{secs:02d}):"})
                    parts.append(
                        {
                            "inlineData": {
                                "mimeType": "image/jpeg",
                                "data": base64.b64encode(frame.path.read_bytes()).decode("ascii"),
                            }
                        }
                    )

                line_obj = {
                    "key": f"{media_item.video_id}__w{w.window_index}",
                    "request": {
                        "contents": [{"role": "user", "parts": parts}],
                        "generationConfig": {
                            "responseMimeType": "application/json",
                            "responseSchema": GEMINI_TOPIC_RESPONSE_SCHEMA,
                            "temperature": 0.2,
                            "maxOutputTokens": 16384,
                        },
                    },
                }
                f.write(json.dumps(line_obj) + "\n")
                total_requests += 1

    try:
        uploaded_jsonl = client.files.upload(
            file=str(jsonl_path),
            config=types.UploadFileConfig(
                display_name=f"batch_{batch_id}",
                mime_type="jsonl",
            ),
        )
        batch_job = client.batches.create(
            model=_get_model(),
            src=uploaded_jsonl.name,
            config={"display_name": f"video_rag_{batch_id}"},
        )

        terminal_states = {
            "JOB_STATE_SUCCEEDED",
            "JOB_STATE_FAILED",
            "JOB_STATE_CANCELLED",
            "JOB_STATE_EXPIRED",
        }
        pbar = tqdm(
            desc=f"[Batch] Gemini Batch API ({len(items)} videos / {total_requests} windows)",
            bar_format="{desc} | state={postfix} | elapsed={elapsed}",
            disable=not _progress_enabled(),
        )
        try:
            while batch_job.state.name not in terminal_states:
                pbar.set_postfix_str(batch_job.state.name)
                pbar.update(0)
                time.sleep(poll_interval_seconds)
                batch_job = client.batches.get(name=batch_job.name)
            pbar.set_postfix_str(batch_job.state.name)
        finally:
            pbar.close()

        if batch_job.state.name != "JOB_STATE_SUCCEEDED":
            err_msg = f"Gemini Batch job ended with state {batch_job.state.name}: {getattr(batch_job, 'error', '')}"
            return {}, {m.video_id: err_msg for m, _ in items}

        window_results: dict[str, dict[int, GeminiTopicSegmentationOutput]] = {}
        errors: dict[str, str] = {}

        result_bytes = client.files.download(file=batch_job.dest.file_name)
        for line in result_bytes.decode("utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            raw_key = str(row.get("key", "unknown"))
            if "__w" in raw_key:
                vid_id, w_str = raw_key.rsplit("__w", 1)
                w_idx = int(w_str)
            else:
                vid_id, w_idx = raw_key, 0

            if "error" in row and row["error"]:
                errors[vid_id] = str(row["error"])
                continue
            try:
                raw_text = row["response"]["candidates"][0]["content"]["parts"][0]["text"]
                parsed = GeminiTopicSegmentationOutput.model_validate_json(raw_text)
                window_results.setdefault(vid_id, {})[w_idx] = parsed
            except Exception as exc:
                errors[vid_id] = f"Failed to parse batch response (window {w_idx}): {exc}"

        successes: dict[str, GeminiTopicSegmentationOutput] = {}
        for vid_id, expected_count in expected_windows_by_vid.items():
            if vid_id in errors:
                continue
            got = window_results.get(vid_id, {})
            if len(got) != expected_count:
                errors[vid_id] = f"Incomplete batch windows: got {len(got)}/{expected_count}"
                continue
            ordered = [got[i] for i in range(expected_count)]
            successes[vid_id] = _merge_window_outputs(ordered)

        return successes, errors

    finally:
        if uploaded_jsonl:
            try:
                client.files.delete(name=uploaded_jsonl.name)
            except Exception:
                pass