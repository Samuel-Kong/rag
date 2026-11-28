import base64
import json
import os
import time
from pathlib import Path

from google import genai
from google.genai import types
from tqdm import tqdm

from schemas import GeminiTopicSegmentationOutput, WordTimestamp
from services.media import ExtractedFrame, PreparedMedia
from services.progress import _progress_enabled, run_threaded_batch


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


def _get_client() -> genai.Client:
    return genai.Client(api_key=os.environ["GEMINI_API_KEY"])


def _get_model() -> str:
    return os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")


def format_word_timestamped_transcript(words: list[WordTimestamp]) -> str:
    if not words:
        return ""
    parts: list[str] = []
    words_since_marker = 0
    needs_marker = True

    for w in words:
        if needs_marker or words_since_marker >= 12:
            parts.append(f"[{w.start:.2f}s]")
            words_since_marker = 0
            needs_marker = False
        parts.append(w.word)
        words_since_marker += 1
        if w.word.endswith((".", "?", "!")):
            needs_marker = True

    parts.append(f"[END {words[-1].end:.2f}s]")
    return " ".join(parts)


def _build_prompt(words: list[WordTimestamp], duration_seconds: float) -> str:
    stamped_transcript = format_word_timestamped_transcript(words)
    return (
        f"You are analyzing a video (total duration: {duration_seconds:.2f}s) for a RAG vector database.\n"
        "You are given:\n"
        "1. A verbatim transcript annotated with exact word-level timestamps like [12.45s].\n"
        "2. Sampled video frames labeled with their exact timestamps.\n\n"
        "Task:\n"
        "- Divide the video into fine-grained, logical, contiguous, strictly chronological subtopics covering the whole video.\n"
        "- Target roughly 2 to 5 minutes (or ~300 to 600 words) per topic chunk. "
        "Break long sections (e.g., individual songs, separate sermon points, distinct stories/illustrations, "
        "testimonies, Q&A questions, or slide transitions) into their own chunks rather than grouping them into one large block.\n"
        "- For each topic:\n"
        "  * Set `start_time` and `end_time` using the exact timestamps from the transcript, always ending cleanly at the end of a sentence.\n"
        "  * Set `start_quote` to the exact first 5 to 8 verbatim words spoken at the beginning of that topic (or an empty string if there is no speech).\n"
        "  * Write a clear, searchable `topic` title and a concise `summary` covering all key points in that chunk.\n"
        "  * Fill `visual_context` with relevant on-screen details (slides, scripture, code, charts, UI, actions) "
        "from frames that fall within that topic's time range.\n"
        "- Also provide `whole_video_summary` and `visual_overview`.\n\n"
        f"TIMESTAMPED TRANSCRIPT:\n{stamped_transcript}\n\n"
        "SAMPLED VIDEO FRAMES:"
    )


def segment_and_summarize_by_topic(
    words: list[WordTimestamp],
    frames: list[ExtractedFrame],
    duration_seconds: float,
) -> GeminiTopicSegmentationOutput:
    """Single-video synchronous inline call."""
    client = _get_client()
    contents: list = [_build_prompt(words, duration_seconds)]

    for frame in frames:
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


def segment_batch_multithreaded(
    items: list[tuple[PreparedMedia, list[WordTimestamp]]],
    max_workers: int = 4,
) -> tuple[dict[str, GeminiTopicSegmentationOutput], dict[str, str]]:
    """Fast concurrent Gemini calls via ThreadPoolExecutor (no batch queue wait)."""

    def _worker(pair: tuple[PreparedMedia, list[WordTimestamp]]) -> GeminiTopicSegmentationOutput:
        media_item, words = pair
        return segment_and_summarize_by_topic(words, media_item.frames, media_item.duration_seconds)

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
    True Gemini Batch API:
    1) Serializes all videos' transcripts + base64 keyframes into a single JSONL file.
    2) Uploads JSONL via Files API and submits `client.batches.create(...)`.
    3) Polls with tqdm until completion, downloads results, and parses per video_id.
    """
    if not items:
        return {}, {}

    client = _get_client()
    jsonl_path = temp_dir / f"gemini_batch_{batch_id}.jsonl"
    uploaded_jsonl = None

    # 1. Write JSONL payload
    with open(jsonl_path, "w", encoding="utf-8") as f:
        for media_item, words in items:
            parts: list[dict] = [{"text": _build_prompt(words, media_item.duration_seconds)}]
            for frame in media_item.frames:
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
                "key": media_item.video_id,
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

    try:
        # 2. Upload JSONL & submit Batch Job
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

        # 3. Poll until terminal state with tqdm feedback
        terminal_states = {
            "JOB_STATE_SUCCEEDED",
            "JOB_STATE_FAILED",
            "JOB_STATE_CANCELLED",
            "JOB_STATE_EXPIRED",
        }
        pbar = tqdm(
            desc=f"[Batch] Gemini Batch API ({len(items)} videos)",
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

        # 4. Download and parse JSONL output
        successes: dict[str, GeminiTopicSegmentationOutput] = {}
        errors: dict[str, str] = {}

        result_bytes = client.files.download(file=batch_job.dest.file_name)
        for line in result_bytes.decode("utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            key = row.get("key", "unknown")
            if "error" in row and row["error"]:
                errors[key] = str(row["error"])
                continue
            try:
                raw_text = row["response"]["candidates"][0]["content"]["parts"][0]["text"]
                successes[key] = GeminiTopicSegmentationOutput.model_validate_json(raw_text)
            except Exception as exc:
                errors[key] = f"Failed to parse batch response: {exc}"

        return successes, errors

    finally:
        if uploaded_jsonl:
            try:
                client.files.delete(name=uploaded_jsonl.name)
            except Exception:
                pass