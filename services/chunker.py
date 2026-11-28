import math
import re
from typing import Optional

from schemas import (
    GeminiTopicSegmentationOutput,
    ScreenTextEvent,
    VectorChunk,
    WordTimestamp,
)


def _format_embedding_text(
    topic: str,
    summary: str,
    visual_context: str,
    transcript: str,
) -> str:
    parts = [f"Topic: {topic}", f"Summary: {summary}"]
    if visual_context:
        parts.append(f"Visual Context: {visual_context}")
    parts.append(f"Transcript: {transcript}")
    return "\n".join(parts)


def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", text.lower())


def _is_sentence_end(word: str) -> bool:
    cleaned = word.strip().rstrip("\"'”’)]}")
    return cleaned.endswith((".", "?", "!"))


def _resolve_topic_start_time(
    words: list[WordTimestamp],
    word_norms: list[str],
    reported_start: float,
    start_quote: str,
) -> float:
    """Ground Gemini's reported start_time using verbatim start_quote to fix LLM timestamp typos."""
    if not words or not start_quote:
        return reported_start

    quote_tokens = [_norm(tok) for tok in start_quote.split() if _norm(tok)]
    if len(quote_tokens) < 3:
        return reported_start

    lengths_to_try = [len(quote_tokens)]
    for fallback_len in (5, 4):
        if len(quote_tokens) > fallback_len:
            lengths_to_try.append(fallback_len)

    n = len(word_norms)
    for q_len in lengths_to_try:
        needle = quote_tokens[:q_len]
        matches = [
            words[i].start
            for i in range(n - q_len + 1)
            if word_norms[i : i + q_len] == needle
        ]
        if matches:
            return min(matches, key=lambda ts: abs(ts - reported_start))

    return reported_start


def _find_sentence_boundary_index(
    words: list[WordTimestamp],
    target_time: float,
    min_idx: int,
    snap_window: int = 15,
) -> int:
    """Find the word index closest to target_time, snapped to a clean sentence boundary."""
    n = len(words)
    if min_idx >= n:
        return n

    raw_idx = n
    for i in range(min_idx, n):
        if words[i].start >= target_time - 0.015:
            raw_idx = i
            break

    if raw_idx <= min_idx or raw_idx >= n:
        return raw_idx

    if _is_sentence_end(words[raw_idx - 1].word):
        return raw_idx

    lo = max(min_idx + 1, raw_idx - snap_window)
    hi = min(n, raw_idx + snap_window + 1)
    candidates = [c for c in range(lo, hi) if _is_sentence_end(words[c - 1].word)]
    if not candidates:
        return raw_idx

    return min(candidates, key=lambda c: abs(words[c].start - target_time))


def _split_words_by_sentence(
    topic_words: list[WordTimestamp],
    max_words: int,
) -> list[list[WordTimestamp]]:
    """Split oversized word lists into balanced, sentence-aligned sub-chunks <= max_words."""
    if not topic_words or len(topic_words) <= max_words:
        return [topic_words]

    sentences: list[list[WordTimestamp]] = []
    current: list[WordTimestamp] = []
    for w in topic_words:
        current.append(w)
        if _is_sentence_end(w.word):
            sentences.append(current)
            current = []
    if current:
        sentences.append(current)

    num_parts = math.ceil(len(topic_words) / max_words)
    target = math.ceil(len(topic_words) / num_parts)

    groups: list[list[WordTimestamp]] = []
    buf: list[WordTimestamp] = []
    for sent in sentences:
        if len(sent) > max_words:
            if buf:
                groups.append(buf)
                buf = []
            for i in range(0, len(sent), max_words):
                groups.append(sent[i : i + max_words])
            continue

        if buf and (
            len(buf) + len(sent) > max_words
            or (len(buf) >= target and len(groups) < num_parts - 1)
        ):
            groups.append(buf)
            buf = list(sent)
        else:
            buf.extend(sent)

    if buf:
        groups.append(buf)

    return groups


def build_topic_chunks(
    video_id: str,
    filename: str,
    duration_seconds: float,
    words: list[WordTimestamp],
    analysis: GeminiTopicSegmentationOutput,
    include_words_in_chunks: bool = False,
    max_words_per_chunk: int = 750,
    screen_text_events: list[ScreenTextEvent] | None = None,
    source_url: Optional[str] = None,
) -> list[VectorChunk]:
    """Assign ground-truth STT words into Gemini topic boundaries."""
    chunks: list[VectorChunk] = []
    if not analysis.topics:
        return chunks

    events = screen_text_events or []
    word_norms = [_norm(w.word) for w in words]
    resolved_topics = [
        (
            _resolve_topic_start_time(
                words,
                word_norms,
                t.start_time,
                getattr(t, "start_quote", "") or "",
            ),
            t,
        )
        for t in analysis.topics
    ]
    resolved_topics.sort(key=lambda item: item[0])

    boundaries: list[int] = [0]
    for idx in range(len(resolved_topics) - 1):
        next_start = resolved_topics[idx + 1][0]
        split_idx = _find_sentence_boundary_index(words, next_start, min_idx=boundaries[-1])
        boundaries.append(split_idx)
    boundaries.append(len(words))

    chunk_index = 0
    for topic_idx, (resolved_start, t) in enumerate(resolved_topics):
        is_first = topic_idx == 0
        is_last = topic_idx == len(resolved_topics) - 1

        span_start = 0.0 if is_first else max(0.0, resolved_start)
        span_end = duration_seconds if is_last else resolved_topics[topic_idx + 1][0]

        topic_words = words[boundaries[topic_idx] : boundaries[topic_idx + 1]]
        sub_word_groups = (
            _split_words_by_sentence(topic_words, max_words_per_chunk)
            if topic_words and max_words_per_chunk > 0
            else [topic_words]
        )
        total_parts = len(sub_word_groups)

        for part_idx, part_words in enumerate(sub_word_groups):
            exact_start = round(part_words[0].start, 3) if part_words else round(span_start, 3)
            exact_end = round(part_words[-1].end, 3) if part_words else round(min(span_end, duration_seconds), 3)
            transcript = " ".join(w.word for w in part_words).strip()
            speakers = sorted({w.speaker_id for w in part_words if w.speaker_id})
            chunk_screen_texts = [
                ev.text for ev in events
                if ev.end_time >= exact_start and ev.start_time <= exact_end
            ]

            chunk_id = (
                f"{video_id}_topic_{topic_idx}"
                if total_parts == 1
                else f"{video_id}_topic_{topic_idx}_part_{part_idx}"
            )
            part_topic = t.topic if total_parts == 1 else f"{t.topic} (Part {part_idx + 1}/{total_parts})"

            chunks.append(
                VectorChunk(
                    chunk_id=chunk_id,
                    chunk_index=chunk_index,
                    topic=part_topic,
                    start_time=exact_start,
                    end_time=exact_end,
                    summary=t.summary,
                    visual_context=t.visual_context,
                    transcript=transcript,
                    embedding_text=_format_embedding_text(part_topic, t.summary, t.visual_context, transcript),
                    words=part_words if include_words_in_chunks else [],
                    metadata={
                        "video_id": video_id,
                        "filename": filename,
                        "source_url": source_url,
                        "chunk_type": "topic",
                        "topic": t.topic,
                        "topic_index": topic_idx,
                        "part_index": part_idx,
                        "total_parts": total_parts,
                        "start_time": exact_start,
                        "end_time": exact_end,
                        "speakers": speakers,
                        "screen_texts": chunk_screen_texts,
                    },
                )
            )
            chunk_index += 1

    return chunks