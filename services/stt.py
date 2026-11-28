import os
from pathlib import Path
from elevenlabs.client import ElevenLabs
from schemas import WordTimestamp
from services.media import PreparedMedia
from services.progress import run_threaded_batch


def transcribe_audio(audio_path: Path, diarize: bool = True) -> tuple[str, list[WordTimestamp]]:
    """Transcribe audio with ElevenLabs STT and return full text + word timestamps."""
    client = ElevenLabs(api_key=os.environ["ELEVENLABS_API_KEY"])

    with open(audio_path, "rb") as audio_file:
        result = client.speech_to_text.convert(
            file=audio_file,
            model_id="scribe_v1",
            timestamps_granularity="word",
            diarize=diarize,
        )

    words: list[WordTimestamp] = []
    for item in getattr(result, "words", []) or []:
        # Filter out spacing/audio_event tokens if only spoken words are needed
        if getattr(item, "type", "word") != "word":
            continue
        words.append(
            WordTimestamp(
                word=item.text,
                start=round(float(item.start), 3),
                end=round(float(item.end), 3),
                speaker_id=getattr(item, "speaker_id", None),
            )
        )

    full_text = getattr(result, "text", "") or " ".join(w.word for w in words)
    return full_text.strip(), words


def transcribe_audio_batch(
    media_items: list[PreparedMedia],
    diarize: bool = True,
    max_workers: int = 4,
) -> tuple[dict[str, tuple[str, list[WordTimestamp]]], dict[str, str]]:
    """Run ElevenLabs Scribe STT concurrently across all extracted audio files."""

    def _worker(item: PreparedMedia) -> tuple[str, list[WordTimestamp]]:
        return transcribe_audio(item.audio_path, diarize=diarize)

    return run_threaded_batch(
        items=media_items,
        worker_fn=_worker,
        key_fn=lambda item: item.video_id,
        desc="[Batch] ElevenLabs STT",
        max_workers=max_workers,
    )