from typing import Any, Optional
from pydantic import BaseModel, Field


class WordTimestamp(BaseModel):
    word: str
    start: float
    end: float
    speaker_id: Optional[str] = None


class ScreenTextEvent(BaseModel):
    """Deduplicated on-screen text (slides, scripture, lower-thirds) captured by local CV/OCR."""
    start_time: float
    end_time: float
    text: str


class VideoChapter(BaseModel):
    title: str
    start_time: float
    end_time: float


class VectorChunk(BaseModel):
    """Ready-to-embed topic unit for vector databases."""
    chunk_id: str
    chunk_index: int
    topic: str
    start_time: float
    end_time: float
    summary: str
    visual_context: str
    transcript: str
    embedding_text: str = Field(
        description="Pre-combined text (topic + summary + visual context + transcript) to embed."
    )
    words: list[WordTimestamp] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class VideoIngestionResponse(BaseModel):
    video_id: str
    filename: str
    source_url: Optional[str] = None
    title: Optional[str] = None
    duration_seconds: float
    stt_backend: str = ""
    frame_interval_seconds: Optional[float] = None
    frames_extracted: int
    screen_text_events: list[ScreenTextEvent] = Field(default_factory=list)
    whole_video_summary: str
    visual_overview: str
    full_transcript: str
    chunks: list[VectorChunk] = Field(default_factory=list)


# --- Internal Gemini Structured Output Schemas ---

class GeminiTopicSegment(BaseModel):
    topic: str = Field(description="Clear, searchable topic title.")
    start_quote: str = ""
    start_time: float = Field(description="Exact start timestamp in seconds from the provided word timestamps.")
    end_time: float = Field(description="Exact end timestamp in seconds from the provided word timestamps.")
    summary: str = Field(description="Concise topic summary combining transcript and sampled frames.")
    visual_context: str = Field(description="Visual details seen in the frames/OCR during this topic (slides, scripture, UI, text, actions).")


class GeminiTopicSegmentationOutput(BaseModel):
    whole_video_summary: str
    visual_overview: str
    topics: list[GeminiTopicSegment]


class BatchFailedItem(BaseModel):
    video_id: str
    filename: str
    source_url: Optional[str] = None
    stage: str
    error: str


class BatchIngestionResponse(BaseModel):
    batch_id: str
    total_files: int
    succeeded: int
    failed: int
    used_gemini_batch_api: bool
    saved_json_path: Optional[str] = None
    results: list[VideoIngestionResponse] = Field(default_factory=list)
    errors: list[BatchFailedItem] = Field(default_factory=list)


# --- JSON Request Models for URL Batch Ingestion ---

class ProcessBatchUrlsRequest(BaseModel):
    urls: list[str] = Field(..., min_length=1)
    max_workers: int = Field(default=4, ge=1, le=16)
    max_frames_per_hour: int = Field(default=50, ge=5, le=180)
    enable_ocr: bool = Field(default=True)
    diarize: bool = Field(default=False)
    include_words_in_chunks: bool = Field(default=False)
    use_gemini_batch_api: bool = Field(default=True)