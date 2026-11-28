from typing import Any, Optional
from pydantic import BaseModel, Field


class WordTimestamp(BaseModel):
    word: str
    start: float
    end: float
    speaker_id: Optional[str] = None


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
    duration_seconds: float
    frame_interval_seconds: float
    frames_extracted: int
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
    visual_context: str = Field(description="Visual details seen in the frames during this topic (slides, UI, text, actions).")


class GeminiTopicSegmentationOutput(BaseModel):
    whole_video_summary: str
    visual_overview: str
    topics: list[GeminiTopicSegment]

class BatchFailedItem(BaseModel):
    video_id: str
    filename: str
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