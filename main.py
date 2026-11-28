import asyncio
import json
import os
import shutil
import tempfile
import uuid
from pathlib import Path
from typing import Any, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile, status
from google import genai
from pydantic import BaseModel, Field

from schemas import (
    BatchFailedItem,
    BatchIngestionResponse,
    ProcessBatchUrlsRequest,
    VideoIngestionResponse,
)
from services import chunker, downloader, gemini_service, media, stt
from services.cv_extractor import CVConfig
from services.job_manager import (
    create_job,
    get_job,
    list_recent_jobs,
    submit_background_task,
    update_job_progress,
)
from services.progress import PipelineProgress
from services.vector_store import save_chunks, search_chunks

load_dotenv()

app = FastAPI(
    title="Video Topic-RAG API",
    version="4.3.0",
    description="Multimodal Video Topic Segmentation, Background Job Queue, Vector Search, and RAG Q&A API.",
)


# --- Schemas ---

class SearchQueryRequest(BaseModel):
    query: str
    top_k: int = Field(default=4, ge=1, le=10)
    video_id: Optional[str] = None


class AskQuestionRequest(BaseModel):
    question: str
    top_k: int = Field(default=3, ge=1, le=6)
    video_id: Optional[str] = None


class SearchResultItem(BaseModel):
    score: float
    video_id: str
    filename: str
    source_url: Optional[str] = None
    topic: str
    start_time: float
    end_time: float
    timestamp_url: Optional[str] = None
    summary: str
    visual_context: str
    transcript: str


class AskQuestionResponse(BaseModel):
    question: str
    answer: str
    sources: list[SearchResultItem]


class JobSubmitResponse(BaseModel):
    job_id: str
    status: str
    check_status_url: str
    total_items: int


# --- Helpers ---

def _format_timestamp_url(source_url: Optional[str], start_time: float) -> Optional[str]:
    """Appends exact start seconds to YouTube or hosted URLs (e.g. &t=4806s)."""
    if not source_url:
        return None
    seconds = int(start_time)
    sep = "&" if "?" in source_url else "?"
    return f"{source_url}{sep}t={seconds}s"


def _parse_url_list(raw_urls: list[str] | None) -> list[str]:
    """Accept repeated form fields, newline-separated URLs, or a JSON array string."""
    if not raw_urls:
        return []
    parsed: list[str] = []
    for entry in raw_urls:
        s = entry.strip()
        if not s:
            continue
        if s.startswith("["):
            try:
                items = json.loads(s)
                if isinstance(items, list):
                    parsed.extend(str(u).strip() for u in items if str(u).strip())
                    continue
            except Exception:
                pass
        parsed.extend(line.strip() for line in s.splitlines() if line.strip())
    return parsed


# --- Shared Batch Pipeline Engine ---

async def _run_batch_pipeline(
    url_list: list[str],
    upload_files: list[UploadFile],
    max_workers: int,
    max_frames_per_hour: int,
    enable_ocr: bool,
    diarize: bool,
    include_words_in_chunks: bool,
    use_gemini_batch_api: bool,
) -> BatchIngestionResponse:
    batch_id = str(uuid.uuid4())[:8]
    temp_dir = Path(tempfile.mkdtemp(prefix=f"batch_{batch_id}_"))
    errors: list[BatchFailedItem] = []

    try:
        cv_config = CVConfig(
            enable_ocr=enable_ocr,
            max_frames_per_hour=max_frames_per_hour,
        )

        media_jobs: list[dict] = []
        url_jobs: list[dict] = []
        meta_by_id: dict[str, tuple[str, Optional[str]]] = {}

        # 0a. Queue URL downloads
        for url in url_list:
            vid_id = str(uuid.uuid4())
            vid_dir = temp_dir / vid_id
            vid_dir.mkdir(parents=True, exist_ok=True)
            meta_by_id[vid_id] = (url, url)
            url_jobs.append({"video_id": vid_id, "url": url, "video_dir": vid_dir})

        # 0b. Save uploaded local files
        for upload in upload_files:
            vid_id = str(uuid.uuid4())
            fname = upload.filename or f"{vid_id}.mp4"
            meta_by_id[vid_id] = (fname, None)
            vid_dir = temp_dir / vid_id
            vid_dir.mkdir(parents=True, exist_ok=True)
            suffix = Path(fname).suffix or ".mp4"
            video_path = vid_dir / f"input{suffix}"

            with open(video_path, "wb") as buf:
                shutil.copyfileobj(upload.file, buf)

            media_jobs.append(
                {
                    "video_id": vid_id,
                    "filename": fname,
                    "video_path": video_path,
                    "audio_path": vid_dir / "audio.wav",
                    "frames_dir": vid_dir / "frames",
                    "source_url": None,
                    "title": Path(fname).stem,
                    "chapters": [],
                }
            )

        # 1. Multithreaded URL downloads
        if url_jobs:
            dl_map, dl_errs = await asyncio.to_thread(
                downloader.download_urls_batch,
                url_jobs,
                max_workers,
            )
            for vid_id, err in dl_errs.items():
                fname, src_url = meta_by_id[vid_id]
                errors.append(
                    BatchFailedItem(
                        video_id=vid_id,
                        filename=fname,
                        source_url=src_url,
                        stage="download",
                        error=err,
                    )
                )
            for vid_id, dl in dl_map.items():
                meta_by_id[vid_id] = (dl.filename, dl.source_url)
                vid_dir = dl.video_path.parent
                media_jobs.append(
                    {
                        "video_id": vid_id,
                        "filename": dl.filename,
                        "video_path": dl.video_path,
                        "audio_path": vid_dir / "audio.wav",
                        "frames_dir": vid_dir / "frames",
                        "source_url": dl.source_url,
                        "title": dl.title,
                        "chapters": dl.chapters,
                    }
                )

        # 2. Fast audio extraction so CV/OCR and STT can run IN PARALLEL
        audio_map, audio_errs = await asyncio.to_thread(
            media.extract_audio_batch,
            media_jobs,
            max_workers,
        )
        for vid_id, err in audio_errs.items():
            fname, src_url = meta_by_id.get(vid_id, ("unknown", None))
            errors.append(
                BatchFailedItem(
                    video_id=vid_id,
                    filename=fname,
                    source_url=src_url,
                    stage="ffmpeg_audio",
                    error=err,
                )
            )

        valid_jobs = [j for j in media_jobs if j["video_id"] in audio_map]
        durations_by_id = {vid_id: dur for vid_id, (dur, _) in audio_map.items()}
        stt_inputs = [(vid_id, wav_path) for vid_id, (_, wav_path) in audio_map.items()]
        stt_backend = stt.get_active_stt_backend()

        # 3. Run Smart CV/OCR batch AND STT batch in PARALLEL
        update_job_progress(job_id, stage=f"cv_ocr_and_stt ({stt_backend})", progress_percent=45)
        cv_config = CVConfig(enable_ocr=enable_ocr, max_frames_per_hour=max_frames_per_hour)

        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=2) as pool:
            fut_cv = pool.submit(
                media.extract_visuals_batch, valid_jobs, durations_by_id, cv_config, max_workers
            )
            fut_stt = pool.submit(
                stt.transcribe_audio_batch, stt_inputs, diarize, max_workers
            )
            prepared_map, cv_errs = fut_cv.result()
            stt_map, stt_errs = fut_stt.result()

        for vid_id, err in cv_errs.items():
            fname, src_url = meta_by_id.get(vid_id, ("unknown", None))
            errors.append(
                BatchFailedItem(
                    video_id=vid_id,
                    filename=fname,
                    source_url=src_url,
                    stage="cv_ocr",
                    error=err,
                )
            )
        for vid_id, err in stt_errs.items():
            fname, src_url = meta_by_id.get(vid_id, ("unknown", None))
            errors.append(
                BatchFailedItem(
                    video_id=vid_id,
                    filename=fname,
                    source_url=src_url,
                    stage=f"stt:{stt_backend}",
                    error=err,
                )
            )

        # 4. Gemini batch (only videos that succeeded in both stages)
        gemini_inputs = [
            (prepared_map[vid_id], stt_map[vid_id][1])
            for vid_id in stt_map
            if vid_id in prepared_map
        ]

        if use_gemini_batch_api:
            analysis_map, gemini_errs = await asyncio.to_thread(
                gemini_service.segment_batch_gemini_api,
                batch_id,
                gemini_inputs,
                temp_dir,
            )
        else:
            analysis_map, gemini_errs = await asyncio.to_thread(
                gemini_service.segment_batch_multithreaded,
                gemini_inputs,
                max_workers,
            )

        for vid_id, err in gemini_errs.items():
            fname, src_url = meta_by_id.get(vid_id, ("unknown", None))
            errors.append(
                BatchFailedItem(
                    video_id=vid_id,
                    filename=fname,
                    source_url=src_url,
                    stage="gemini",
                    error=err,
                )
            )

        # 5. Build vector chunks & auto-index into Qdrant
        results: list[VideoIngestionResponse] = []
        for vid_id, analysis in analysis_map.items():
            prep = prepared_map[vid_id]
            full_transcript, words = stt_map[vid_id]
            chunks = chunker.build_topic_chunks(
                video_id=vid_id,
                filename=prep.filename,
                duration_seconds=prep.duration_seconds,
                words=words,
                analysis=analysis,
                include_words_in_chunks=include_words_in_chunks,
                screen_text_events=prep.screen_text_events,
                source_url=prep.source_url,
            )

            # Auto-save chunks to persistent Qdrant vector database
            save_chunks(chunks)

            results.append(
                VideoIngestionResponse(
                    video_id=vid_id,
                    filename=prep.filename,
                    source_url=prep.source_url,
                    title=prep.title,
                    duration_seconds=round(prep.duration_seconds, 3),
                    stt_backend=stt_backend,
                    frames_extracted=len(prep.frames),
                    screen_text_events=prep.screen_text_events,
                    whole_video_summary=analysis.whole_video_summary,
                    visual_overview=analysis.visual_overview,
                    full_transcript=full_transcript,
                    chunks=chunks,
                )
            )

        total_submitted = len(url_list) + len(upload_files)
        return BatchIngestionResponse(
            batch_id=batch_id,
            total_files=total_submitted,
            succeeded=len(results),
            failed=len(errors),
            used_gemini_batch_api=use_gemini_batch_api,
            results=results,
            errors=errors,
        )

    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


# --- Background Worker Callback for Async Job Queue ---

def _execute_async_job_worker(
    job_id: str,
    urls: list[str],
    max_workers: int = 4,
    max_frames_per_hour: int = 50,
    enable_ocr: bool = True,
    diarize: bool = False,
    include_words_in_chunks: bool = False,
    use_gemini_batch_api: bool = True,
):
    temp_dir = Path(tempfile.mkdtemp(prefix=f"async_job_{job_id}_"))
    try:
        update_job_progress(job_id, status="processing", stage="downloading", progress_percent=10)

        # 1. Downloads
        url_jobs = []
        for url in urls:
            vid_id = str(uuid.uuid4())
            vid_dir = temp_dir / vid_id
            vid_dir.mkdir(parents=True, exist_ok=True)
            url_jobs.append({"video_id": vid_id, "url": url, "video_dir": vid_dir})

        dl_map, dl_errs = downloader.download_urls_batch(url_jobs, max_workers)
        media_jobs = []
        for vid_id, dl in dl_map.items():
            vid_dir = dl.video_path.parent
            media_jobs.append(
                {
                    "video_id": vid_id,
                    "filename": dl.filename,
                    "video_path": dl.video_path,
                    "audio_path": vid_dir / "audio.wav",
                    "frames_dir": vid_dir / "frames",
                    "source_url": dl.source_url,
                    "title": dl.title,
                    "chapters": dl.chapters,
                }
            )

        if not media_jobs:
            update_job_progress(
                job_id,
                status="failed",
                stage="download",
                error=f"All downloads failed: {list(dl_errs.values())[:2]}",
            )
            return

        # 2. Extract Audio
        update_job_progress(job_id, stage="extracting_audio", progress_percent=25)
        audio_map, audio_errs = media.extract_audio_batch(media_jobs, max_workers)
        valid_jobs = [j for j in media_jobs if j["video_id"] in audio_map]
        durations_by_id = {vid_id: dur for vid_id, (dur, _) in audio_map.items()}
        stt_inputs = [(vid_id, wav_path) for vid_id, (_, wav_path) in audio_map.items()]
        stt_backend = stt.get_active_stt_backend()

        # 3. Parallel CV/OCR + STT
        update_job_progress(job_id, stage=f"cv_ocr_and_stt ({stt_backend})", progress_percent=45)
        cv_config = CVConfig(enable_ocr=enable_ocr, max_frames_per_hour=max_frames_per_hour)

        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=2) as pool:
            fut_cv = pool.submit(
                media.extract_visuals_batch, valid_jobs, durations_by_id, cv_config, max_workers
            )
            fut_stt = pool.submit(
                stt.transcribe_audio_batch, stt_inputs, diarize, max_workers
            )
            prepared_map, cv_errs = fut_cv.result()
            stt_map, stt_errs = fut_stt.result()

        # 4. Gemini Topic Analysis
        update_job_progress(job_id, stage="gemini_analysis", progress_percent=75)
        gemini_inputs = [
            (prepared_map[vid_id], stt_map[vid_id][1])
            for vid_id in stt_map
            if vid_id in prepared_map
        ]

        if use_gemini_batch_api:
            analysis_map, gemini_errs = gemini_service.segment_batch_gemini_api(
                job_id, gemini_inputs, temp_dir
            )
        else:
            analysis_map, gemini_errs = gemini_service.segment_batch_multithreaded(
                gemini_inputs, max_workers
            )

        # 5. Build Chunks & Index in Qdrant
        update_job_progress(job_id, stage="indexing_vectors", progress_percent=90)
        results = []
        for vid_id, analysis in analysis_map.items():
            prep = prepared_map[vid_id]
            full_transcript, words = stt_map[vid_id]
            chunks = chunker.build_topic_chunks(
                video_id=vid_id,
                filename=prep.filename,
                duration_seconds=prep.duration_seconds,
                words=words,
                analysis=analysis,
                include_words_in_chunks=include_words_in_chunks,
                screen_text_events=prep.screen_text_events,
                source_url=prep.source_url,
            )
            save_chunks(chunks)
            results.append(
                {
                    "video_id": vid_id,
                    "filename": prep.filename,
                    "title": prep.title,
                    "duration_seconds": round(prep.duration_seconds, 2),
                    "topics_count": len(analysis.topics),
                    "chunks_count": len(chunks),
                    "whole_video_summary": analysis.whole_video_summary,
                }
            )

        update_job_progress(
            job_id,
            status="completed",
            stage="done",
            progress_percent=100,
            completed_items=len(results),
            results={"succeeded": len(results), "failed": len(dl_errs), "videos": results},
        )
    except Exception as exc:
        update_job_progress(job_id, status="failed", stage="error", error=str(exc))
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


# =====================================================================
# SECTION 1: Synchronous Ingestion Endpoints
# =====================================================================

@app.post("/v1/process-video", response_model=VideoIngestionResponse, tags=["Synchronous Ingestion"])
async def process_video(
    url: Optional[str] = Form(default=None, description="YouTube URL or direct video URL."),
    file: Optional[UploadFile] = File(default=None, description="Optional local video file upload."),
    max_frames_per_hour: int = Form(default=50, ge=5, le=180),
    enable_ocr: bool = Form(default=True),
    diarize: bool = Form(default=False),
    include_words_in_chunks: bool = Form(default=False),
):
    """Synchronous single-video processing. Waits until complete and returns full chunks."""
    if not url and not file:
        raise HTTPException(status_code=400, detail="Provide either `url` or `file`.")

    video_id = str(uuid.uuid4())
    temp_dir = Path(tempfile.mkdtemp(prefix=f"vid_{video_id}_"))
    label = (url or (file.filename if file else "video"))[:60]

    try:
        audio_path = temp_dir / "audio.wav"
        frames_dir = temp_dir / "frames"
        cv_config = CVConfig(enable_ocr=enable_ocr, max_frames_per_hour=max_frames_per_hour)
        stt_backend = stt.get_active_stt_backend()

        with PipelineProgress(total_steps=4, job_label=label) as progress:
            if url:
                with progress.step("Downloading URL"):
                    dl = await asyncio.to_thread(
                        downloader.download_video_url, video_id, url, temp_dir
                    )
                    video_path = dl.video_path
                    filename = dl.filename
                    source_url = dl.source_url
                    title = dl.title
                    chapters = dl.chapters
                    progress.set_detail(filename[:40])
            else:
                assert file is not None
                with progress.step("Saving upload"):
                    filename = file.filename or "video.mp4"
                    suffix = Path(filename).suffix or ".mp4"
                    video_path = temp_dir / f"input{suffix}"
                    with open(video_path, "wb") as buffer:
                        shutil.copyfileobj(file.file, buffer)
                    source_url = None
                    title = Path(filename).stem
                    chapters = []

            with progress.step(f"Parallel CV/OCR + STT ({stt_backend})"):
                duration_seconds = await asyncio.to_thread(media.get_video_duration, video_path)
                await asyncio.to_thread(media.extract_audio_wav, video_path, audio_path)

                cv_task = asyncio.to_thread(
                    media.extract_smart_frames_and_ocr,
                    video_path,
                    frames_dir,
                    duration_seconds,
                    cv_config,
                )
                stt_task = asyncio.to_thread(stt.transcribe_audio, audio_path, diarize)
                cv_result, (full_transcript, words) = await asyncio.gather(cv_task, stt_task)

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
                progress.set_detail(
                    f"{len(words)} words | {len(prep.frames)} frames | {len(prep.screen_text_events)} OCR"
                )

            with progress.step("Gemini topic analysis"):
                analysis = await asyncio.to_thread(
                    gemini_service.segment_and_summarize_by_topic,
                    words,
                    prep.frames,
                    prep.duration_seconds,
                    prep.screen_text_events,
                    prep.title,
                    prep.chapters,
                )
                progress.set_detail(f"{len(analysis.topics)} topics")

            with progress.step("Building vector chunks"):
                chunks = chunker.build_topic_chunks(
                    video_id=video_id,
                    filename=prep.filename,
                    duration_seconds=prep.duration_seconds,
                    words=words,
                    analysis=analysis,
                    include_words_in_chunks=include_words_in_chunks,
                    screen_text_events=prep.screen_text_events,
                    source_url=prep.source_url,
                )
                # Auto-save to persistent Qdrant collection
                save_chunks(chunks)
                progress.set_detail(f"{len(chunks)} chunks saved to Qdrant")

        return VideoIngestionResponse(
            video_id=video_id,
            filename=prep.filename,
            source_url=prep.source_url,
            title=prep.title,
            duration_seconds=round(prep.duration_seconds, 3),
            stt_backend=stt_backend,
            frames_extracted=len(prep.frames),
            screen_text_events=prep.screen_text_events,
            whole_video_summary=analysis.whole_video_summary,
            visual_overview=analysis.visual_overview,
            full_transcript=full_transcript,
            chunks=chunks,
        )

    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Video processing failed: {exc}") from exc
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


@app.post("/v1/process-batch", response_model=BatchIngestionResponse, tags=["Synchronous Ingestion"])
async def process_batch(
    urls: Optional[list[str]] = Form(
        default=None,
        description="YouTube/direct video URLs (repeated fields, newline-separated, or JSON list).",
    ),
    files: Optional[list[UploadFile]] = File(default=None),
    max_workers: int = Form(default=4, ge=1, le=16),
    max_frames_per_hour: int = Form(default=50, ge=5, le=180),
    enable_ocr: bool = Form(default=True),
    diarize: bool = Form(default=False),
    include_words_in_chunks: bool = Form(default=False),
    use_gemini_batch_api: bool = Form(
        default=True,
        description="True = official Gemini Batch API (50% cheaper). False = fast multithreaded calls.",
    ),
):
    """Synchronous multipart form batch processing for uploaded files and URLs."""
    url_list = _parse_url_list(urls)
    upload_files = files or []
    if not url_list and not upload_files:
        raise HTTPException(status_code=400, detail="Provide at least one URL or file.")

    return await _run_batch_pipeline(
        url_list=url_list,
        upload_files=upload_files,
        max_workers=max_workers,
        max_frames_per_hour=max_frames_per_hour,
        enable_ocr=enable_ocr,
        diarize=diarize,
        include_words_in_chunks=include_words_in_chunks,
        use_gemini_batch_api=use_gemini_batch_api,
    )


@app.post("/v1/process-urls", response_model=BatchIngestionResponse, tags=["Synchronous Ingestion"])
async def process_urls(payload: ProcessBatchUrlsRequest):
    """Synchronous JSON endpoint for submitting a batch of video URLs."""
    return await _run_batch_pipeline(
        url_list=payload.urls,
        upload_files=[],
        max_workers=payload.max_workers,
        max_frames_per_hour=payload.max_frames_per_hour,
        enable_ocr=payload.enable_ocr,
        diarize=payload.diarize,
        include_words_in_chunks=payload.include_words_in_chunks,
        use_gemini_batch_api=payload.use_gemini_batch_api,
    )


# =====================================================================
# SECTION 2: Phase 2 Asynchronous Job Queue Endpoints
# =====================================================================

@app.post(
    "/v1/jobs/urls",
    status_code=status.HTTP_202_ACCEPTED,
    response_model=JobSubmitResponse,
    tags=["Async Job Queue"],
)
async def submit_urls_batch_job(payload: ProcessBatchUrlsRequest):
    """
    Submits a list of video URLs for asynchronous background processing.
    Responds immediately with HTTP 202 and a job_id (<20ms).
    """
    job_id = create_job(job_type="batch_urls", total_items=len(payload.urls))

    submit_background_task(
        _execute_async_job_worker,
        job_id=job_id,
        urls=payload.urls,
        max_workers=payload.max_workers,
        max_frames_per_hour=payload.max_frames_per_hour,
        enable_ocr=payload.enable_ocr,
        diarize=payload.diarize,
        include_words_in_chunks=payload.include_words_in_chunks,
        use_gemini_batch_api=payload.use_gemini_batch_api,
    )

    return JobSubmitResponse(
        job_id=job_id,
        status="queued",
        check_status_url=f"/v1/jobs/{job_id}",
        total_items=len(payload.urls),
    )


@app.get("/v1/jobs/{job_id}", tags=["Async Job Queue"])
async def get_job_status(job_id: str):
    """Poll real-time progress, stage ('downloading', 'stt_cv', 'gemini'), and results."""
    job = get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return job


@app.get("/v1/jobs", tags=["Async Job Queue"])
async def list_jobs(limit: int = Query(default=10, ge=1, le=50)):
    """List recent background jobs and their current statuses."""
    return list_recent_jobs(limit=limit)


# =====================================================================
# SECTION 3: Vector Search & RAG Endpoints
# =====================================================================

@app.post("/v1/search", response_model=list[SearchResultItem], tags=["Search & RAG"])
async def search_video_chunks(req: SearchQueryRequest):
    """Semantic vector search across all ingested video chunks in Qdrant."""
    hits = search_chunks(query=req.query, top_k=req.top_k, video_id=req.video_id)
    results = []
    for hit in hits:
        meta = hit.get("metadata", {})
        source_url = meta.get("source_url")
        start_ts = hit["start_time"]
        results.append(
            SearchResultItem(
                score=hit["score"],
                video_id=meta.get("video_id", ""),
                filename=meta.get("filename", ""),
                source_url=source_url,
                topic=hit["topic"],
                start_time=start_ts,
                end_time=hit["end_time"],
                timestamp_url=_format_timestamp_url(source_url, start_ts),
                summary=hit["summary"],
                visual_context=hit.get("visual_context", ""),
                transcript=hit["transcript"],
            )
        )
    return results


@app.post("/v1/ask", response_model=AskQuestionResponse, tags=["Search & RAG"])
async def ask_question_rag(req: AskQuestionRequest):
    """
    RAG Endpoint: Retrieves top relevant video chunks and uses Gemini to synthesize
    a direct answer with cited timestamps and topics.
    """
    hits = search_chunks(query=req.question, top_k=req.top_k, video_id=req.video_id)
    if not hits:
        return AskQuestionResponse(
            question=req.question,
            answer="No relevant video content was found to answer this question.",
            sources=[],
        )

    sources = []
    context_blocks = []
    for hit in hits:
        meta = hit.get("metadata", {})
        source_url = meta.get("source_url")
        start_ts = hit["start_time"]
        mins, secs = divmod(int(start_ts), 60)
        time_label = f"{mins:02d}:{secs:02d} ({start_ts:.1f}s)"

        context_blocks.append(
            f"--- Video: {meta.get('filename')} | Timestamp: {time_label} | Topic: {hit['topic']} ---\n"
            f"Visual Context: {hit.get('visual_context', '')}\n"
            f"Transcript: {hit['transcript']}\n"
        )
        sources.append(
            SearchResultItem(
                score=hit["score"],
                video_id=meta.get("video_id", ""),
                filename=meta.get("filename", ""),
                source_url=source_url,
                topic=hit["topic"],
                start_time=start_ts,
                end_time=hit["end_time"],
                timestamp_url=_format_timestamp_url(source_url, start_ts),
                summary=hit["summary"],
                visual_context=hit.get("visual_context", ""),
                transcript=hit["transcript"],
            )
        )

    prompt = (
        "You are an AI video intelligence assistant. Answer the user's question accurately using ONLY the provided video excerpts.\n"
        "Always cite the exact timestamp and topic name when stating facts.\n\n"
        f"QUESTION: {req.question}\n\n"
        f"EXCERPTS:\n" + "\n".join(context_blocks) + "\n\n"
        "ANSWER:"
    )

    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    model_name = os.getenv("GEMINI_MODEL", "gemini-2.5-flash-lite")
    resp = client.models.generate_content(model=model_name, contents=prompt)
    answer_text = resp.text or "Unable to synthesize an answer."

    return AskQuestionResponse(
        question=req.question,
        answer=answer_text.strip(),
        sources=sources,
    )