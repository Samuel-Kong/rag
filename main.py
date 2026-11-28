import asyncio
import shutil
import tempfile
import uuid
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile

from schemas import BatchFailedItem, BatchIngestionResponse, VideoIngestionResponse
from services import chunker, gemini_service, media, stt
from services.progress import PipelineProgress

load_dotenv()

OUTPUTS_DIR = Path("outputs")
OUTPUTS_DIR.mkdir(exist_ok=True)

app = FastAPI(
    title="Video Topic-RAG Ingestion API",
    version="3.0.0",
)


@app.post("/v1/process-video", response_model=VideoIngestionResponse)
async def process_video(
    file: UploadFile = File(...),
    frame_interval_seconds: float = Form(..., gt=0.5),
    diarize: bool = Form(default=True),
    include_words_in_chunks: bool = Form(default=False),
    save_output_json: bool = Form(default=False),
):
    video_id = str(uuid.uuid4())
    filename = file.filename or "video.mp4"
    temp_dir = Path(tempfile.mkdtemp(prefix=f"vid_{video_id}_"))

    try:
        suffix = Path(filename).suffix or ".mp4"
        video_path = temp_dir / f"input{suffix}"
        audio_path = temp_dir / "audio.mp3"
        frames_dir = temp_dir / "frames"

        with PipelineProgress(total_steps=5, job_label=filename) as progress:
            with progress.step("Saving upload"):
                with open(video_path, "wb") as buffer:
                    shutil.copyfileobj(file.file, buffer)

            with progress.step(f"FFmpeg audio & frames (every {frame_interval_seconds}s)"):
                duration_seconds = await asyncio.to_thread(media.get_video_duration, video_path)
                frames = await asyncio.to_thread(
                    media.extract_audio_and_frames,
                    video_path,
                    audio_path,
                    frames_dir,
                    frame_interval_seconds,
                )
                progress.set_detail(f"{duration_seconds:.1f}s | {len(frames)} frames")

            with progress.step("ElevenLabs STT"):
                full_transcript, words = await asyncio.to_thread(
                    stt.transcribe_audio, audio_path, diarize
                )
                progress.set_detail(f"{len(words)} words")

            with progress.step("Gemini topic analysis"):
                analysis = await asyncio.to_thread(
                    gemini_service.segment_and_summarize_by_topic,
                    words,
                    frames,
                    duration_seconds,
                )
                progress.set_detail(f"{len(analysis.topics)} topics")

            with progress.step("Building vector chunks"):
                chunks = chunker.build_topic_chunks(
                    video_id=video_id,
                    filename=filename,
                    duration_seconds=duration_seconds,
                    words=words,
                    analysis=analysis,
                    include_words_in_chunks=include_words_in_chunks,
                )
                progress.set_detail(f"{len(chunks)} chunks ready")

        response = VideoIngestionResponse(
            video_id=video_id,
            filename=filename,
            duration_seconds=round(duration_seconds, 3),
            frame_interval_seconds=frame_interval_seconds,
            frames_extracted=len(frames),
            whole_video_summary=analysis.whole_video_summary,
            visual_overview=analysis.visual_overview,
            full_transcript=full_transcript,
            chunks=chunks,
        )

        if save_output_json:
            out_path = OUTPUTS_DIR / f"{Path(filename).stem}_{video_id[:8]}.json"
            out_path.write_text(response.model_dump_json(indent=2), encoding="utf-8")

        return response

    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Video processing failed: {exc}") from exc
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


@app.post("/v1/process-batch", response_model=BatchIngestionResponse)
async def process_batch(
    files: list[UploadFile] = File(...),
    frame_interval_seconds: float = Form(..., gt=0.5),
    max_workers: int = Form(default=4, ge=1, le=16),
    diarize: bool = Form(default=True),
    include_words_in_chunks: bool = Form(default=False),
    use_gemini_batch_api: bool = Form(
        default=True,
        description="True = official Gemini Batch API (50% cheaper, async queue). False = fast multithreaded calls.",
    ),
    save_output_json: bool = Form(default=True),
):
    """Multithreaded batch video ingestion: FFmpeg -> ElevenLabs STT -> Gemini Batch -> Vector Chunks."""
    batch_id = str(uuid.uuid4())[:8]
    temp_dir = Path(tempfile.mkdtemp(prefix=f"batch_{batch_id}_"))
    errors: list[BatchFailedItem] = []

    try:
        # 0. Save uploaded files to isolated per-video subfolders
        jobs: list[dict] = []
        filename_by_id: dict[str, str] = {}

        for upload in files:
            vid_id = str(uuid.uuid4())
            fname = upload.filename or f"{vid_id}.mp4"
            filename_by_id[vid_id] = fname
            vid_dir = temp_dir / vid_id
            vid_dir.mkdir(parents=True, exist_ok=True)
            suffix = Path(fname).suffix or ".mp4"
            video_path = vid_dir / f"input{suffix}"

            with open(video_path, "wb") as buf:
                shutil.copyfileobj(upload.file, buf)

            jobs.append(
                {
                    "video_id": vid_id,
                    "filename": fname,
                    "video_path": video_path,
                    "audio_path": vid_dir / "audio.mp3",
                    "frames_dir": vid_dir / "frames",
                }
            )

        # 1. Multithreaded FFmpeg extraction
        prepared_map, ffmpeg_errs = await asyncio.to_thread(
            media.extract_audio_and_frames_batch,
            jobs,
            frame_interval_seconds,
            max_workers,
        )
        for vid_id, err in ffmpeg_errs.items():
            errors.append(BatchFailedItem(video_id=vid_id, filename=filename_by_id[vid_id], stage="ffmpeg", error=err))

        # 2. Multithreaded ElevenLabs STT batch
        stt_map, stt_errs = await asyncio.to_thread(
            stt.transcribe_audio_batch,
            list(prepared_map.values()),
            diarize,
            max_workers,
        )
        for vid_id, err in stt_errs.items():
            errors.append(BatchFailedItem(video_id=vid_id, filename=filename_by_id[vid_id], stage="elevenlabs_stt", error=err))

        # 3. Gemini batch (official Batch API or fast multithreaded)
        gemini_inputs = [
            (prepared_map[vid_id], stt_map[vid_id][1])
            for vid_id in stt_map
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
            errors.append(BatchFailedItem(video_id=vid_id, filename=filename_by_id.get(vid_id, "unknown"), stage="gemini", error=err))

        # 4. Build vector chunks for every succeeded video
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
            )
            results.append(
                VideoIngestionResponse(
                    video_id=vid_id,
                    filename=prep.filename,
                    duration_seconds=round(prep.duration_seconds, 3),
                    frame_interval_seconds=frame_interval_seconds,
                    frames_extracted=len(prep.frames),
                    whole_video_summary=analysis.whole_video_summary,
                    visual_overview=analysis.visual_overview,
                    full_transcript=full_transcript,
                    chunks=chunks,
                )
            )

        saved_path_str = None
        response = BatchIngestionResponse(
            batch_id=batch_id,
            total_files=len(files),
            succeeded=len(results),
            failed=len(errors),
            used_gemini_batch_api=use_gemini_batch_api,
            results=results,
            errors=errors,
        )

        if save_output_json:
            out_path = OUTPUTS_DIR / f"batch_{batch_id}.json"
            out_path.write_text(response.model_dump_json(indent=2), encoding="utf-8")
            response.saved_json_path = str(out_path.resolve())

        return response

    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)