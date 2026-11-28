import os
import threading
import wave
from pathlib import Path
from typing import Any

import httpx
import numpy as np
from tqdm import tqdm

from schemas import WordTimestamp
from services.media import PreparedMedia, extract_audio_mp3
from services.progress import _progress_enabled, run_threaded_batch

_model_lock = threading.Lock()
_parakeet_model: Any = None
_whisper_model: Any = None
_gpu_infer_lock = threading.Lock()


def get_active_stt_backend() -> str:
    return os.getenv("STT_BACKEND", "parakeet_onnx").strip().lower()


def _preload_ort_gpu_dlls() -> None:
    """Load pip-installed nvidia-cuda/cudnn DLLs on Windows if available."""
    try:
        import onnxruntime as ort

        preload = getattr(ort, "preload_dlls", None)
        if callable(preload):
            preload()
    except Exception:
        pass


def _load_wav_16k_float32(wav_path: Path) -> tuple[np.ndarray, int]:
    """Read 16kHz mono PCM16 WAV cleanly with stdlib wave + numpy."""
    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())

    if sampwidth != 2:
        raise ValueError(f"Expected 16-bit PCM WAV, got sampwidth={sampwidth}")

    audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1)
    return audio, sr


def _split_audio_on_pauses(
    audio: np.ndarray,
    sample_rate: int,
    target_chunk_s: float = 35.0,
    max_chunk_s: float = 48.0,
    min_chunk_s: float = 15.0,
    silence_rms_threshold: float = 0.005,
) -> list[tuple[float, np.ndarray]]:
    """Split long audio into 15-48s chunks at the quietest pause window."""
    n = len(audio)
    if n == 0:
        return []

    win_samples = max(1, int(0.2 * sample_rate))
    chunks: list[tuple[float, np.ndarray]] = []
    cursor = 0

    while cursor < n:
        remaining = n - cursor
        max_end = min(n, cursor + int(max_chunk_s * sample_rate))

        if remaining <= int(max_chunk_s * sample_rate):
            seg = audio[cursor:n]
            if float(np.sqrt(np.mean(seg * seg))) >= silence_rms_threshold:
                chunks.append((cursor / sample_rate, seg))
            break

        search_lo = cursor + int(min_chunk_s * sample_rate)
        search_hi = max_end
        target_pos = cursor + int(target_chunk_s * sample_rate)

        best_split = target_pos
        best_score = float("inf")
        step = win_samples // 2

        for pos in range(search_lo, search_hi - win_samples, step):
            window = audio[pos : pos + win_samples]
            rms = float(np.sqrt(np.mean(window * window)))
            dist_penalty = abs(pos - target_pos) / (max_chunk_s * sample_rate) * 0.003
            score = rms + dist_penalty
            if score < best_score:
                best_score = score
                best_split = pos + win_samples // 2

        seg = audio[cursor:best_split]
        if float(np.sqrt(np.mean(seg * seg))) >= silence_rms_threshold:
            chunks.append((cursor / sample_rate, seg))
        cursor = best_split

    return chunks


def _tokens_to_word_timestamps(
    text: str,
    tokens: list[str] | None,
    timestamps: list[float] | None,
    offset_sec: float,
    chunk_duration_sec: float,
) -> list[WordTimestamp]:
    chunk_end = offset_sec + chunk_duration_sec

    if not tokens or not timestamps or len(tokens) != len(timestamps):
        raw_words = text.strip().split()
        if not raw_words:
            return []
        step = chunk_duration_sec / len(raw_words)
        return [
            WordTimestamp(
                word=w,
                start=round(offset_sec + i * step, 3),
                end=round(offset_sec + (i + 1) * step, 3),
            )
            for i, w in enumerate(raw_words)
        ]

    merged: list[tuple[str, float]] = []
    curr_word = ""
    curr_start: float | None = None
    force_new_word = True

    for tok, ts in zip(tokens, timestamps):
        if not tok or tok == "<unk>":
            continue
        if tok in (" ", "▁"):
            force_new_word = True
            continue

        starts_word = force_new_word or tok.startswith((" ", "▁"))
        piece = tok.replace("<unk>", "").lstrip(" ▁")
        if not piece:
            force_new_word = True
            continue
        if tok in (" ", "▁"):
            force_new_word = True
            continue

        starts_word = force_new_word or tok.startswith((" ", "▁"))
        piece = tok.lstrip(" ▁")
        if not piece:
            force_new_word = True
            continue

        abs_ts = offset_sec + float(ts)
        if starts_word or not curr_word:
            if curr_word and curr_start is not None:
                merged.append((curr_word, curr_start))
            curr_word = piece
            curr_start = abs_ts
            force_new_word = False
        else:
            curr_word += piece

    if curr_word and curr_start is not None:
        merged.append((curr_word, curr_start))

    words: list[WordTimestamp] = []
    for i, (w, start_ts) in enumerate(merged):
        if i + 1 < len(merged):
            next_start = merged[i + 1][1]
            end_ts = min(chunk_end, max(start_ts + 0.05, min(next_start, start_ts + 1.5)))
        else:
            end_ts = min(chunk_end, start_ts + 0.4)
        words.append(
            WordTimestamp(
                word=w,
                start=round(start_ts, 3),
                end=round(max(start_ts, end_ts), 3),
            )
        )
    return words


def _get_parakeet_model():
    global _parakeet_model
    if _parakeet_model is not None:
        return _parakeet_model

    with _model_lock:
        if _parakeet_model is not None:
            return _parakeet_model

        _preload_ort_gpu_dlls()
        import onnx_asr
        import onnxruntime as ort

        model_name = os.getenv("PARAKEET_MODEL", "nemo-parakeet-tdt-0.6b-v2")
        device = os.getenv("STT_DEVICE", "auto").strip().lower()
        avail = ort.get_available_providers()

        if device == "cuda" or (device == "auto" and "CUDAExecutionProvider" in avail):
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
            is_gpu = True
        elif device == "dml" or (device == "auto" and "DmlExecutionProvider" in avail):
            providers = ["DmlExecutionProvider", "CPUExecutionProvider"]
            is_gpu = True
        else:
            providers = ["CPUExecutionProvider"]
            is_gpu = False

        quant_env = os.getenv("PARAKEET_QUANTIZATION", "auto").strip().lower()
        if quant_env == "auto":
            quantization = None if is_gpu else "int8"
        elif quant_env in ("none", "fp32", ""):
            quantization = None
        else:
            quantization = quant_env

        print(f"  [STT] Loading {model_name} | provider={providers[0]} | quantization={quantization or 'fp32'}")
        base_model = onnx_asr.load_model(
            model_name,
            quantization=quantization,
            providers=providers,
        )
        _parakeet_model = (base_model.with_timestamps(), is_gpu)
        return _parakeet_model


def _transcribe_parakeet_onnx(audio_path: Path) -> tuple[str, list[WordTimestamp]]:
    model, is_gpu = _get_parakeet_model()
    audio, sr = _load_wav_16k_float32(audio_path)
    chunks = _split_audio_on_pauses(audio, sr)
    if not chunks:
        return "", []

    default_bs = 8 if is_gpu else 1
    batch_size = max(1, int(os.getenv("PARAKEET_BATCH_SIZE", str(default_bs))))

    all_words: list[WordTimestamp] = []
    text_parts: list[str] = []

    pbar = tqdm(
        total=len(chunks),
        desc=f"  [STT {'GPU' if is_gpu else 'CPU'} bs={batch_size}]",
        unit="chunk",
        dynamic_ncols=True,
        leave=False,
        disable=not _progress_enabled(),
    )
    try:
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i : i + batch_size]
            segs = [seg for _, seg in batch]

            try:
                if is_gpu:
                    with _gpu_infer_lock:
                        raw_results = model.recognize(segs if len(segs) > 1 else segs[0], sample_rate=sr)
                else:
                    raw_results = model.recognize(segs if len(segs) > 1 else segs[0], sample_rate=sr)

                results = list(raw_results) if isinstance(raw_results, (list, tuple)) else [raw_results]
                if len(results) != len(batch):
                    raise RuntimeError("Batch size mismatch; falling back to single-chunk inference.")
            except Exception:
                results = []
                for seg in segs:
                    if is_gpu:
                        with _gpu_infer_lock:
                            r = model.recognize(seg, sample_rate=sr)
                    else:
                        r = model.recognize(seg, sample_rate=sr)
                    results.append(r[0] if isinstance(r, list) else r)

            for (offset_sec, seg), res in zip(batch, results):
                if res is None:
                    continue
                chunk_text = (getattr(res, "text", "") or "").replace("<unk>", "")
                if not chunk_text.strip():
                    continue
                text_parts.append(chunk_text.strip())
                all_words.extend(
                    _tokens_to_word_timestamps(
                        text=chunk_text,
                        tokens=getattr(res, "tokens", None),
                        timestamps=getattr(res, "timestamps", None),
                        offset_sec=offset_sec,
                        chunk_duration_sec=len(seg) / sr,
                    )
                )

            pbar.update(len(batch))
    finally:
        pbar.close()

    full_text = " ".join(text_parts).strip() or " ".join(w.word for w in all_words)
    return full_text, all_words


def _transcribe_faster_whisper(audio_path: Path) -> tuple[str, list[WordTimestamp]]:
    """Future-ready multilingual backend (requires `faster-whisper`)."""
    global _whisper_model
    with _model_lock:
        if _whisper_model is None:
            from faster_whisper import WhisperModel

            model_size = os.getenv("WHISPER_MODEL", "large-v3-turbo")
            device = os.getenv("STT_DEVICE", "auto")
            compute_type = os.getenv("WHISPER_COMPUTE_TYPE", "int8" if device == "cpu" else "float16")
            _whisper_model = WhisperModel(model_size, device=device, compute_type=compute_type)

    language = os.getenv("STT_LANGUAGE") or None
    segments, _ = _whisper_model.transcribe(
        str(audio_path),
        language=language,
        vad_filter=True,
        word_timestamps=True,
    )

    words: list[WordTimestamp] = []
    text_parts: list[str] = []
    for seg in segments:
        text_parts.append(seg.text.strip())
        for w in seg.words or []:
            token = w.word.strip()
            if not token:
                continue
            words.append(
                WordTimestamp(
                    word=token,
                    start=round(float(w.start), 3),
                    end=round(float(w.end), 3),
                )
            )
    return " ".join(text_parts).strip(), words


def _transcribe_serverless_http(audio_path: Path, diarize: bool = False) -> tuple[str, list[WordTimestamp]]:
    endpoint = os.environ["STT_SERVERLESS_URL"]
    api_key = os.getenv("STT_SERVERLESS_API_KEY", "")
    timeout = float(os.getenv("STT_SERVERLESS_TIMEOUT", "600"))

    upload_path = audio_path
    temp_mp3: Path | None = None
    if audio_path.suffix.lower() == ".wav":
        temp_mp3 = audio_path.with_suffix(".upload.mp3")
        extract_audio_mp3(audio_path, temp_mp3)
        upload_path = temp_mp3

    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    try:
        with open(upload_path, "rb") as f:
            resp = httpx.post(
                endpoint,
                headers=headers,
                files={"file": (upload_path.name, f, "audio/mpeg")},
                data={"diarize": str(diarize).lower()},
                timeout=timeout,
            )
        resp.raise_for_status()
        payload = resp.json()
        words = [WordTimestamp(**w) for w in payload.get("words", [])]
        full_text = (payload.get("text") or " ".join(w.word for w in words)).strip()
        return full_text, words
    finally:
        if temp_mp3 and temp_mp3.exists():
            temp_mp3.unlink(missing_ok=True)


def _transcribe_elevenlabs(audio_path: Path, diarize: bool = True) -> tuple[str, list[WordTimestamp]]:
    from elevenlabs.client import ElevenLabs

    client = ElevenLabs(api_key=os.environ["ELEVENLABS_API_KEY"])
    upload_path = audio_path
    temp_mp3: Path | None = None
    if audio_path.suffix.lower() == ".wav":
        temp_mp3 = audio_path.with_suffix(".elevenlabs.mp3")
        extract_audio_mp3(audio_path, temp_mp3)
        upload_path = temp_mp3

    try:
        with open(upload_path, "rb") as audio_file:
            result = client.speech_to_text.convert(
                file=audio_file,
                model_id="scribe_v1",
                timestamps_granularity="word",
                diarize=diarize,
            )
    finally:
        if temp_mp3 and temp_mp3.exists():
            temp_mp3.unlink(missing_ok=True)

    words: list[WordTimestamp] = []
    for item in getattr(result, "words", []) or []:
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


def transcribe_audio(audio_path: Path, diarize: bool = False) -> tuple[str, list[WordTimestamp]]:
    backend = get_active_stt_backend()
    if backend == "parakeet_onnx":
        return _transcribe_parakeet_onnx(audio_path)
    if backend == "faster_whisper":
        return _transcribe_faster_whisper(audio_path)
    if backend == "serverless_http":
        return _transcribe_serverless_http(audio_path, diarize=diarize)
    if backend == "elevenlabs":
        return _transcribe_elevenlabs(audio_path, diarize=diarize)
    raise ValueError(f"Unsupported STT_BACKEND: {backend!r}")


def transcribe_audio_batch(
    items: list[PreparedMedia] | list[tuple[str, Path]],
    diarize: bool = False,
    max_workers: int = 4,
) -> tuple[dict[str, tuple[str, list[WordTimestamp]]], dict[str, str]]:
    """
    Run configured STT concurrently across extracted audio files.
    Accepts either `list[PreparedMedia]` or `list[tuple[video_id, audio_path]]`.
    """
    backend = get_active_stt_backend()
    effective_workers = min(max_workers, 2) if backend in ("parakeet_onnx", "faster_whisper") else max_workers

    normalized: list[tuple[str, Path]] = [
        (item.video_id, item.audio_path) if isinstance(item, PreparedMedia) else item
        for item in items
    ]

    def _worker(pair: tuple[str, Path]) -> tuple[str, list[WordTimestamp]]:
        _, audio_path = pair
        return transcribe_audio(audio_path, diarize=diarize)

    return run_threaded_batch(
        items=normalized,
        worker_fn=_worker,
        key_fn=lambda pair: pair[0],
        desc=f"[Batch] STT ({backend})",
        max_workers=effective_workers,
    )