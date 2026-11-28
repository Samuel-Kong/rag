import logging
import os
import re
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

import av
import cv2
import numpy as np
from rapidfuzz import fuzz
from tqdm import tqdm

from schemas import ScreenTextEvent
from services.progress import _progress_enabled

_ocr_thread_local = threading.local()
_CLOCK_ONLY_RE = re.compile(r"^[\d:\.\-\s/]+$")


@dataclass
class CVConfig:
    """Tuning knobs for the sermon/presentation smart CV funnel."""
    min_sample_interval: float = 3.0        # Throttle I-frame sampling (seconds)
    fallback_sample_interval: float = 3.0   # Used if I-frames are unusually sparse
    sparse_keyframe_max_gap: float = 15.0   # Trigger fallback if gap > 15s
    ocr_max_width: int = 640                # Crisp & fast for slides/lower-thirds
    output_max_width: int = 640             # Compact JPEG width sent to Gemini
    jpeg_quality: int = 78

    # Pass 1: Blurred two-zone cheap change gate
    full_diff_threshold: float = 0.065      # 6.5% blurred pixel intensity shift
    bottom_diff_threshold: float = 0.055    # 5.5% shift in bottom 30% (lower-thirds)
    dhash_threshold: int = 12               # Out of 64 bits
    heartbeat_ocr_interval: float = 90.0    # Gentle safety check

    # Pass 2: Parallel / GPU OCR settings & worst-case cap
    enable_ocr: bool = True
    ocr_workers: int = 0                    # 0 = auto (1 on GPU, up to 4 on CPU)
    max_ocr_checks_per_hour: int = 160      # Strictly bounds runtime even on worship/B-roll
    ocr_min_confidence: float = 0.72        # Filters blurry background / t-shirt logos
    ocr_min_alnum_chars: int = 5
    ocr_merge_similarity: float = 82.0      # rapidfuzz token_set_ratio threshold

    # Pass 3: Template-set dedup (kills multi-cam sermon spam)
    template_appearance_sim: float = 0.87   # Cosine sim on top-75% BGR appearance
    template_structure_sim: float = 0.78    # Cosine sim on top-75% Sobel edges
    max_anchor_gap_seconds: float = 180.0   # Periodic anchor frame if quiet for 3 min
    max_frames_per_hour: int = 50           # Gemini token budget guard
    min_frame_budget: int = 12
    hard_max_frames: int = 120


@dataclass
class _OCRCandidate:
    timestamp: float
    jpeg_bytes: bytes
    bottom_strip_only: bool
    is_novel_visual: bool
    anchor_due: bool


@dataclass
class _CandidateKeyframe:
    timestamp: float
    jpeg_bytes: bytes
    is_slide_or_graphic: bool
    reason: str


@dataclass
class CVExtractionResult:
    frame_paths: list[tuple[float, Path]] = field(default_factory=list)
    screen_text_events: list[ScreenTextEvent] = field(default_factory=list)
    frames_decoded: int = 0
    frames_ocr_checked: int = 0
    used_keyframe_fast_path: bool = True


def _silence_rapidocr_logs() -> None:
    for logger_name in ("RapidOCR", "rapidocr", "rapidocr_onnxruntime"):
        logging.getLogger(logger_name).setLevel(logging.ERROR)


def _ocr_should_use_cuda() -> bool:
    device = os.getenv("CV_OCR_DEVICE", "auto").strip().lower()
    if device == "cpu":
        return False
    try:
        import onnxruntime as ort

        preload = getattr(ort, "preload_dlls", None)
        if callable(preload):
            preload()
        avail = ort.get_available_providers()
        return device == "cuda" or "CUDAExecutionProvider" in avail
    except Exception:
        return False


def _get_ocr_engine():
    """Thread-local RapidOCR using default installed models with CUDA (when available) & cls disabled."""
    engine = getattr(_ocr_thread_local, "ocr", None)
    if engine is None:
        _silence_rapidocr_logs()
        use_cuda = _ocr_should_use_cuda()
        try:
            from rapidocr import RapidOCR

            base_params = {
                "Global.use_cls": False,
                "Global.log_level": "error",
                "Det.limit_side_len": 640,
            }
            if use_cuda:
                base_params["EngineConfig.onnxruntime.use_cuda"] = True
            else:
                base_params["EngineConfig.onnxruntime.intra_op_num_threads"] = 2
                base_params["EngineConfig.onnxruntime.inter_op_num_threads"] = 1

            try:
                engine = RapidOCR(params=base_params)
            except Exception:
                engine = RapidOCR()
        except ImportError:
            from rapidocr_onnxruntime import RapidOCR

            engine = RapidOCR(use_cls=False, det_use_cuda=use_cuda, rec_use_cuda=use_cuda)

        _silence_rapidocr_logs()
        _ocr_thread_local.ocr = engine
    return engine


def _parse_ocr_output(raw_output) -> list[tuple[list, str, float]]:
    if raw_output is None:
        return []

    if hasattr(raw_output, "boxes") and hasattr(raw_output, "txts"):
        boxes = raw_output.boxes
        txts = raw_output.txts
        scores = getattr(raw_output, "scores", None)
        if boxes is None or txts is None:
            return []
        if scores is None:
            scores = [1.0] * len(txts)
        return [(box, str(txt), float(score)) for box, txt, score in zip(boxes, txts, scores)]

    if isinstance(raw_output, tuple):
        items = raw_output[0]
        if not items:
            return []
        return [(item[0], str(item[1]), float(item[2])) for item in items if len(item) >= 3]

    return []


def _resize_max_width(img: np.ndarray, max_width: int) -> np.ndarray:
    h, w = img.shape[:2]
    if w <= max_width:
        return img
    scale = max_width / float(w)
    new_h = max(2, int(round(h * scale)) & ~1)
    return cv2.resize(img, (max_width, new_h), interpolation=cv2.INTER_AREA)


def _encode_jpeg(img_bgr: np.ndarray, max_width: int, quality: int) -> bytes:
    resized = _resize_max_width(img_bgr, max_width)
    ok, buf = cv2.imencode(".jpg", resized, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError("Failed to JPEG-encode extracted keyframe.")
    return buf.tobytes()


def _decode_jpeg(jpeg_bytes: bytes) -> np.ndarray:
    arr = np.frombuffer(jpeg_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError("Failed to decode cached candidate JPEG.")
    return img


def _compute_dhash(gray_img: np.ndarray) -> np.ndarray:
    resized = cv2.resize(gray_img, (9, 8), interpolation=cv2.INTER_AREA)
    return (resized[:, 1:] > resized[:, :-1]).flatten()


def _is_nearly_blank_frame(small_gray: np.ndarray) -> bool:
    return float(np.std(small_gray)) < 8.0


def _compute_template_vectors(img_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Appearance + structural vectors on the TOP 75% (ignores lower-third banners)."""
    h = img_bgr.shape[0]
    top_crop = img_bgr[: max(1, int(h * 0.75)), :]

    small_bgr = cv2.resize(top_crop, (24, 14), interpolation=cv2.INTER_AREA).astype(np.float32)
    app_vec = small_bgr.flatten()
    app_vec /= float(np.linalg.norm(app_vec)) + 1e-6

    gray = cv2.cvtColor(cv2.resize(top_crop, (64, 36), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    edge_small = cv2.resize(mag, (24, 14), interpolation=cv2.INTER_AREA).flatten()
    edge_vec = edge_small / (float(np.linalg.norm(edge_small)) + 1e-6)

    return app_vec, edge_vec


def _matches_seen_template(
    app_vec: np.ndarray,
    edge_vec: np.ndarray,
    templates: list[tuple[np.ndarray, np.ndarray]],
    cfg: CVConfig,
) -> bool:
    for prev_app, prev_edge in templates:
        if (
            float(np.dot(app_vec, prev_app)) >= cfg.template_appearance_sim
            and float(np.dot(edge_vec, prev_edge)) >= cfg.template_structure_sim
        ):
            return True
    return False


def _clean_ocr_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _alnum_len(text: str) -> int:
    return len(re.sub(r"[^A-Za-z0-9]+", "", text))


def _is_noisy_ocr_text(text: str) -> bool:
    """Filter out bare countdown clocks (e.g. '00:16') and tiny 1-word t-shirt logos ('Kodak')."""
    if not text:
        return True
    if _CLOCK_ONLY_RE.match(text):
        return True
    words = [w for w in re.split(r"\s+", text) if _alnum_len(w) >= 2]
    if len(words) == 1 and _alnum_len(words[0]) < 8:
        return True
    return _alnum_len(text) < 5


def _run_ocr_on_jpeg(
    jpeg_bytes: bytes,
    cfg: CVConfig,
    bottom_strip_only: bool = False,
) -> tuple[str, str]:
    img_bgr = _decode_jpeg(jpeg_bytes)
    ocr_img = _resize_max_width(img_bgr, cfg.ocr_max_width)
    if bottom_strip_only:
        h = ocr_img.shape[0]
        ocr_img = ocr_img[int(h * 0.68) :, :]

    img_h = ocr_img.shape[0]
    engine = _get_ocr_engine()
    try:
        raw_out = engine(ocr_img, use_cls=False)
    except TypeError:
        raw_out = engine(ocr_img)

    entries = _parse_ocr_output(raw_out)
    if not entries:
        return "", ""

    all_items: list[tuple[float, float, str]] = []
    upper_items: list[tuple[float, float, str]] = []

    for box, raw_text, score in entries:
        if score < cfg.ocr_min_confidence:
            continue
        cleaned = _clean_ocr_text(raw_text)
        if not cleaned or _alnum_len(cleaned) < 2:
            continue

        ys = [float(pt[1]) for pt in box]
        xs = [float(pt[0]) for pt in box]
        y_center = sum(ys) / len(ys)
        x_left = min(xs)

        all_items.append((y_center, x_left, cleaned))
        if not bottom_strip_only and y_center < img_h * 0.72:
            upper_items.append((y_center, x_left, cleaned))

    all_items.sort(key=lambda t: (round(t[0] / 20.0), t[1]))
    upper_items.sort(key=lambda t: (round(t[0] / 20.0), t[1]))

    full_text = _clean_ocr_text(" ".join(t[2] for t in all_items))
    upper_text = _clean_ocr_text(" ".join(t[2] for t in upper_items))

    if _is_noisy_ocr_text(full_text):
        full_text = ""
    if _is_noisy_ocr_text(upper_text):
        upper_text = ""

    return full_text, upper_text


def _iter_video_frames(
    video_path: Path,
    min_interval: float,
    keyframes_only: bool,
) -> Iterator[tuple[float, np.ndarray]]:
    with av.open(str(video_path)) as container:
        if not container.streams.video:
            return
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        if keyframes_only:
            stream.codec_context.skip_frame = "NONKEY"

        time_base = float(stream.time_base) if stream.time_base else 1.0 / 30.0
        last_yielded_ts = -1e9

        for frame in container.decode(stream):
            if frame.pts is None:
                continue
            ts = round(frame.pts * time_base, 2)
            if ts < 0 or (ts - last_yielded_ts < min_interval):
                continue
            last_yielded_ts = ts
            yield ts, frame.to_ndarray(format="bgr24")


def _probe_keyframe_coverage(video_path: Path, duration_seconds: float, cfg: CVConfig) -> bool:
    if duration_seconds <= 15.0:
        return False
    try:
        key_times: list[float] = []
        with av.open(str(video_path)) as container:
            if not container.streams.video:
                return False
            stream = container.streams.video[0]
            time_base = float(stream.time_base) if stream.time_base else 1.0 / 30.0
            for packet in container.demux(stream):
                if packet.is_keyframe and packet.pts is not None:
                    key_times.append(packet.pts * time_base)

        if len(key_times) < 2:
            return False

        key_times.sort()
        max_gap = max(b - a for a, b in zip(key_times, key_times[1:]))
        tail_gap = max(0.0, duration_seconds - key_times[-1])
        return max(max_gap, tail_gap) <= cfg.sparse_keyframe_max_gap
    except Exception:
        return False


def _enforce_frame_budget(
    candidates: list[_CandidateKeyframe],
    duration_seconds: float,
    cfg: CVConfig,
) -> list[_CandidateKeyframe]:
    hours = max(duration_seconds / 3600.0, 0.1)
    budget = min(cfg.hard_max_frames, max(cfg.min_frame_budget, int(round(hours * cfg.max_frames_per_hour))))
    if len(candidates) <= budget:
        return candidates

    slides = [c for c in candidates if c.is_slide_or_graphic]
    others = [c for c in candidates if not c.is_slide_or_graphic]

    if len(slides) >= budget:
        idxs = np.linspace(0, len(slides) - 1, budget, dtype=int)
        return [slides[i] for i in sorted(set(idxs))]

    remaining = budget - len(slides)
    kept_others = []
    if others and remaining > 0:
        idxs = np.linspace(0, len(others) - 1, min(remaining, len(others)), dtype=int)
        kept_others = [others[i] for i in sorted(set(idxs))]

    merged = slides + kept_others
    merged.sort(key=lambda c: c.timestamp)
    return merged


def extract_smart_frames_and_ocr(
    video_path: Path,
    frames_dir: Path,
    duration_seconds: float,
    config: CVConfig | None = None,
) -> CVExtractionResult:
    """
    3-Pass visual funnel:
    Pass 1 (~3-5s): Fast PyAV I-frame decode + blurred 2-zone diff + template-set dedup
    Pass 2 (GPU ~3-8s / CPU ~15-35s): RapidOCR across capped candidate frames
    Pass 3 (<0.1s): Temporal OCR merging + noise filtering + budgeted keyframe export
    """
    cfg = config or CVConfig()
    frames_dir.mkdir(parents=True, exist_ok=True)

    use_fast_keyframes = _probe_keyframe_coverage(video_path, duration_seconds, cfg)
    sample_interval = cfg.min_sample_interval if use_fast_keyframes else cfg.fallback_sample_interval

    # --- PASS 1: Fast decode + cheap change gate + template dedup ---
    prev_small_gray: np.ndarray | None = None
    prev_dhash: np.ndarray | None = None
    last_full_check_ts = -1e9
    last_anchor_ts = -1e9

    seen_templates: list[tuple[np.ndarray, np.ndarray]] = []
    ocr_candidates: list[_OCRCandidate] = []
    frames_decoded = 0

    for ts, img_bgr in _iter_video_frames(
        video_path=video_path,
        min_interval=sample_interval,
        keyframes_only=use_fast_keyframes,
    ):
        frames_decoded += 1
        small_gray = cv2.cvtColor(
            cv2.resize(img_bgr, (160, 90), interpolation=cv2.INTER_AREA),
            cv2.COLOR_BGR2GRAY,
        )
        if _is_nearly_blank_frame(small_gray):
            continue

        blurred_gray = cv2.GaussianBlur(small_gray, (5, 5), 0)
        curr_dhash = _compute_dhash(blurred_gray)

        heartbeat_due = (ts - last_full_check_ts) >= cfg.heartbeat_ocr_interval
        anchor_due = (ts - last_anchor_ts) >= cfg.max_anchor_gap_seconds

        if prev_small_gray is None or prev_dhash is None:
            full_changed = True
            bottom_changed = True
        else:
            diff_img = cv2.absdiff(blurred_gray, prev_small_gray)
            full_diff = float(np.mean(diff_img)) / 255.0
            bottom_diff = float(np.mean(diff_img[int(90 * 0.70) :, :])) / 255.0
            dhash_dist = int(np.count_nonzero(curr_dhash != prev_dhash))
            full_changed = (full_diff >= cfg.full_diff_threshold) or (dhash_dist >= cfg.dhash_threshold)
            bottom_changed = bottom_diff >= cfg.bottom_diff_threshold

        prev_small_gray = blurred_gray
        prev_dhash = curr_dhash

        if not (full_changed or bottom_changed or heartbeat_due or anchor_due):
            continue

        app_vec, edge_vec = _compute_template_vectors(img_bgr)
        is_novel_visual = not _matches_seen_template(app_vec, edge_vec, seen_templates, cfg)
        if is_novel_visual:
            seen_templates.append((app_vec, edge_vec))

        need_full = is_novel_visual or heartbeat_due or anchor_due
        need_bottom = (not need_full) and bottom_changed

        if need_full or need_bottom:
            if need_full:
                last_full_check_ts = ts
            if is_novel_visual or anchor_due:
                last_anchor_ts = ts
            ocr_candidates.append(
                _OCRCandidate(
                    timestamp=ts,
                    jpeg_bytes=_encode_jpeg(img_bgr, cfg.output_max_width, cfg.jpeg_quality),
                    bottom_strip_only=need_bottom,
                    is_novel_visual=is_novel_visual,
                    anchor_due=anchor_due,
                )
            )

    hours = max(duration_seconds / 3600.0, 0.25)
    max_ocr = max(40, int(round(hours * cfg.max_ocr_checks_per_hour)))
    if len(ocr_candidates) > max_ocr:
        idxs = np.linspace(0, len(ocr_candidates) - 1, max_ocr, dtype=int)
        ocr_candidates = [ocr_candidates[i] for i in sorted(set(idxs))]

    # --- PASS 2: GPU or Parallel CPU RapidOCR ---
    ocr_results: dict[int, tuple[str, str]] = {}
    frames_ocr_checked = 0

    if cfg.enable_ocr and ocr_candidates:
        use_cuda = _ocr_should_use_cuda()
        env_workers = int(os.getenv("CV_OCR_WORKERS", "0"))
        workers = cfg.ocr_workers or env_workers or (1 if use_cuda else min(4, max(1, (os.cpu_count() or 2) // 2)))
        frames_ocr_checked = len(ocr_candidates)

        pbar = tqdm(
            total=len(ocr_candidates),
            desc=f"  [OCR {'GPU' if use_cuda else f'CPU x{workers}'}]",
            unit="frame",
            dynamic_ncols=True,
            leave=False,
            disable=not _progress_enabled(),
        )
        try:
            if workers == 1:
                for i, cand in enumerate(ocr_candidates):
                    ocr_results[i] = _run_ocr_on_jpeg(cand.jpeg_bytes, cfg, cand.bottom_strip_only)
                    pbar.update(1)
            else:
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    fut_to_idx = {
                        pool.submit(_run_ocr_on_jpeg, cand.jpeg_bytes, cfg, cand.bottom_strip_only): i
                        for i, cand in enumerate(ocr_candidates)
                    }
                    for fut in as_completed(fut_to_idx):
                        i = fut_to_idx[fut]
                        try:
                            ocr_results[i] = fut.result()
                        except Exception:
                            ocr_results[i] = ("", "")
                        pbar.update(1)
        finally:
            pbar.close()

    # --- PASS 3: Temporal OCR merge + budgeted keyframe selection ---
    screen_events: list[ScreenTextEvent] = []
    active_event: ScreenTextEvent | None = None
    last_upper_ocr = ""
    keyframe_candidates: list[_CandidateKeyframe] = []

    for i, cand in enumerate(ocr_candidates):
        full_ocr, upper_ocr = ocr_results.get(i, ("", ""))
        upper_slide_changed = False

        if cfg.enable_ocr:
            if full_ocr:
                if (
                    active_event is not None
                    and fuzz.token_set_ratio(active_event.text, full_ocr) >= cfg.ocr_merge_similarity
                ):
                    active_event.end_time = cand.timestamp
                    if len(full_ocr) > len(active_event.text):
                        active_event.text = full_ocr
                else:
                    if active_event is not None:
                        screen_events.append(active_event)
                    active_event = ScreenTextEvent(
                        start_time=cand.timestamp,
                        end_time=cand.timestamp,
                        text=full_ocr,
                    )
            elif not cand.bottom_strip_only:
                if active_event is not None:
                    screen_events.append(active_event)
                    active_event = None

            if not cand.bottom_strip_only:
                if upper_ocr and _alnum_len(upper_ocr) >= 15:
                    if not last_upper_ocr or fuzz.token_set_ratio(last_upper_ocr, upper_ocr) < cfg.ocr_merge_similarity:
                        upper_slide_changed = True
                        last_upper_ocr = upper_ocr
                elif not upper_ocr:
                    last_upper_ocr = ""

        if cand.is_novel_visual or upper_slide_changed or cand.anchor_due:
            is_slide = upper_slide_changed or (cand.is_novel_visual and _alnum_len(upper_ocr) >= 12)
            reason = "slide_text" if upper_slide_changed else ("novel_scene" if cand.is_novel_visual else "anchor")
            keyframe_candidates.append(
                _CandidateKeyframe(
                    timestamp=cand.timestamp,
                    jpeg_bytes=cand.jpeg_bytes,
                    is_slide_or_graphic=is_slide,
                    reason=reason,
                )
            )

    if active_event is not None:
        screen_events.append(active_event)

    kept_candidates = _enforce_frame_budget(keyframe_candidates, duration_seconds, cfg)
    frame_paths: list[tuple[float, Path]] = []
    for idx, cand in enumerate(kept_candidates):
        out_path = frames_dir / f"frame_{idx:05d}_{int(round(cand.timestamp))}s.jpg"
        out_path.write_bytes(cand.jpeg_bytes)
        frame_paths.append((cand.timestamp, out_path))

    return CVExtractionResult(
        frame_paths=frame_paths,
        screen_text_events=screen_events,
        frames_decoded=frames_decoded,
        frames_ocr_checked=frames_ocr_checked,
        used_keyframe_fast_path=use_fast_keyframes,
    )