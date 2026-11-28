import math
import os
import re
import threading
import time
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
from rapidfuzz import fuzz

from schemas import ScreenTextEvent, WordTimestamp

_embedder_lock = threading.Lock()
_bge_embedder: Optional["_BgeOnnxEmbedder"] = None
_bge_load_failed = False


@dataclass
class TopicShiftHint:
    """Candidate chronological transition zone detected locally via semantic + audio/OCR shifts."""
    timestamp: float
    score: float
    spoken_preview: str
    screen_preview: str = ""
    reason: str = "semantic"


@dataclass
class _TextBlock:
    start_time: float
    end_time: float
    spoken_text: str
    embed_text: str
    screen_text: str
    word_count: int


def _is_sentence_end(word: str) -> bool:
    cleaned = word.strip().rstrip("\"'”’)]}")
    return cleaned.endswith((".", "?", "!"))


class _SimpleWordPieceTokenizer:
    """Zero-dependency BERT WordPiece tokenizer for `bge-small-en-v1.5` (works on Python 3.14+)."""

    def __init__(self, vocab_path: Path) -> None:
        self.vocab: dict[str, int] = {}
        with open(vocab_path, "r", encoding="utf-8") as f:
            for idx, line in enumerate(f):
                tok = line.rstrip("\r\n")
                self.vocab[tok] = idx

        self.cls_id = self.vocab.get("[CLS]", 101)
        self.sep_id = self.vocab.get("[SEP]", 102)
        self.pad_id = self.vocab.get("[PAD]", 0)
        self.unk_id = self.vocab.get("[UNK]", 100)
        self._basic_re = re.compile(r"[a-z0-9]+|[^\s\w]")

    def _wordpiece(self, token: str) -> list[int]:
        if token in self.vocab:
            return [self.vocab[token]]
        if len(token) > 100:
            return [self.unk_id]

        ids: list[int] = []
        start = 0
        n = len(token)
        while start < n:
            end = n
            found_id: Optional[int] = None
            while start < end:
                sub = token[start:end] if start == 0 else f"##{token[start:end]}"
                if sub in self.vocab:
                    found_id = self.vocab[sub]
                    break
                end -= 1
            if found_id is None:
                return [self.unk_id]
            ids.append(found_id)
            start = end
        return ids

    def encode_batch(
        self,
        texts: list[str],
        max_length: int = 256,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        encoded: list[list[int]] = []
        for text in texts:
            norm = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii").lower()
            raw_tokens = self._basic_re.findall(norm)
            ids = [self.cls_id]
            for tok in raw_tokens:
                ids.extend(self._wordpiece(tok))
                if len(ids) >= max_length - 1:
                    ids = ids[: max_length - 1]
                    break
            ids.append(self.sep_id)
            encoded.append(ids)

        max_len = max((len(seq) for seq in encoded), default=2)
        bs = len(encoded)
        input_ids = np.full((bs, max_len), self.pad_id, dtype=np.int64)
        attention_mask = np.zeros((bs, max_len), dtype=np.int64)
        token_type_ids = np.zeros((bs, max_len), dtype=np.int64)

        for row, seq in enumerate(encoded):
            L = len(seq)
            input_ids[row, :L] = seq
            attention_mask[row, :L] = 1

        return input_ids, attention_mask, token_type_ids


class _BgeOnnxEmbedder:
    """Lightweight 33MB `Xenova/bge-small-en-v1.5` int8 ONNX embedder on CPU."""

    def __init__(self, repo_id: str = "Xenova/bge-small-en-v1.5") -> None:
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download

        model_path = Path(hf_hub_download(repo_id=repo_id, filename="onnx/model_quantized.onnx"))
        vocab_path = Path(hf_hub_download(repo_id=repo_id, filename="vocab.txt"))

        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = min(4, max(1, os.cpu_count() or 2))
        sess_opts.inter_op_num_threads = 1
        sess_opts.log_severity_level = 3

        self.session = ort.InferenceSession(
            str(model_path),
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )
        self.input_names = {inp.name for inp in self.session.get_inputs()}
        self.tokenizer = _SimpleWordPieceTokenizer(vocab_path)

    def embed(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        all_vecs: list[np.ndarray] = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            input_ids, attention_mask, token_type_ids = self.tokenizer.encode_batch(batch)
            feed: dict[str, np.ndarray] = {}
            if "input_ids" in self.input_names:
                feed["input_ids"] = input_ids
            if "attention_mask" in self.input_names:
                feed["attention_mask"] = attention_mask
            if "token_type_ids" in self.input_names:
                feed["token_type_ids"] = token_type_ids

            out = self.session.run(None, feed)[0]
            vecs = out[:, 0, :] if out.ndim == 3 else out
            norms = np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-12
            all_vecs.append((vecs / norms).astype(np.float32))

        return np.vstack(all_vecs) if all_vecs else np.zeros((0, 384), dtype=np.float32)


def _get_bge_embedder() -> Optional[_BgeOnnxEmbedder]:
    global _bge_embedder, _bge_load_failed
    if _bge_embedder is not None:
        return _bge_embedder
    if _bge_load_failed or os.getenv("TOPIC_EMBEDDER", "bge_onnx").strip().lower() == "tfidf":
        return None

    with _embedder_lock:
        if _bge_embedder is not None:
            return _bge_embedder
        if _bge_load_failed:
            return None
        try:
            repo_id = os.getenv("TOPIC_EMBED_MODEL", "Xenova/bge-small-en-v1.5")
            _bge_embedder = _BgeOnnxEmbedder(repo_id=repo_id)
            return _bge_embedder
        except Exception:
            _bge_load_failed = True
            return None


def _embed_tfidf_fallback(texts: list[str]) -> np.ndarray:
    tokenized = [re.findall(r"[a-z0-9]{2,}", t.lower()) for t in texts]
    vocab: dict[str, int] = {}
    df: dict[str, int] = {}
    for toks in tokenized:
        for tok in set(toks):
            if tok not in vocab:
                vocab[tok] = len(vocab)
            df[tok] = df.get(tok, 0) + 1

    if not vocab:
        return np.zeros((len(texts), 1), dtype=np.float32)

    n_docs = len(texts)
    mat = np.zeros((n_docs, len(vocab)), dtype=np.float32)
    for row, toks in enumerate(tokenized):
        if not toks:
            continue
        counts: dict[str, int] = {}
        for tok in toks:
            counts[tok] = counts.get(tok, 0) + 1
        for tok, cnt in counts.items():
            col = vocab[tok]
            idf = math.log((n_docs + 1.0) / (df[tok] + 1.0)) + 1.0
            mat[row, col] = (1.0 + math.log(cnt)) * idf

    norms = np.linalg.norm(mat, axis=1, keepdims=True) + 1e-12
    return mat / norms


def _build_blocks(
    words: list[WordTimestamp],
    screen_text_events: list[ScreenTextEvent],
    target_words: int = 70,
    pause_split_seconds: float = 3.5,
) -> list[_TextBlock]:
    """Group words into sentence-aligned ~70-word blocks, breaking cleanly on >=3.5s pauses."""
    if not words:
        return []

    sentences: list[list[WordTimestamp]] = []
    curr: list[WordTimestamp] = []
    for w in words:
        if curr and (w.start - curr[-1].end) >= pause_split_seconds:
            sentences.append(curr)
            curr = []
        curr.append(w)
        if _is_sentence_end(w.word) or len(curr) >= target_words:
            sentences.append(curr)
            curr = []
    if curr:
        sentences.append(curr)

    raw_blocks: list[list[WordTimestamp]] = []
    buf: list[WordTimestamp] = []
    for sent in sentences:
        if buf and (
            (sent[0].start - buf[-1].end) >= pause_split_seconds
            or len(buf) + len(sent) > target_words
        ):
            raw_blocks.append(buf)
            buf = list(sent)
        else:
            buf.extend(sent)
    if buf:
        raw_blocks.append(buf)

    events = sorted(screen_text_events, key=lambda e: e.start_time)
    blocks: list[_TextBlock] = []
    for bw in raw_blocks:
        b_start = bw[0].start
        b_end = bw[-1].end
        spoken = " ".join(w.word for w in bw).strip()
        overlapping_ocr = [
            ev.text for ev in events
            if ev.end_time >= b_start - 1.0 and ev.start_time <= b_end + 1.0
        ]
        unique_ocr: list[str] = []
        for txt in overlapping_ocr:
            if not unique_ocr or fuzz.token_set_ratio(unique_ocr[-1], txt) < 82:
                unique_ocr.append(txt)
        screen_str = " | ".join(unique_ocr[:3])
        embed_str = f"{spoken}\n[SCREEN] {screen_str}" if screen_str else spoken

        blocks.append(
            _TextBlock(
                start_time=b_start,
                end_time=b_end,
                spoken_text=spoken,
                embed_text=embed_str,
                screen_text=screen_str,
                word_count=len(bw),
            )
        )
    return blocks


def detect_topic_shifts(
    words: list[WordTimestamp],
    screen_text_events: list[ScreenTextEvent] | None = None,
    duration_seconds: float = 0.0,
    min_gap_seconds: float = 60.0,
    min_depth: float = 0.055,
    max_sim_for_shift: float = 0.85,
) -> list[TopicShiftHint]:
    """
    Detect natural chronological transition zones via multimodal TextTiling:
    - Dense semantic cosine-similarity valleys (`bge-small-en-v1.5` ONNX)
    - Boosted by >=3.5s speaker/song pauses and major on-screen slide/OCR changes
    - Yields 0-1 shifts on short single-topic videos and ~20-30 crisp zones on 2-hour services.
    """
    t0 = time.perf_counter()
    events = screen_text_events or []
    blocks = _build_blocks(words, events)

    if len(blocks) < 4:
        return []

    embedder = _get_bge_embedder()
    texts = [b.embed_text for b in blocks]
    if embedder is not None:
        vecs = embedder.embed(texts)
        method = "bge-small-onnx"
    else:
        vecs = _embed_tfidf_fallback(texts)
        method = "tfidf"

    n = len(blocks)
    window = 2

    sims = np.zeros(n - 1, dtype=np.float32)
    for i in range(1, n):
        left_mean = np.mean(vecs[max(0, i - window) : i], axis=0)
        right_mean = np.mean(vecs[i : min(n, i + window)], axis=0)
        left_mean /= float(np.linalg.norm(left_mean)) + 1e-12
        right_mean /= float(np.linalg.norm(right_mean)) + 1e-12

        ctx_sim = float(np.dot(left_mean, right_mean))
        adj_sim = float(np.dot(vecs[i - 1], vecs[i]))
        sims[i - 1] = 0.65 * ctx_sim + 0.35 * adj_sim

    depths = np.zeros(n - 1, dtype=np.float32)
    reasons: list[str] = []
    for k in range(n - 1):
        s_val = float(sims[k])

        peak_l = s_val
        j = k - 1
        while j >= 0 and float(sims[j]) >= peak_l:
            peak_l = float(sims[j])
            j -= 1

        peak_r = s_val
        j = k + 1
        while j < n - 1 and float(sims[j]) >= peak_r:
            peak_r = float(sims[j])
            j += 1

        depth = (peak_l - s_val) + (peak_r - s_val)

        prev_b = blocks[k]
        next_b = blocks[k + 1]
        gap_s = next_b.start_time - prev_b.end_time
        tag_parts = ["semantic"]

        if gap_s >= 3.5:
            depth += min(0.14, 0.055 + 0.008 * gap_s)
            tag_parts.append(f"pause:{gap_s:.0f}s")

        if next_b.screen_text and len(next_b.screen_text) >= 15:
            if not prev_b.screen_text or fuzz.token_set_ratio(prev_b.screen_text, next_b.screen_text) < 48:
                depth += 0.05
                tag_parts.append("slide_change")

        depths[k] = depth
        reasons.append("+".join(tag_parts))

    nonzero_depths = depths[depths > 0.01]
    if len(nonzero_depths) == 0:
        return []

    adaptive_thresh = max(
        min_depth,
        float(np.mean(nonzero_depths)) + 0.20 * float(np.std(nonzero_depths)),
    )

    candidates: list[tuple[float, int]] = []
    for k in range(n - 1):
        is_local_valley = (k == 0 or sims[k] <= sims[k - 1] + 0.01) and (
            k == n - 2 or sims[k] <= sims[k + 1] + 0.01
        )
        has_strong_multimodal = "pause:" in reasons[k] or "slide_change" in reasons[k]
        if (
            depths[k] >= adaptive_thresh
            and float(sims[k]) <= max_sim_for_shift
            and (is_local_valley or has_strong_multimodal)
        ):
            candidates.append((float(depths[k]), k))

    candidates.sort(key=lambda item: item[0], reverse=True)
    selected_indices: list[tuple[int, float]] = []
    for score, k in candidates:
        ts = blocks[k + 1].start_time
        if any(abs(ts - blocks[sk + 1].start_time) < min_gap_seconds for sk, _ in selected_indices):
            continue
        selected_indices.append((k, score))

    selected_indices.sort(key=lambda item: item[0])

    hints: list[TopicShiftHint] = []
    for k, score in selected_indices:
        blk = blocks[k + 1]
        spoken_preview = " ".join(blk.spoken_text.split()[:9])
        screen_preview = blk.screen_text[:90] if blk.screen_text else ""
        hints.append(
            TopicShiftHint(
                timestamp=round(blk.start_time, 1),
                score=round(score, 3),
                spoken_preview=spoken_preview,
                screen_preview=screen_preview,
                reason=reasons[k],
            )
        )

    elapsed = time.perf_counter() - t0
    print(f"  [Topics] Detected {len(hints)} candidate shifts in {elapsed:.2f}s ({method}, {n} blocks)")
    return hints