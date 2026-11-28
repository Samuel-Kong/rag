import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from typing import Callable, Iterator, TypeVar

from tqdm import tqdm

T = TypeVar("T")
R = TypeVar("R")


def _progress_enabled(enabled: bool | None = None) -> bool:
    if enabled is None:
        return os.getenv("ENABLE_PROGRESS_BAR", "true").lower() == "true"
    return enabled


class PipelineProgress:
    """Modular tqdm progress tracker for single-video multi-stage ingestion."""

    def __init__(self, total_steps: int, job_label: str, enabled: bool | None = None) -> None:
        self.total_steps = total_steps
        self.job_label = job_label
        self.enabled = _progress_enabled(enabled)
        self._pbar: tqdm | None = None
        self._start_time: float = 0.0

    def __enter__(self) -> "PipelineProgress":
        self._start_time = time.perf_counter()
        self._pbar = tqdm(
            total=self.total_steps,
            desc=f"[{self.job_label}] Starting",
            unit="step",
            dynamic_ncols=True,
            disable=not self.enabled,
        )
        return self

    @contextmanager
    def step(self, name: str) -> Iterator["PipelineProgress"]:
        step_start = time.perf_counter()
        if self._pbar:
            self._pbar.set_description(f"[{self.job_label}] {name}")
        try:
            yield self
        except Exception:
            elapsed = time.perf_counter() - step_start
            if self._pbar:
                self._pbar.write(f"  [ERR] {name} failed ({elapsed:.2f}s)")
            raise
        else:
            elapsed = time.perf_counter() - step_start
            if self._pbar:
                self._pbar.update(1)
                self._pbar.write(f"  [OK]  {name} ({elapsed:.2f}s)")

    def set_detail(self, detail: str) -> None:
        if self._pbar:
            self._pbar.set_postfix_str(detail)

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        total_elapsed = time.perf_counter() - self._start_time
        if self._pbar:
            status = "Failed" if exc_type else "Done"
            self._pbar.set_description(f"[{self.job_label}] {status}")
            self._pbar.write(f"[{self.job_label}] {status} in {total_elapsed:.2f}s")
            self._pbar.close()


def run_threaded_batch(
    items: list[T],
    worker_fn: Callable[[T], R],
    key_fn: Callable[[T], str],
    desc: str,
    max_workers: int = 4,
    enabled: bool | None = None,
) -> tuple[dict[str, R], dict[str, str]]:
    """
    Execute `worker_fn` concurrently across `items` with a tqdm progress bar.
    Isolates per-item errors so one bad file doesn't kill the whole batch.
    Returns: (success_map, error_map) keyed by `key_fn(item)`.
    """
    successes: dict[str, R] = {}
    errors: dict[str, str] = {}
    if not items:
        return successes, errors

    bar = tqdm(
        total=len(items),
        desc=desc,
        unit="video",
        dynamic_ncols=True,
        disable=not _progress_enabled(enabled),
    )
    try:
        with ThreadPoolExecutor(max_workers=min(max_workers, len(items))) as pool:
            future_map = {pool.submit(worker_fn, item): item for item in items}
            for fut in as_completed(future_map):
                item = future_map[fut]
                key = key_fn(item)
                try:
                    successes[key] = fut.result()
                except Exception as exc:
                    errors[key] = str(exc)
                    bar.write(f"  [ERR] {desc} -> {key}: {exc}")
                finally:
                    bar.update(1)
                    bar.set_postfix_str(f"ok={len(successes)} err={len(errors)}")
    finally:
        bar.close()

    return successes, errors