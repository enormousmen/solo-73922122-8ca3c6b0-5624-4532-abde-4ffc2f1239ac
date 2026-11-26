"""Single-process batching scheduler with OOM-driven batch shrinking.

Rules implemented here
----------------------
* Pending/running requests are gathered FIFO into one batch; every committed
  round draws exactly one token per order.
* A round samples into a local buffer.  Tokens are published to the jobs only
  after the whole attempt succeeds, so an OOM voids all sampling done in that
  attempt (including samples that had already completed).
* On ``MemoryError`` the batch is strictly shrunk and the same continuation
  step is retried with a prefix of the batch.  Orders dropped by the shrink
  stay active and re-enter a later batch.
* Once the attempt is a single order and it still raises ``MemoryError``,
  only that order is marked failed; every other order keeps being scheduled.
"""
from __future__ import annotations

import logging
import threading
import time
from typing import Any, Optional

from . import config
from .faults import EventLog, FaultController, InjectedRoundOOM
from .jobs import Job, JobManager
from .model import FixedSmallLM

logger = logging.getLogger("continuation.batcher")


def shrink_size(batch_size: int, completed_samples: int) -> int:
    """Pick a strictly smaller retry batch size.

    Prefer the number of samples that had completed before the failure (those
    orders evidently fit), bounded so the size always decreases and is >= 1.
    With zero completed samples, halve (floor), never below 1.
    """
    if batch_size <= 1:
        raise ValueError("cannot shrink a singleton batch")
    if completed_samples and completed_samples > 0:
        return max(1, min(batch_size - 1, completed_samples))
    return max(1, batch_size // 2)


class Batcher:
    def __init__(
        self,
        manager: JobManager,
        model: Optional[FixedSmallLM] = None,
        faults: Optional[FaultController] = None,
        events: Optional[EventLog] = None,
        max_batch_size: int = config.MAX_BATCH_SIZE,
        tick_seconds: float = config.TICK_SECONDS,
        linger_seconds: float = config.LINGER_SECONDS,
    ) -> None:
        self.manager = manager
        self.model = model or FixedSmallLM()
        self.faults = faults or FaultController()
        self.events = events or EventLog()
        self.max_batch_size = max(1, max_batch_size)
        self.tick_seconds = tick_seconds
        self.linger_seconds = linger_seconds

        self._wake = threading.Event()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._stats_lock = threading.Lock()
        self.counters: dict[str, int] = {
            "round_attempts": 0,
            "rounds_committed": 0,
            "tokens_published": 0,
            "oom_events": 0,
            "batch_shrinks": 0,
            "jobs_failed_oom": 0,
        }
        self.batch_size_committed_counts: dict[str, int] = {}
        self.last_committed_batch_size = 0

    # ------------------------------------------------------------------
    # Background lifecycle
    # ------------------------------------------------------------------
    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="batcher", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 5.0) -> None:
        self._stop.set()
        self._wake.set()
        if self._thread:
            self._thread.join(timeout=timeout)

    def notify(self) -> None:
        self._wake.set()

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                self._wake.wait(timeout=max(0.01, self.tick_seconds))
                self._wake.clear()
                if self._stop.is_set():
                    break
                if self.linger_seconds > 0:
                    # Coalesce requests submitted concurrently.
                    time.sleep(self.linger_seconds)
                batch = self.manager.active_jobs(limit=self.max_batch_size)
                if batch:
                    self.run_round_with_recovery(batch)
            except Exception:  # pragma: no cover - defensive loop guard
                logger.exception("batcher iteration failed")

    # ------------------------------------------------------------------
    # Synchronous driver used by tests / catch-up tooling
    # ------------------------------------------------------------------
    def drain_until_idle(self, max_rounds: int = 100_000) -> int:
        rounds = 0
        while rounds < max_rounds:
            batch = self.manager.active_jobs(limit=self.max_batch_size)
            if not batch:
                break
            self.run_round_with_recovery(batch)
            rounds += 1
        return rounds

    # ------------------------------------------------------------------
    def run_round_with_recovery(self, batch: list[Job]) -> None:
        attempt = list(batch)
        while True:
            try:
                sampled = self._attempt(attempt)
            except MemoryError as exc:
                completed = int(getattr(exc, "completed_samples", 0))
                source = getattr(exc, "source", "allocator")
                discarded = getattr(exc, "discarded_samples", [])
                with self._stats_lock:
                    self.counters["oom_events"] += 1
                self.manager.note_oom(attempt)
                self.events.emit(
                    "round_oom",
                    batch_size=len(attempt),
                    job_ids=[j.id for j in attempt],
                    completed_samples=completed,
                    discarded_samples=discarded,
                    error=str(exc),
                    source=source,
                )
                logger.warning(
                    "OOM in round batch_size=%d completed=%d source=%s: %s",
                    len(attempt), completed, source, exc,
                )

                if len(attempt) == 1:
                    job = attempt[0]
                    message = f"single-order retry still out of memory: {exc}"
                    self.manager.fail(job.id, message, code="out_of_memory_single")
                    with self._stats_lock:
                        self.counters["jobs_failed_oom"] += 1
                    self.events.emit(
                        "job_failed",
                        job_id=job.id,
                        reason="oom_at_batch_size_1",
                        error=message,
                        published_tokens=len(job.published_tokens),
                    )
                    logger.error("job %s failed after singleton OOM", job.id)
                    return

                new_size = shrink_size(len(attempt), completed)
                kept = attempt[:new_size]
                dropped = attempt[new_size:]
                with self._stats_lock:
                    self.counters["batch_shrinks"] += 1
                self.events.emit(
                    "batch_shrink",
                    from_batch_size=len(attempt),
                    to_batch_size=new_size,
                    kept_job_ids=[j.id for j in kept],
                    requeued_job_ids=[j.id for j in dropped],
                    reason_completed_samples=completed,
                )
                logger.warning("shrinking batch %d -> %d", len(attempt), new_size)
                attempt = kept
                continue

            # Whole attempt succeeded: publish atomically.
            published = self.manager.commit_round(sampled)
            size = len(sampled)
            with self._stats_lock:
                self.counters["rounds_committed"] += 1
                self.counters["tokens_published"] += published
                self.last_committed_batch_size = size
                key = str(size)
                self.batch_size_committed_counts[key] = (
                    self.batch_size_committed_counts.get(key, 0) + 1
                )
            self.events.emit(
                "round_committed",
                batch_size=size,
                samples=[
                    {
                        "job_id": job.id,
                        "token": token,
                        "published_count": len(job.published_tokens),
                        "pending_tokens": list(job.pending_tokens),
                        "sampled_position": job.sampled_position,
                        "status": job.status,
                        "finish_reason": job.finish_reason,
                    }
                    for job, token in sampled
                ],
            )
            return

    # ------------------------------------------------------------------
    def _attempt(self, jobs: list[Job]) -> list[tuple[Job, int]]:
        """Sample one token per job into a local buffer; publish nothing."""
        sampled: list[tuple[Job, int]] = []
        discarded_view: list[dict[str, Any]] = []
        with self._stats_lock:
            self.counters["round_attempts"] += 1

        # May raise immediately when an OOM threshold of 0 is armed.
        self.faults.before_attempt()

        for job in jobs:
            # Durable sampling position: confirmed body + staged pending tail.
            # The pending tokens take part in this forward pass even though
            # they are not yet visible as published body.
            with self.manager.lock:
                job_step = job.sampled_position

            # Memory pressure can be attributed to a specific order.
            try:
                self.faults.before_job(
                    job.id, completed=len(sampled), job_step=job_step
                )
            except InjectedRoundOOM as exc:
                exc.discarded_samples = list(discarded_view)  # type: ignore[attr-defined]
                raise
            try:
                with self.manager.lock:
                    history = (
                        list(job.prefix)
                        + list(job.published_tokens)
                        + list(job.pending_tokens)
                    )
                    step = job.sampled_position
                token = self.model.next_token(history, job.seed, step)
            except MemoryError as exc:
                # Genuine allocator OOM inside NumPy: attach partial work.
                setattr(
                    exc,
                    "completed_samples",
                    getattr(exc, "completed_samples", len(sampled)),
                )
                setattr(exc, "source", "allocator")
                setattr(exc, "discarded_samples", discarded_view)
                raise
            except Exception as exc:
                # A deterministic per-order inference error must not stall
                # everyone else: fail only this order and sample the rest.
                message = f"inference error for job {job.id}: {type(exc).__name__}: {exc}"
                self.manager.fail(job.id, message, code="inference_error")
                self.events.emit(
                    "job_failed",
                    job_id=job.id,
                    reason="inference_error",
                    error=message,
                    published_tokens=len(job.published_tokens),
                )
                logger.exception("job %s failed during inference", job.id)
                continue

            sampled.append((job, token))
            discarded_view.append({"job_id": job.id, "token": token})

            # Scripted pressure point: may raise after k completed samples.
            try:
                self.faults.after_sample(completed=len(sampled))
            except InjectedRoundOOM as exc:
                exc.discarded_samples = list(discarded_view)  # type: ignore[attr-defined]
                raise

        return sampled

    # ------------------------------------------------------------------
    def stats(self) -> dict[str, Any]:
        with self._stats_lock:
            return {
                "counters": dict(self.counters),
                "batch_size_committed_counts": dict(self.batch_size_committed_counts),
                "last_committed_batch_size": self.last_committed_batch_size,
                "config": {
                    "max_batch_size": self.max_batch_size,
                    "tick_seconds": self.tick_seconds,
                    "linger_seconds": self.linger_seconds,
                },
            }
