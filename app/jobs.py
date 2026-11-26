"""Job state and the thread-safe in-memory job registry."""
from __future__ import annotations

import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Optional

from . import config
from .stops import (
    REASON_ERROR,
    REASON_LENGTH,
    REASON_STOP,
    classify_continuation,
    normalize_stops,
)

STATUS_QUEUED = "queued"
STATUS_RUNNING = "running"
STATUS_SUCCEEDED = "succeeded"
STATUS_FAILED = "failed"

ACTIVE_STATUSES = (STATUS_QUEUED, STATUS_RUNNING)


def _now() -> float:
    return time.time()


@dataclass
class Job:
    id: str
    seq: int
    prefix: list[int]
    seed: int
    length: int
    created_at: float = field(default_factory=_now)
    status: str = STATUS_QUEUED
    # Confirmed body tokens only.  A suffix that may still become a stop
    # marker is withheld from this list and kept in ``pending_tokens`` until
    # the next committed round resolves it.
    published_tokens: list[int] = field(default_factory=list)
    # Staged ("pending tail") tokens: already sampled and committed, still
    # participating in every forward pass / sampling position, but not yet
    # published as confirmed body.
    pending_tokens: list[int] = field(default_factory=list)
    # Durable number of committed sampling steps.  Unlike
    # len(published)+len(pending) this keeps counting the marker tokens after
    # a stop hit removes them from both visible lists.
    steps_committed: int = 0
    # Accepted stop markers (normalized in-vocabulary token tuples).
    stop_sequences: tuple[tuple[int, ...], ...] = ()
    # Why the job reached its terminal state: "stop" | "length" | "error".
    finish_reason: Optional[str] = None
    matched_stop: Optional[list[int]] = None
    matched_stop_index: Optional[int] = None
    error: Optional[str] = None
    error_code: Optional[str] = None
    oom_count: int = 0
    failed_at: Optional[float] = None
    started_at: Optional[float] = None
    finished_at: Optional[float] = None

    @property
    def progress(self) -> int:
        # Confirmed body length (what a polling caller appends).
        return len(self.published_tokens)

    @property
    def sampled_position(self) -> int:
        """Durable sampling position: count of committed sampling steps.

        While a job is active this equals
        ``len(published_tokens) + len(pending_tokens)``; after a stop hit it
        also includes the marker tokens that were sampled and then hidden.
        """
        return self.steps_committed

    # Read-only attribute aliases for the staged tail.
    @property
    def pending(self) -> list[int]:
        return self.pending_tokens

    @property
    def pending_tail(self) -> list[int]:
        return self.pending_tokens

    @property
    def staged_tokens(self) -> list[int]:
        return self.pending_tokens

    def is_active(self) -> bool:
        return self.status in ACTIVE_STATUSES and self.sampled_position < self.length


class JobManager:
    def __init__(self, vocab_size: int = config.VOCAB_SIZE) -> None:
        self.lock = threading.RLock()
        self.vocab_size = vocab_size
        self._jobs: dict[str, Job] = {}
        self._order: list[str] = []
        self._seq = 0

    # ------------------------------------------------------------------
    def create(
        self,
        prefix: list[int],
        seed: int,
        length: int,
        stops: Any = None,
        **aliases: Any,
    ) -> Job:
        # Accept the common keyword spellings used by HTTP callers / tests.
        if stops is None:
            for key in ("stop_sequences", "stop", "stop_tokens", "stop_token_ids"):
                if key in aliases and aliases[key] is not None:
                    stops = aliases[key]
                    break
        normalized_stops = normalize_stops(stops, self.vocab_size)
        with self.lock:
            self._seq += 1
            job = Job(
                id=uuid.uuid4().hex[:12],
                seq=self._seq,
                prefix=list(prefix),
                seed=seed,
                length=length,
                stop_sequences=normalized_stops,
            )
            self._jobs[job.id] = job
            self._order.append(job.id)
            return job

    def get(self, job_id: str) -> Optional[Job]:
        with self.lock:
            return self._jobs.get(job_id)

    def active_jobs(self, limit: int) -> list[Job]:
        """FIFO active jobs, at most ``limit`` (objects are lock-protected)."""
        with self.lock:
            out: list[Job] = []
            for jid in self._order:
                job = self._jobs[jid]
                if job.is_active():
                    out.append(job)
                    if len(out) >= limit:
                        break
            return out

    # ------------------------------------------------------------------
    def commit_round(self, tokens_by_job: list[tuple[Job, int]]) -> int:
        """Atomically commit one sampled token per job.

        For every job the confirmed body, the pending tail and the sampling
        position advance together.  OOM recovery never calls this on a failed
        attempt, so voided samples cannot reach any of the three.
        """
        with self.lock:
            committed_orders = 0
            for job, token in tokens_by_job:
                if job.status == STATUS_QUEUED:
                    job.status = STATUS_RUNNING
                    job.started_at = job.started_at or _now()

                token = int(token)
                body_before = len(job.published_tokens)
                sampled = (
                    list(job.published_tokens)
                    + list(job.pending_tokens)
                    + [token]
                )
                # One more durably committed sampling step.
                job.steps_committed = len(sampled)
                result = classify_continuation(sampled, job.stop_sequences)

                # The classification invariant guarantees body_len >=
                # body_before (published body is append-only).
                confirm_to = max(result.body_len, body_before)
                job.published_tokens.extend(sampled[body_before:confirm_to])

                if result.hit and result.matched is not None:
                    # Marker (and any still-pending prefix of it) is excluded
                    # from the body.
                    job.pending_tokens = []
                    job.finish_reason = REASON_STOP
                    job.matched_stop = list(result.matched)
                    job.matched_stop_index = result.matched_index
                    job.status = STATUS_SUCCEEDED
                    job.finished_at = _now()
                else:
                    job.pending_tokens = list(result.pending)
                    if job.sampled_position >= job.length:
                        # Length cap reached without a marker hit: release the
                        # withheld tail as body and finish with "length".
                        if job.pending_tokens:
                            job.published_tokens.extend(job.pending_tokens)
                            job.pending_tokens = []
                        job.finish_reason = REASON_LENGTH
                        job.matched_stop = None
                        job.matched_stop_index = None
                        job.status = STATUS_SUCCEEDED
                        job.finished_at = _now()

                committed_orders += 1
            return committed_orders

    def note_oom(self, jobs: list[Job]) -> None:
        with self.lock:
            for job in jobs:
                job.oom_count += 1

    def fail(self, job_id: str, message: str, code: str = "out_of_memory") -> None:
        with self.lock:
            job = self._jobs[job_id]
            job.status = STATUS_FAILED
            job.error = message
            job.error_code = code
            job.finish_reason = REASON_ERROR
            job.failed_at = _now()
            job.finished_at = job.failed_at

    def resume(self, job_id: str) -> Job:
        """Requeue a failed job from its last durably committed position.

        ``published_tokens`` (confirmed body) and ``pending_tokens`` (staged
        tail) are both retained, so sampling continues at
        ``len(published) + len(pending)`` with the staged tail present in the
        model history -- exactly as an uninterrupted solo run would.
        """
        with self.lock:
            job = self._jobs[job_id]
            if job.status != STATUS_FAILED:
                raise ConflictError(
                    f"job {job_id} is {job.status!r}; only failed jobs can be resumed"
                )
            job.status = STATUS_QUEUED
            job.error = None
            job.error_code = None
            job.finish_reason = None
            job.failed_at = None
            job.finished_at = None
            # Deliberately do NOT touch published_tokens / pending_tokens /
            # stop_sequences / matched_stop state.
            job.matched_stop = None
            job.matched_stop_index = None
            return job

    # ------------------------------------------------------------------
    def snapshot(self, job_id: str) -> Optional[dict[str, Any]]:
        with self.lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            done = len(job.published_tokens)
            pending = list(job.pending_tokens)
            sampled = job.steps_committed
            total = job.length
            stop_sequences = [list(w) for w in job.stop_sequences]
            matched = list(job.matched_stop) if job.matched_stop is not None else None
            finish_reason = job.finish_reason
            return {
                "id": job.id,
                "status": job.status,
                "prefix": list(job.prefix),
                "seed": job.seed,
                "length": total,
                # Confirmed body only; callers can append increments directly.
                "published_tokens": list(job.published_tokens),
                # Common alias for callers that expect `tokens`.
                "tokens": list(job.published_tokens),
                # Staged tail that may still become a stop marker.
                "pending_tokens": pending,
                # Descriptive aliases for the same pending tail.
                "pending_tail": list(pending),
                "staged_tokens": list(pending),
                "pending": list(pending),
                # Durable sampling position (body + pending tail).
                "sampled_count": sampled,
                "sampled_position": sampled,
                "next_step": sampled,
                "progress": {
                    "published": done,
                    "total": total,
                    # Backward-compatible body-based remaining/fraction.
                    "remaining": max(0, total - done),
                    "fraction": round(done / total, 4) if total else 1.0,
                    # Sampling-budget aware counters.
                    "sampled": sampled,
                    "pending": len(pending),
                    "remaining_to_sample": max(0, total - sampled),
                },
                # Why the generation ended (also set to "error" on failure).
                "finish_reason": finish_reason,
                # Alias for clients using the longer name.
                "end_reason": finish_reason,
                "finish_detail": self._finish_detail_locked(
                    job, finish_reason, matched
                ),
                # Stop contract + match result under several likely keys.
                "stop_sequences": stop_sequences,
                "stop": stop_sequences,
                "stops": stop_sequences,
                "matched_stop": matched,
                "matched_stop_index": job.matched_stop_index,
                "stop_sequence": matched,
                "stop_index": job.matched_stop_index,
                "oom_count": job.oom_count,
                "error_code": job.error_code,
                "error": job.error,
                "resumable": job.status == STATUS_FAILED,
                "created_at": job.created_at,
                "started_at": job.started_at,
                "failed_at": job.failed_at,
                "finished_at": job.finished_at,
                "url": f"/v1/jobs/{job.id}",
            }

    @staticmethod
    def _finish_detail_locked(
        job: Job, finish_reason: Optional[str], matched: Optional[list[int]]
    ) -> Optional[dict[str, Any]]:
        if finish_reason == REASON_STOP:
            return {
                "kind": REASON_STOP,
                "reason": "stop_sequence",
                "matched_stop": matched,
                "stop_index": job.matched_stop_index,
            }
        if finish_reason == REASON_LENGTH:
            return {"kind": REASON_LENGTH, "reason": "max_continuation_length"}
        if finish_reason == REASON_ERROR:
            return {
                "kind": REASON_ERROR,
                "reason": job.error_code or "error",
                "error_code": job.error_code,
            }
        return None

    def list_snapshots(self) -> list[dict[str, Any]]:
        with self.lock:
            ids = list(self._order)
        snaps = [self.snapshot(jid) for jid in ids]
        return [s for s in snaps if s is not None]


class ConflictError(Exception):
    pass
