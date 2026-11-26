"""Job state and the thread-safe in-memory job registry."""
from __future__ import annotations

import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Optional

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
    # Published continuation tokens only. Tokens sampled inside a failed
    # (voided) round never enter this list.
    published_tokens: list[int] = field(default_factory=list)
    error: Optional[str] = None
    error_code: Optional[str] = None
    oom_count: int = 0
    failed_at: Optional[float] = None
    started_at: Optional[float] = None
    finished_at: Optional[float] = None

    @property
    def progress(self) -> int:
        return len(self.published_tokens)

    def is_active(self) -> bool:
        return self.status in ACTIVE_STATUSES and self.progress < self.length


class JobManager:
    def __init__(self) -> None:
        self.lock = threading.RLock()
        self._jobs: dict[str, Job] = {}
        self._order: list[str] = []
        self._seq = 0

    # ------------------------------------------------------------------
    def create(self, prefix: list[int], seed: int, length: int) -> Job:
        with self.lock:
            self._seq += 1
            job = Job(
                id=uuid.uuid4().hex[:12],
                seq=self._seq,
                prefix=list(prefix),
                seed=seed,
                length=length,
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
        """Publish one sampled token per job and mark jobs finished if done."""
        with self.lock:
            published = 0
            for job, token in tokens_by_job:
                if job.status == STATUS_QUEUED:
                    job.status = STATUS_RUNNING
                    job.started_at = job.started_at or _now()
                job.published_tokens.append(int(token))
                published += 1
                if len(job.published_tokens) >= job.length:
                    job.status = STATUS_SUCCEEDED
                    job.finished_at = _now()
            return published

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
            job.failed_at = _now()
            job.finished_at = job.failed_at

    def resume(self, job_id: str) -> Job:
        """Requeue a failed job from its last *published* token."""
        with self.lock:
            job = self._jobs[job_id]
            if job.status != STATUS_FAILED:
                raise ConflictError(
                    f"job {job_id} is {job.status!r}; only failed jobs can be resumed"
                )
            job.status = STATUS_QUEUED
            job.error = None
            job.error_code = None
            job.failed_at = None
            job.finished_at = None
            return job

    # ------------------------------------------------------------------
    def snapshot(self, job_id: str) -> Optional[dict[str, Any]]:
        with self.lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            done = len(job.published_tokens)
            total = job.length
            return {
                "id": job.id,
                "status": job.status,
                "prefix": list(job.prefix),
                "seed": job.seed,
                "length": total,
                "published_tokens": list(job.published_tokens),
                # Common alias for callers that expect `tokens`.
                "tokens": list(job.published_tokens),
                "progress": {
                    "published": done,
                    "total": total,
                    "remaining": max(0, total - done),
                    "fraction": round(done / total, 4) if total else 1.0,
                },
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

    def list_snapshots(self) -> list[dict[str, Any]]:
        with self.lock:
            ids = list(self._order)
        snaps = [self.snapshot(jid) for jid in ids]
        return [s for s in snaps if s is not None]


class ConflictError(Exception):
    pass
