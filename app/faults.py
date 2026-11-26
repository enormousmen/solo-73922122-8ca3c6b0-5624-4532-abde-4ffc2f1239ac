"""Fault injection for reproducible memory-pressure / OOM demonstrations.

The bundled model is tiny, so a real NumPy allocation failure is hard to
trigger on demand.  These hooks raise the same ``MemoryError`` the allocator
would raise, at a precise point in a round, which lets the shrink-and-retry
path be demonstrated and tested deterministically.  Recovery code only knows
how to catch :class:`MemoryError`, so injected and genuine OOMs share one path.
"""
from __future__ import annotations

import threading
import time
from collections import deque
from typing import Any, Optional

from . import config


class InjectedRoundOOM(MemoryError):
    """MemoryError carrying how many per-order samples had completed."""

    def __init__(self, message: str, *, completed_samples: int, source: str) -> None:
        super().__init__(message)
        self.completed_samples = completed_samples
        self.source = source


class FaultController:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        # Raise after exactly this many samples in an attempt ...
        self.oom_after_samples: Optional[int] = None
        # ... for this many further armed attempts (0 = disarmed).
        self.oom_times_left: int = 0
        # Jobs whose own forward/allocation always raises OOM.
        self.poison_job_ids: set[str] = set()
        # Optional durable sampling-position threshold per poisoned job:
        # the poison only fires once the job has committed at least this many
        # samples (lets a pending tail be staged before the OOM).
        self.poison_after_step: dict[str, int] = {}
        self.fired_total = 0

    # ------------------------------------------------------------------
    def arm_oom_round(self, after_samples: int, times: int = 1) -> dict[str, Any]:
        if after_samples < 0:
            raise ValueError("after_samples must be >= 0")
        if times < 1:
            raise ValueError("times must be >= 1")
        with self.lock:
            self.oom_after_samples = int(after_samples)
            self.oom_times_left = int(times)
            return self.status_locked()

    def add_poison(self, job_id: str, after_step: int = 0) -> None:
        if after_step < 0:
            raise ValueError("after_step must be >= 0")
        with self.lock:
            self.poison_job_ids.add(job_id)
            if after_step:
                self.poison_after_step[job_id] = int(after_step)
            else:
                self.poison_after_step.pop(job_id, None)

    def remove_poison(self, job_id: str) -> None:
        with self.lock:
            self.poison_job_ids.discard(job_id)
            self.poison_after_step.pop(job_id, None)

    def clear(self) -> None:
        with self.lock:
            self.oom_after_samples = None
            self.oom_times_left = 0
            self.poison_job_ids.clear()
            self.poison_after_step.clear()

    def status(self) -> dict[str, Any]:
        with self.lock:
            return self.status_locked()

    def status_locked(self) -> dict[str, Any]:
        return {
            "oom_after_samples": self.oom_after_samples,
            "oom_times_left": self.oom_times_left,
            "poison_job_ids": sorted(self.poison_job_ids),
            "poison_after_step": dict(self.poison_after_step),
            "fired_total": self.fired_total,
        }

    # ------------------------------------------------------------------
    def before_attempt(self) -> None:
        """Raise at the very start of an attempt when armed with threshold 0."""
        with self.lock:
            threshold = self.oom_after_samples
            if threshold != 0 or self.oom_times_left <= 0:
                return
            self.oom_times_left -= 1
            if self.oom_times_left == 0:
                self.oom_after_samples = None
            self.fired_total += 1
        raise InjectedRoundOOM(
            "simulated OOM before any sample in this round",
            completed_samples=0,
            source="armed_oom_round_start",
        )

    def before_job(
        self, job_id: str, completed: int, job_step: Optional[int] = None
    ) -> None:
        """Raise if this specific order is poisoned (before its sample).

        A poison armed with ``after_step=N`` stays dormant until the job has
        durably committed at least ``N`` samples, so a pending tail can be
        staged deterministically before the memory failure.
        """
        with self.lock:
            poisoned = job_id in self.poison_job_ids
            threshold = self.poison_after_step.get(job_id, 0)
        if not poisoned:
            return
        if job_step is not None and job_step < threshold:
            return
        raise InjectedRoundOOM(
            f"simulated per-order memory allocation failure for job {job_id}",
            completed_samples=completed,
            source="poison_job",
        )

    def after_sample(self, completed: int) -> None:
        """Possibly raise once ``after_samples`` samples finished this attempt."""
        with self.lock:
            threshold = self.oom_after_samples
            if threshold is None or completed != threshold:
                return
            if self.oom_times_left <= 0:
                return
            self.oom_times_left -= 1
            if self.oom_times_left == 0:
                # One-shot rule is consumed.
                self.oom_after_samples = None
            self.fired_total += 1
            source = "armed_oom_round"
        raise InjectedRoundOOM(
            f"simulated OOM after {completed} completed sample(s) in this round",
            completed_samples=completed,
            source=source,
        )


class EventLog:
    """Bounded structured event buffer exposed at GET /v1/events."""

    def __init__(self, capacity: int = config.EVENT_BUFFER_SIZE) -> None:
        self._items: deque[dict[str, Any]] = deque(maxlen=capacity)
        self._seq = 0
        self._lock = threading.Lock()

    def emit(self, event_type: str, **fields: Any) -> dict[str, Any]:
        with self._lock:
            self._seq += 1
            event = {"seq": self._seq, "ts": time.time(), "type": event_type, **fields}
            self._items.append(event)
            return event

    def list(self, limit: int = 100) -> list[dict[str, Any]]:
        with self._lock:
            items = list(self._items)
        if limit and limit > 0:
            items = items[-limit:]
        return items
