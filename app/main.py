"""FastAPI application: single-process batched continuation API."""
from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from typing import Annotated, Any, Optional

from fastapi import FastAPI, HTTPException, Query
from pydantic import AliasChoices, BaseModel, Field, field_validator

from . import config
from .batcher import Batcher
from .faults import EventLog, FaultController
from .jobs import ConflictError, JobManager
from .model import FixedSmallLM
from .stops import (
    MAX_STOP_SEQUENCES,
    MAX_STOP_TOKENS,
    MIN_STOP_TOKENS,
    StopSequenceError,
    normalize_stops,
)

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
logger = logging.getLogger("continuation.api")

# ---------------------------------------------------------------------------
# Shared singletons for the single-process deployment.
# ---------------------------------------------------------------------------
manager = JobManager()
events = EventLog()
faults = FaultController()
model = FixedSmallLM()
batcher = Batcher(
    manager=manager,
    model=model,
    faults=faults,
    events=events,
    max_batch_size=config.MAX_BATCH_SIZE,
    tick_seconds=config.TICK_SECONDS,
    linger_seconds=config.LINGER_SECONDS,
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    batcher.start()
    logger.info(
        "batcher started max_batch_size=%d tick=%.2fs linger=%.2fs model=%s",
        batcher.max_batch_size,
        batcher.tick_seconds,
        batcher.linger_seconds,
        model.info().version,
    )
    try:
        yield
    finally:
        batcher.stop()


app = FastAPI(
    title="Memory-Safe Batched Continuation API",
    version="1.0.0",
    description=(
        "Submission-prefix tokens + sampling seed + continuation length. "
        "Requests are batched; one token per order per round; OOM voids the "
        "round and retries a shrunk batch without changing any token."
    ),
    lifespan=lifespan,
)


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------
# Submitted token ids are non-negative ints. There is deliberately no upper
# bound: ids outside the model's small internal vocab are mapped
# deterministically (see FixedSmallLM._row), so arbitrary prefixes work.
Token = Annotated[int, Field(ge=0)]

_INT64_MAX = 2**63 - 1
_INT64_MIN = -(2**63)


class CompletionRequest(BaseModel):
    prefix: list[Token] = Field(
        default_factory=list,
        max_length=config.MAX_PREFIX_LEN,
        validation_alias=AliasChoices(
            "prefix", "prefix_tokens", "tokens", "prompt_tokens", "input_tokens"
        ),
        description="Prefix token ids (non-negative ints; may be empty).",
    )
    seed: int = Field(
        ...,
        ge=_INT64_MIN,
        le=_INT64_MAX,
        validation_alias=AliasChoices("seed", "sampling_seed"),
        description="Sampling RNG seed (negative seeds also accepted).",
    )
    length: int = Field(
        ...,
        ge=1,
        le=config.MAX_CONTINUATION_LEN,
        validation_alias=AliasChoices(
            "length", "continuation_length", "n_tokens", "max_new_tokens", "max_tokens"
        ),
        description="Number of continuation tokens to produce.",
    )
    stop: Optional[list[list[int]]] = Field(
        default=None,
        validation_alias=AliasChoices(
            "stop",
            "stops",
            "stop_sequences",
            "stop_sequence",
            "stop_token_ids",
            "stop_tokens",
            "stop_ids",
            "stop_words",
            "stopwords",
            "end_sequences",
            "end_markers",
            "markers",
        ),
        description=(
            f"Optional stop markers: at most {MAX_STOP_SEQUENCES} sequences of "
            f"{MIN_STOP_TOKENS}..{MAX_STOP_TOKENS} in-vocabulary token ids "
            f"(0..{config.VOCAB_SIZE - 1}). A bare flat list is accepted as a "
            "single marker. Markers match only the continuation."
        ),
    )

    @field_validator("stop", mode="before")
    @classmethod
    def _validate_stop_payload(cls, value: Any) -> Optional[list[list[int]]]:
        if value is None:
            return None
        try:
            normalized = normalize_stops(value, config.VOCAB_SIZE)
        except StopSequenceError as exc:
            # ValueError -> Pydantic validation error -> HTTP 422.
            raise ValueError(str(exc)) from exc
        return [list(marker) for marker in normalized]


class OOMRoundFault(BaseModel):
    after_samples: int = Field(
        2,
        ge=0,
        description="Raise MemoryError after this many samples in an attempt.",
    )
    times: int = Field(1, ge=1, le=10_000, description="How many attempts are armed.")


class PoisonFault(BaseModel):
    job_id: str = Field(..., min_length=1)
    after_step: int = Field(
        0,
        ge=0,
        validation_alias=AliasChoices(
            "after_step", "after_samples", "at_step", "min_sampled_position"
        ),
        description=(
            "Only poison once the job has durably committed this many samples "
            "(0 = immediately). Lets a pending tail stage before the OOM."
        ),
    )


# ---------------------------------------------------------------------------
# Meta endpoints
# ---------------------------------------------------------------------------
@app.get("/", tags=["meta"])
def root() -> dict[str, Any]:
    return {
        "service": "memory-safe-batched-continuation",
        "version": app.version,
        "docs": "/docs",
        "endpoints": {
            "submit": "POST /v1/completions",
            "get_job": "GET /v1/jobs/{job_id}",
            "list_jobs": "GET /v1/jobs",
            "resume_job": "POST /v1/jobs/{job_id}/resume",
            "events": "GET /v1/events",
            "stats": "GET /v1/stats",
            "healthz": "GET /healthz",
            "arm_oom_fault": "POST /admin/faults/oom-round",
            "poison_job": "POST /admin/faults/poison",
            "clear_faults": "DELETE /admin/faults",
        },
    }


@app.get("/healthz", tags=["meta"])
def healthz() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/v1/model", tags=["meta"])
def model_info() -> dict[str, Any]:
    return model.info().__dict__


@app.get("/v1/stats", tags=["observability"])
def stats() -> dict[str, Any]:
    return batcher.stats()


@app.get("/v1/events", tags=["observability"])
def list_events(limit: int = Query(100, ge=1, le=500)) -> dict[str, Any]:
    items = events.list(limit=limit)
    return {"events": items, "count": len(items)}


# ---------------------------------------------------------------------------
# Jobs / completions
# ---------------------------------------------------------------------------
@app.post("/v1/completions", status_code=200, tags=["completions"])
# Hidden compatibility aliases for common route guesses.
@app.post("/completions", status_code=200, include_in_schema=False)
@app.post("/v1/generate", status_code=200, include_in_schema=False)
@app.post("/generate", status_code=200, include_in_schema=False)
def create_completion(req: CompletionRequest) -> dict[str, Any]:
    job = manager.create(
        prefix=req.prefix, seed=req.seed, length=req.length, stops=req.stop
    )
    events.emit(
        "job_submitted",
        job_id=job.id,
        prefix=list(req.prefix),
        seed=req.seed,
        length=req.length,
        stop_sequences=[list(w) for w in job.stop_sequences],
    )
    batcher.notify()
    snap = manager.snapshot(job.id)
    assert snap is not None
    return snap


@app.get("/v1/jobs", tags=["completions"])
def list_jobs() -> dict[str, Any]:
    jobs = manager.list_snapshots()
    return {"jobs": jobs, "count": len(jobs)}


@app.get("/v1/jobs/{job_id}", tags=["completions"])
@app.get("/jobs/{job_id}", include_in_schema=False)
def get_job(job_id: str) -> dict[str, Any]:
    snap = manager.snapshot(job_id)
    if snap is None:
        raise HTTPException(status_code=404, detail=f"unknown job_id {job_id!r}")
    return snap


# RESTful alias: the collection is /v1/completions, so an item also lives here.
@app.get("/v1/completions/{job_id}", tags=["completions"])
def get_completion(job_id: str) -> dict[str, Any]:
    return get_job(job_id)


@app.post("/v1/jobs/{job_id}/resume", status_code=200, tags=["completions"])
def resume_job(job_id: str) -> dict[str, Any]:
    if manager.get(job_id) is None:
        raise HTTPException(status_code=404, detail=f"unknown job_id {job_id!r}")
    try:
        manager.resume(job_id)
    except ConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    events.emit("job_resumed", job_id=job_id)
    batcher.notify()
    snap = manager.snapshot(job_id)
    assert snap is not None
    return snap


# ---------------------------------------------------------------------------
# Admin: fault injection (memory-pressure / OOM simulation)
# ---------------------------------------------------------------------------
@app.get("/admin/faults", tags=["admin-faults"])
def get_faults() -> dict[str, Any]:
    return faults.status()


@app.post("/admin/faults/oom-round", status_code=201, tags=["admin-faults"])
def arm_oom_round(fault: OOMRoundFault) -> dict[str, Any]:
    status = faults.arm_oom_round(
        after_samples=fault.after_samples, times=fault.times
    )
    events.emit("fault_armed", kind="oom_round", **fault.model_dump())
    return {"armed": True, "faults": status}


@app.post("/admin/faults/poison", status_code=201, tags=["admin-faults"])
def poison_job(fault: PoisonFault) -> dict[str, Any]:
    if manager.get(fault.job_id) is None:
        raise HTTPException(status_code=404, detail=f"unknown job_id {fault.job_id!r}")
    faults.add_poison(fault.job_id, after_step=fault.after_step)
    events.emit(
        "fault_armed",
        kind="poison_job",
        job_id=fault.job_id,
        after_step=fault.after_step,
    )
    return {"armed": True, "faults": faults.status()}


@app.delete("/admin/faults/poison/{job_id}", tags=["admin-faults"])
def unpoison_job(job_id: str) -> dict[str, Any]:
    faults.remove_poison(job_id)
    events.emit("fault_cleared", kind="poison_job", job_id=job_id)
    return {"cleared": True, "faults": faults.status()}


@app.delete("/admin/faults", tags=["admin-faults"])
def clear_faults() -> dict[str, Any]:
    faults.clear()
    events.emit("faults_cleared")
    return {"cleared": True, "faults": faults.status()}
