"""Core guarantees: deterministic tokens, OOM shrink/retry, singleton fail."""
from __future__ import annotations

import pytest

from app.batcher import Batcher, shrink_size
from app.faults import EventLog, FaultController
from app.jobs import JobManager
from app.model import FixedSmallLM, step_seed

# (prefix, seed, length) — same triples are compared across execution modes.
TRIPLES = [
    ([1, 2, 3, 4], 101, 10),
    ([7, 7, 9, 12, 20], 202, 10),
    ([31, 0, 15, 15, 8, 2], 303, 10),
    ([5, 6, 7, 8, 9, 10, 11, 12, 13], 404, 10),
]
POISON_TRIPLE = ([9, 8, 7, 6], 555, 8)


def make_batcher(max_batch_size: int = 4):
    manager = JobManager()
    faults = FaultController()
    events = EventLog()
    batcher = Batcher(
        manager=manager,
        model=FixedSmallLM(),
        faults=faults,
        events=events,
        max_batch_size=max_batch_size,
        tick_seconds=0.01,
        linger_seconds=0.0,
    )
    return manager, faults, events, batcher


def run_solo(triple) -> list[int]:
    prefix, seed, length = triple
    manager, _, _, batcher = make_batcher(max_batch_size=4)
    job = manager.create(prefix, seed, length)
    batcher.drain_until_idle()
    snap = manager.snapshot(job.id)
    assert snap["status"] == "succeeded"
    return snap["published_tokens"]


def triple_key(triple):
    prefix, seed, length = triple
    return (tuple(prefix), seed, length)


@pytest.fixture(scope="module")
def solo_baselines():
    return {triple_key(t): run_solo(t) for t in TRIPLES + [POISON_TRIPLE]}


# ---------------------------------------------------------------------------
# Determinism primitives
# ---------------------------------------------------------------------------
def test_step_seed_is_stable_and_unique():
    assert step_seed(123, 0) == step_seed(123, 0)
    assert step_seed(123, 0) != step_seed(123, 1)
    assert step_seed(123, 0) != step_seed(124, 0)
    # uint64 range
    assert 0 <= step_seed(2**63 - 1, 511) < 2**64


def test_solo_runs_are_repeatable():
    a = run_solo(TRIPLES[0])
    b = run_solo(TRIPLES[0])
    assert a == b
    assert len(a) == TRIPLES[0][2]


def test_shrink_size_strictly_decreases():
    assert shrink_size(4, 2) == 2
    assert shrink_size(4, 0) == 2
    assert shrink_size(3, 0) == 1
    assert shrink_size(3, 2) == 2
    assert shrink_size(2, 1) == 1
    assert shrink_size(2, 0) == 1
    for n in range(2, 9):
        for c in range(0, n + 1):
            assert 1 <= shrink_size(n, c) < n
    with pytest.raises(ValueError):
        shrink_size(1, 0)


# ---------------------------------------------------------------------------
# Batched mode must match solo token-for-token
# ---------------------------------------------------------------------------
def test_batched_matches_solo(solo_baselines):
    manager, _, _, batcher = make_batcher(max_batch_size=4)
    jobs = [manager.create(p, s, ln) for p, s, ln in TRIPLES]
    batcher.drain_until_idle()

    for job, triple in zip(jobs, TRIPLES):
        snap = manager.snapshot(job.id)
        assert snap["status"] == "succeeded"
        assert snap["published_tokens"] == solo_baselines[triple_key(triple)]


# ---------------------------------------------------------------------------
# OOM after partial sampling: void round, shrink, retry, identical tokens
# ---------------------------------------------------------------------------
def test_partial_round_oom_voids_and_recovers(solo_baselines):
    manager, faults, events, batcher = make_batcher(max_batch_size=4)
    jobs = [manager.create(p, s, ln) for p, s, ln in TRIPLES]

    # Publish 2 normal rounds first, so "already published tokens" exist.
    for _ in range(2):
        batch = manager.active_jobs(limit=4)
        batcher.run_round_with_recovery(batch)

    before = {j.id: list(manager.snapshot(j.id)["published_tokens"]) for j in jobs}
    assert all(len(toks) == 2 for toks in before.values())

    # Next attempt: 2 samples complete, then simulated OOM.
    faults.arm_oom_round(after_samples=2, times=1)
    batch = manager.active_jobs(limit=4)
    batcher.run_round_with_recovery(batch)

    oom_events = [e for e in events.list(500) if e["type"] == "round_oom"]
    shrink_events = [e for e in events.list(500) if e["type"] == "batch_shrink"]
    assert len(oom_events) == 1
    oom = oom_events[0]
    assert oom["batch_size"] == 4
    assert oom["completed_samples"] == 2
    assert len(oom["discarded_samples"]) == 2  # the partial sampling was voided
    assert len(shrink_events) == 1
    assert shrink_events[0]["from_batch_size"] == 4
    assert shrink_events[0]["to_batch_size"] == 2

    # Previously published tokens are untouched (prefix preserved exactly).
    for job in jobs:
        now = manager.snapshot(job.id)["published_tokens"]
        assert now[:2] == before[job.id]

    # The voided tokens of the kept orders are exactly what gets published at
    # that step on retry (deterministic re-sampling).
    discarded = {d["job_id"]: d["token"] for d in oom["discarded_samples"]}
    for jid, voided_token in discarded.items():
        snap = manager.snapshot(jid)
        assert snap["published_tokens"][2] == voided_token

    # Finish everything; full continuations must equal solo baselines.
    batcher.drain_until_idle()
    for job, triple in zip(jobs, TRIPLES):
        snap = manager.snapshot(job.id)
        assert snap["status"] == "succeeded"
        assert snap["published_tokens"] == solo_baselines[triple_key(triple)]
    assert batcher.counters["oom_events"] >= 1
    assert batcher.counters["batch_shrinks"] >= 1


def test_repeated_oom_halves_to_singleton_then_recovers(solo_baselines):
    manager, faults, _, batcher = make_batcher(max_batch_size=4)
    jobs = [manager.create(p, s, ln) for p, s, ln in TRIPLES]
    # OOM with zero completed samples for the first 2 attempts:
    # 4 -> (OOM) -> 2 -> (OOM) -> 1 -> success (faults exhausted).
    faults.arm_oom_round(after_samples=0, times=2)
    batcher.drain_until_idle()

    shrinks = [e for e in batcher.events.list(500) if e["type"] == "batch_shrink"]
    sizes = [(e["from_batch_size"], e["to_batch_size"]) for e in shrinks[:2]]
    assert sizes == [(4, 2), (2, 1)]

    for job, triple in zip(jobs, TRIPLES):
        snap = manager.snapshot(job.id)
        assert snap["status"] == "succeeded"
        assert snap["published_tokens"] == solo_baselines[triple_key(triple)]


# ---------------------------------------------------------------------------
# Singleton still OOMs: only that order fails; others continue
# ---------------------------------------------------------------------------
def test_singleton_failure_is_isolated_and_resume_matches_baseline(solo_baselines):
    manager, faults, events, batcher = make_batcher(max_batch_size=4)

    poison = manager.create(*POISON_TRIPLE)
    bystanders = [manager.create(p, s, 8) for p, s, ln in TRIPLES[:2]]

    # Give the poisoned order 3 published tokens first.
    batcher.drain_until_idle(max_rounds=3)
    snap = manager.snapshot(poison.id)
    assert len(snap["published_tokens"]) == 3
    retained = list(snap["published_tokens"])

    faults.add_poison(poison.id)
    batcher.drain_until_idle()

    bad = manager.snapshot(poison.id)
    assert bad["status"] == "failed"
    assert bad["error_code"] == "out_of_memory_single"
    assert bad["published_tokens"] == retained  # still queryable

    for job in bystanders:
        assert manager.snapshot(job.id)["status"] == "succeeded"

    failed_events = [e for e in events.list(500) if e["type"] == "job_failed"]
    assert [e["job_id"] for e in failed_events] == [poison.id]

    # Memory recovers (clear fault) and the order resumes from published
    # tokens; final continuation is identical to the solo baseline.
    faults.remove_poison(poison.id)
    manager.resume(poison.id)
    batcher.drain_until_idle()

    recovered = manager.snapshot(poison.id)
    assert recovered["status"] == "succeeded"
    assert recovered["published_tokens"][:3] == retained
    assert recovered["published_tokens"] == solo_baselines[triple_key(POISON_TRIPLE)]
