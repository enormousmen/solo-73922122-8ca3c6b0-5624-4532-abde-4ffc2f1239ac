"""Stop markers, pending-tail staging, and OOM/resume equivalence.

These tests encode the stop-sequence contract:

* optional ``stop`` with <=4 markers of 1..8 in-vocab tokens;
* markers match the continuation only; first complete hit stops and the
  marker is excluded from the body;
* several markers completing on one step -> longest match truncates;
* ambiguous suffix is staged as a pending tail, still feeds inference and
  counts toward length, and is flushed once resolved / at the length cap;
* OOM-voided sampling moves neither body, pending tail nor position;
* singleton OOM + /resume reproduces the fault-free solo body AND reason.
"""
from __future__ import annotations

import time

import pytest
from fastapi.testclient import TestClient

import app.main as main
from app.batcher import Batcher
from app.faults import EventLog, FaultController
from app.jobs import JobManager
from app.model import FixedSmallLM
from app.stops import (
    MAX_STOP_SEQUENCES,
    StopSequenceError,
    classify_continuation,
    normalize_stops,
)

MODEL = FixedSmallLM()

# seed=555, prefix=[9,8,7,6] -> [12, 20, 19, 28, 19, 9, 13, 16]
TRIPLE = ([9, 8, 7, 6], 555, 8)
TOKENS = [12, 20, 19, 28, 19, 9, 13, 16]
MARKER = [28, 19, 9]
BODY_BEFORE_MARKER = [12, 20, 19]


def make_batcher(max_batch_size=4):
    manager = JobManager()
    faults = FaultController()
    events = EventLog()
    batcher = Batcher(
        manager=manager,
        model=MODEL,
        faults=faults,
        events=events,
        max_batch_size=max_batch_size,
        tick_seconds=0.01,
        linger_seconds=0.0,
    )
    return manager, faults, events, batcher


def solo_reference(prefix, seed, length, stops=None):
    manager, _, _, batcher = make_batcher(max_batch_size=1)
    job = manager.create(prefix, seed, length, stops=stops)
    batcher.drain_until_idle()
    snap = manager.snapshot(job.id)
    assert snap["status"] == "succeeded"
    return {
        "body": snap["published_tokens"],
        "finish_reason": snap["finish_reason"],
        "matched_stop": snap["matched_stop"],
        "sampled_count": snap["sampled_count"],
        "length": length,
    }


# ---------------------------------------------------------------------------
# normalize_stops validation
# ---------------------------------------------------------------------------
def test_normalize_accepts_none_empty_flat_and_nested():
    assert normalize_stops(None, 32) == ()
    assert normalize_stops([], 32) == ()
    assert normalize_stops([28, 19, 9], 32) == ((28, 19, 9),)
    assert normalize_stops([[28, 19], [9]], 32) == ((28, 19), (9,))
    # duplicate markers are de-duplicated
    assert normalize_stops([[9], [9]], 32) == ((9,),)


@pytest.mark.parametrize(
    "bad",
    [
        [[1] for _ in range(MAX_STOP_SEQUENCES + 1)],  # 5 markers
        [[]],                                  # zero-length marker
        [[1] * 9],                             # marker too long
        [[-1]],                                # negative token
        [[32]],                                # out of vocab (vocab=32)
        [[1.5]],                               # non-integer
        [["x"]],                               # string token
        "stop",                                # string payload
        [[True]],                              # bool is not a token id
        [1, [2]],                              # mixed flat/nested
    ],
)
def test_normalize_rejects_invalid_markers(bad):
    with pytest.raises(StopSequenceError):
        normalize_stops(bad, 32)


def test_every_marker_length_boundary_is_accepted():
    assert len(normalize_stops([[1]], 32)[0]) == 1
    assert len(normalize_stops([[1] * 8], 32)[0]) == 8


# ---------------------------------------------------------------------------
# classify_continuation pure state machine
# ---------------------------------------------------------------------------
def test_classify_no_stops_confirms_everything():
    r = classify_continuation([1, 2, 3], ())
    assert r.body_len == 3 and r.pending == () and not r.hit


def test_classify_stages_prefix_then_hits():
    stops = ((28, 19, 9),)
    r1 = classify_continuation(TOKENS[:4], stops)   # ...28
    assert r1.pending == (28,) and r1.body_len == 3
    r2 = classify_continuation(TOKENS[:5], stops)   # ...28,19
    assert r2.pending == (28, 19) and r2.body_len == 3
    r3 = classify_continuation(TOKENS[:6], stops)    # ...28,19,9
    assert r3.hit and r3.matched == (28, 19, 9) and r3.body_len == 3
    assert r3.pending == ()


def test_classify_mismatch_releases_full_tail():
    # pending [28,19], next token 7 (not 9) -> whole tail resolves as body.
    r = classify_continuation([12, 20, 19, 28, 19, 7], ((28, 19, 9),))
    assert not r.hit and r.pending == () and r.body_len == 6


def test_classify_longest_marker_wins_on_same_step():
    stops = ((9,), (19, 9), (28, 19, 9))
    r = classify_continuation(TOKENS[:6], stops)
    assert r.hit
    assert r.matched == (28, 19, 9)
    assert r.matched_index == 2
    assert r.body_len == 3  # both 28,19 removed as part of longest marker


def test_classify_short_marker_wins_when_longer_incomplete():
    # [28] is itself a complete marker even though [28,19,9] exists.
    r = classify_continuation(TOKENS[:4], ((28,), (28, 19, 9)))
    assert r.hit and r.matched == (28,) and r.body_len == 3


def test_classify_self_overlapping_marker_falls_back():
    # stop [1,2,1,3]; tail 1,2,1,2 does not complete it, but suffix [1,2]
    # is a prefix -> retain [1,2], release the earlier [1,2].
    r = classify_continuation([9, 1, 2, 1, 2], ((1, 2, 1, 3),))
    assert not r.hit
    assert r.pending == (1, 2)
    assert r.body_len == 3
    assert tuple([9, 1, 2, 1, 2][: r.body_len]) == (9, 1, 2)


# ---------------------------------------------------------------------------
# Solo runs through the real batcher
# ---------------------------------------------------------------------------
def test_solo_stop_excludes_marker_and_sets_reason():
    ref = solo_reference(*TRIPLE, stops=[MARKER])
    assert ref["body"] == BODY_BEFORE_MARKER
    assert ref["finish_reason"] == "stop"
    assert ref["matched_stop"] == MARKER
    # Six tokens were sampled incl. the marker [28,19,9]; the durable
    # sampling position keeps counting them even though body/pending hide it.
    assert ref["sampled_count"] == 6


def test_solo_single_token_stop_can_yield_empty_body():
    ref = solo_reference(*TRIPLE, stops=[[12]])
    assert ref["body"] == []
    assert ref["finish_reason"] == "stop"
    assert ref["matched_stop"] == [12]


def test_longest_match_truncates_published_body():
    # At sampled prefix [12,20,19,28], both [28] and [19,28] complete in the
    # same step; the longest removes 19 too -> published body [12,20].
    ref = solo_reference([9, 8, 7, 6], 555, 6, stops=[[28], [19, 28]])
    assert ref["body"] == [12, 20]
    assert ref["finish_reason"] == "stop"
    assert ref["matched_stop"] == [19, 28]

    # Nested triple ending in ...,28,19,9: the earlier 19 was already flushed
    # after the next token 28 mismatched [19,9], so the longest truncation of
    # the final hit leaves that first 19 in the body.
    ref2 = solo_reference(
        *TRIPLE, stops=[[9], [19, 9], [28, 19, 9]]
    )
    assert ref2["body"] == [12, 20, 19]
    assert ref2["matched_stop"] == [28, 19, 9]


def test_prefix_content_is_never_matched():
    # Marker [9,8] spans the prefix boundary / exists in prefix, but the
    # continuation must not be truncated by prefix-only matches.
    ref = solo_reference([9, 8, 7, 6], 555, 8, stops=[[9, 8]])
    assert ref["body"] == TOKENS
    assert ref["finish_reason"] == "length"


def test_length_cap_flushes_pending_tail():
    # length=4 samples [12,20,19,28]; 28 stages as prefix of [28,19,9],
    # then the cap releases it.
    ref = solo_reference([9, 8, 7, 6], 555, 4, stops=[MARKER])
    assert ref["body"] == [12, 20, 19, 28]
    assert ref["finish_reason"] == "length"
    assert ref["matched_stop"] is None


def test_no_stops_behaves_like_baseline():
    ref = solo_reference(*TRIPLE)
    assert ref["body"] == TOKENS
    assert ref["finish_reason"] == "length"


# ---------------------------------------------------------------------------
# Equivalence: solo vs batch vs OOM split vs poison + resume
# ---------------------------------------------------------------------------
STOP_MATRIX = [
    [[28, 19, 9]],
    [[9]],
    [[9], [19, 9], [28, 19, 9]],
    [[13, 16]],
    [[28]],
    [[7, 7, 7, 7, 7, 7, 7, 7]],  # never matches: pure length run
]


@pytest.mark.parametrize("stops", STOP_MATRIX)
def test_batched_oom_and_resume_match_solo(stops):
    reference = solo_reference(*TRIPLE, stops=stops)

    # --- batched (4 orders, same request 4x is fine) ---
    manager, _, _, batcher = make_batcher(max_batch_size=4)
    jobs = [manager.create(*TRIPLE, stops=stops) for _ in range(4)]
    batcher.drain_until_idle()
    for job in jobs:
        snap = manager.snapshot(job.id)
        assert snap["status"] == "succeeded"
        assert snap["published_tokens"] == reference["body"]
        assert snap["finish_reason"] == reference["finish_reason"]
        assert snap["matched_stop"] == reference["matched_stop"]

    # --- OOM after 2 samples of the very first attempt: split + retry ---
    manager, faults, _, batcher = make_batcher(max_batch_size=4)
    jobs = [manager.create(*TRIPLE, stops=stops) for _ in range(4)]
    faults.arm_oom_round(after_samples=2, times=1)
    batcher.drain_until_idle()
    for job in jobs:
        snap = manager.snapshot(job.id)
        assert snap["status"] == "succeeded"
        assert snap["published_tokens"] == reference["body"]
        assert snap["finish_reason"] == reference["finish_reason"]

    # --- singleton poison mid-flight, then clear + resume ---
    manager, faults, _, batcher = make_batcher(max_batch_size=4)
    job = manager.create(*TRIPLE, stops=stops)
    batcher.drain_until_idle(max_rounds=3)
    before = manager.snapshot(job.id)
    faults.add_poison(job.id)
    batcher.drain_until_idle()
    failed = manager.snapshot(job.id)
    assert failed["status"] == "failed"
    assert failed["error_code"] == "out_of_memory_single"
    # failure does not move anything
    assert failed["published_tokens"] == before["published_tokens"]
    assert failed["pending_tokens"] == before["pending_tokens"]
    assert failed["sampled_count"] == before["sampled_count"]

    faults.clear()
    manager.resume(job.id)
    batcher.drain_until_idle()
    resumed = manager.snapshot(job.id)
    assert resumed["status"] == "succeeded"
    assert resumed["published_tokens"] == reference["body"]
    assert resumed["finish_reason"] == reference["finish_reason"]
    assert resumed["matched_stop"] == reference["matched_stop"]


def test_voided_attempt_does_not_move_body_pending_or_position():
    manager, faults, events, batcher = make_batcher(max_batch_size=2)
    target = manager.create([9, 8, 7, 6], 555, 8, stops=[MARKER])
    other = manager.create([1, 2, 3, 4], 101, 8)

    # Commit 4 rounds: target sampled [12,20,19,28] -> pending [28].
    for _ in range(4):
        batch = manager.active_jobs(limit=2)
        batcher.run_round_with_recovery(batch)
    before = manager.snapshot(target.id)
    assert before["published_tokens"] == [12, 20, 19]
    assert before["pending_tokens"] == [28]
    assert before["sampled_count"] == 4

    # Next attempt samples target's 5th token then OOMs; the attempt is
    # voided before commit_round, so no state may move.
    faults.arm_oom_round(after_samples=1, times=1)
    with pytest.raises(MemoryError):
        batcher._attempt([target, other])

    after_void = manager.snapshot(target.id)
    assert after_void["published_tokens"] == [12, 20, 19]
    assert after_void["pending_tokens"] == [28]
    assert after_void["sampled_count"] == 4

    # Recovery commits the same token; pending grows to [28,19].
    batcher.run_round_with_recovery([target])
    after_retry = manager.snapshot(target.id)
    assert after_retry["pending_tokens"] == [28, 19]
    assert after_retry["sampled_count"] == 5


def test_step_aware_poison_waits_for_staged_tail_then_fails_and_resumes():
    manager, faults, _, batcher = make_batcher(max_batch_size=1)
    job = manager.create(*TRIPLE, stops=[MARKER])
    # Arm immediately, but only activate once 5 samples are committed.
    faults.add_poison(job.id, after_step=5)

    batcher.drain_until_idle()
    failed = manager.snapshot(job.id)
    assert failed["status"] == "failed"
    assert failed["error_code"] == "out_of_memory_single"
    assert failed["published_tokens"] == BODY_BEFORE_MARKER
    assert failed["pending_tokens"] == [28, 19]
    assert failed["sampled_count"] == 5

    faults.clear()
    manager.resume(job.id)
    batcher.drain_until_idle()
    done = manager.snapshot(job.id)
    assert done["status"] == "succeeded"
    assert done["published_tokens"] == BODY_BEFORE_MARKER
    assert done["finish_reason"] == "stop"
    assert done["matched_stop"] == MARKER


# ---------------------------------------------------------------------------
# HTTP end-to-end
# ---------------------------------------------------------------------------
@pytest.fixture
def client():
    main.manager = JobManager()
    main.events = EventLog()
    main.faults = FaultController()
    main.batcher = Batcher(
        manager=main.manager,
        model=main.model,
        faults=main.faults,
        events=main.events,
        max_batch_size=4,
        tick_seconds=0.02,
        linger_seconds=0.0,
    )
    with TestClient(main.app) as c:
        yield c
    main.batcher.stop()


def wait_status(client, job_id, terminal=("succeeded", "failed"), timeout=15.0):
    deadline = time.time() + timeout
    last = None
    while time.time() < deadline:
        r = client.get(f"/v1/jobs/{job_id}")
        assert r.status_code == 200
        last = r.json()
        if last["status"] in terminal:
            return last
        time.sleep(0.02)
    raise AssertionError(f"job {job_id} did not finish; last={last}")


@pytest.mark.parametrize(
    "stop_payload",
    [
        [[1] for _ in range(5)],
        [[]],
        [[1] * 9],
        [[-1]],
        [[32]],
        [["nope"]],
        "not-a-list",
        [1, [2]],
    ],
)
def test_http_rejects_invalid_stop_payloads(client, stop_payload):
    r = client.post(
        "/v1/completions",
        json={"prefix": [9, 8, 7, 6], "seed": 555, "length": 8, "stop": stop_payload},
    )
    assert r.status_code == 422, r.text


def test_http_accepts_bare_flat_marker_and_aliases(client):
    r = client.post(
        "/v1/completions",
        json={"prefix": [9, 8, 7, 6], "seed": 555, "length": 8, "stop": MARKER},
    )
    assert r.status_code == 200, r.text
    assert r.json()["stop_sequences"] == [MARKER]
    done = wait_status(client, r.json()["id"])
    assert done["status"] == "succeeded"
    assert done["published_tokens"] == BODY_BEFORE_MARKER
    assert done["finish_reason"] == "stop"
    assert done["matched_stop"] == MARKER

    # Alias spelling.
    r2 = client.post(
        "/v1/completions",
        json={
            "prefix": [9, 8, 7, 6],
            "seed": 555,
            "length": 8,
            "stop_sequences": [MARKER],
        },
    )
    assert r2.status_code == 200
    done2 = wait_status(client, r2.json()["id"])
    assert done2["published_tokens"] == BODY_BEFORE_MARKER


def test_http_length_finish_flushes_tail(client):
    r = client.post(
        "/v1/completions",
        json={"prefix": [9, 8, 7, 6], "seed": 555, "length": 4, "stop": [MARKER]},
    )
    done = wait_status(client, r.json()["id"])
    assert done["status"] == "succeeded"
    assert done["published_tokens"] == [12, 20, 19, 28]
    assert done["finish_reason"] == "length"
    assert done["pending_tokens"] == []


def test_http_staged_tail_singleton_oom_then_resume(client):
    # Fault-free reference through the same HTTP API.
    ref = client.post(
        "/v1/completions",
        json={"prefix": [9, 8, 7, 6], "seed": 555, "length": 8, "stop": [MARKER]},
    )
    reference = wait_status(client, ref.json()["id"])
    assert reference["finish_reason"] == "stop"
    assert reference["published_tokens"] == BODY_BEFORE_MARKER

    # Target job: arm step-aware poison immediately.
    r = client.post(
        "/v1/completions",
        json={"prefix": [9, 8, 7, 6], "seed": 555, "length": 8, "stop": [MARKER]},
    )
    job_id = r.json()["id"]
    armed = client.post(
        "/admin/faults/poison",
        json={"job_id": job_id, "after_step": 5},
    )
    assert armed.status_code == 201

    failed = wait_status(client, job_id, terminal=("failed",))
    assert failed["status"] == "failed"
    assert failed["error_code"] == "out_of_memory_single"
    # The last successful commit's body + pending tail + position survive.
    assert failed["published_tokens"] == BODY_BEFORE_MARKER
    assert failed["pending_tokens"] == [28, 19]
    assert failed["sampled_count"] == 5

    assert client.delete("/admin/faults").status_code == 200
    resumed = client.post(f"/v1/jobs/{job_id}/resume")
    assert resumed.status_code == 200
    done = wait_status(client, job_id)
    assert done["status"] == "succeeded"
    assert done["published_tokens"] == reference["published_tokens"]
    assert done["finish_reason"] == reference["finish_reason"]
    assert done["matched_stop"] == reference["matched_stop"]
