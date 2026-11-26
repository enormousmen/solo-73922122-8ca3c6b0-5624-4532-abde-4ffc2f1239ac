"""HTTP end-to-end tests through FastAPI TestClient + real background batcher."""
from __future__ import annotations

import time

import pytest
from fastapi.testclient import TestClient

import app.main as main
from app.batcher import Batcher
from app.faults import EventLog, FaultController
from app.jobs import JobManager

SOLO_TRIPLES = [
    ([1, 2, 3, 4], 101, 8),
    ([7, 7, 9, 12, 20], 202, 8),
    ([31, 0, 15, 15, 8, 2], 303, 8),
    ([5, 6, 7, 8, 9, 10, 11, 12, 13], 404, 8),
]


@pytest.fixture
def client():
    # Fresh globals per test; the lifespan resolves the `batcher` global at
    # startup, so replacing module globals is enough.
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
        time.sleep(0.03)
    raise AssertionError(f"job {job_id} did not reach {terminal}; last={last}")


def solo_tokens(triple):
    prefix, seed, length = triple
    manager = JobManager()
    batcher = Batcher(manager=manager, model=main.model, max_batch_size=1)
    job = manager.create(prefix, seed, length)
    batcher.drain_until_idle()
    return manager.snapshot(job.id)["published_tokens"]


def test_health_and_root(client):
    assert client.get("/healthz").json() == {"status": "ok"}
    root = client.get("/").json()
    assert "/v1/completions" in root["endpoints"]["submit"]
    info = client.get("/v1/model").json()
    assert info["vocab_size"] == 32
    assert len(info["weights_sha256"]) == 64


@pytest.mark.parametrize(
    "payload",
    [
        {"prefix": [1], "seed": 1, "length": 0},
        {"prefix": [1], "seed": 1, "length": -3},
        {"prefix": [1], "seed": 1, "length": 513},
        {"prefix": [1, -1], "seed": 1, "length": 4},
        {"prefix": [1], "seed": 10**40, "length": 4},
        {"prefix": "not-a-list", "seed": 1, "length": 4},
        {"prefix": [1], "length": 4},
    ],
)
def test_validation_rejects_bad_requests(client, payload):
    r = client.post("/v1/completions", json=payload)
    assert r.status_code == 422


def test_permissive_inputs_and_field_aliases(client):
    # Empty prefix, out-of-internal-vocab token ids and negative seeds are
    # all accepted and stay deterministic.
    r = client.post(
        "/v1/completions",
        json={"prefix": [], "seed": -123, "length": 5},
    )
    assert r.status_code == 200
    jid = r.json()["id"]
    done = wait_status(client, jid)
    assert done["status"] == "succeeded"
    assert len(done["published_tokens"]) == 5
    assert done["tokens"] == done["published_tokens"]

    # Common alternative field names work via AliasChoices.
    r2 = client.post(
        "/v1/completions",
        json={"prefix_tokens": [1, 99, 10_000], "sampling_seed": 7, "max_new_tokens": 4},
    )
    assert r2.status_code == 200
    done2 = wait_status(client, r2.json()["id"])
    assert done2["status"] == "succeeded"
    assert done2["prefix"] == [1, 99, 10_000]
    assert len(done2["tokens"]) == 4

    # Item alias path works.
    assert client.get(f"/v1/completions/{jid}").status_code == 200


def test_unknown_job_404_and_resume_conflict(client):
    assert client.get("/v1/jobs/nope").status_code == 404
    assert client.post("/v1/jobs/nope/resume").status_code == 404

    r = client.post(
        "/v1/completions", json={"prefix": [1, 2], "seed": 7, "length": 4}
    )
    job_id = r.json()["id"]
    done = wait_status(client, job_id)
    assert done["status"] == "succeeded"
    assert len(done["published_tokens"]) == 4
    conflict = client.post(f"/v1/jobs/{job_id}/resume")
    assert conflict.status_code == 409


def test_http_batch_oom_recovery_matches_solo(client):
    baselines = [solo_tokens(t) for t in SOLO_TRIPLES]

    # Arm first: once an attempt has completed 2 samples, OOM (one shot).
    armed = client.post("/admin/faults/oom-round", json={"after_samples": 2, "times": 1})
    assert armed.status_code == 201

    ids = []
    for prefix, seed, length in SOLO_TRIPLES:
        r = client.post(
            "/v1/completions",
            json={"prefix": prefix, "seed": seed, "length": length},
        )
        assert r.status_code == 200
        ids.append(r.json()["id"])

    finals = [wait_status(client, jid) for jid in ids]
    for final, baseline in zip(finals, baselines):
        assert final["status"] == "succeeded"
        assert final["published_tokens"] == baseline

    ev = client.get("/v1/events?limit=200").json()["events"]
    kinds = [e["type"] for e in ev]
    assert "round_oom" in kinds
    assert "batch_shrink" in kinds
    oom = next(e for e in ev if e["type"] == "round_oom")
    assert oom["completed_samples"] == 2
    assert len(oom["discarded_samples"]) == 2
    assert oom["batch_size"] >= 2

    stats = client.get("/v1/stats").json()["counters"]
    assert stats["oom_events"] >= 1
    assert stats["jobs_failed_oom"] == 0


def test_http_poison_singleton_failure_then_resume(client):
    triple = ([9, 8, 7, 6], 555, 8)
    baseline = solo_tokens(triple)

    r = client.post(
        "/v1/completions",
        json={"prefix": triple[0], "seed": triple[1], "length": triple[2]},
    )
    poison_id = r.json()["id"]

    # Let it publish a few tokens, then poison it.
    deadline = time.time() + 5
    while time.time() < deadline:
        snap = client.get(f"/v1/jobs/{poison_id}").json()
        if snap["progress"]["published"] >= 3:
            break
        time.sleep(0.02)
    retained = snap["published_tokens"]
    assert len(retained) == 3

    assert client.post("/admin/faults/poison", json={"job_id": poison_id}).status_code == 201

    # Bystander requests keep working.
    bystander_ids = []
    for p, s, ln in SOLO_TRIPLES[:2]:
        bystander_ids.append(
            client.post(
                "/v1/completions", json={"prefix": p, "seed": s, "length": ln}
            ).json()["id"]
        )

    bad = wait_status(client, poison_id, terminal=("failed",))
    assert bad["status"] == "failed"
    assert bad["error_code"] == "out_of_memory_single"
    assert bad["published_tokens"] == retained

    for jid in bystander_ids:
        assert wait_status(client, jid)["status"] == "succeeded"

    # Fault still armed -> resume fails again; clear -> resume succeeds and
    # the full continuation matches the solo baseline token-for-token.
    again = client.post(f"/v1/jobs/{poison_id}/resume")
    assert again.status_code == 200
    bad2 = wait_status(client, poison_id, terminal=("failed",))
    assert bad2["status"] == "failed"

    client.delete("/admin/faults")
    resumed = client.post(f"/v1/jobs/{poison_id}/resume")
    assert resumed.status_code == 200
    final = wait_status(client, poison_id)
    assert final["status"] == "succeeded"
    assert final["published_tokens"][:3] == retained
    assert final["published_tokens"] == baseline
