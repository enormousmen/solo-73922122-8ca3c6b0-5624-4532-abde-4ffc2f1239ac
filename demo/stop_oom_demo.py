#!/usr/bin/env python3
"""Focused API demo: staged stop-marker tail -> singleton OOM -> /resume.

Scenario (all token ids come from the built-in 32-token vocab)
--------------------------------------------------------------
Request:  prefix=[9,8,7,6], seed=555, length=8, stop=[[28,19,9]]
Deterministic solo continuation: [12,20,19,28,19,9,13,16].

Round by round with the marker [28,19,9]:

* [12,20,19]      -> confirmed body, published;
* token 28        -> "[28]"   is a prefix of the marker  -> staged/pending;
* token 19        -> "[28,19]" still a marker prefix     -> stays staged;
* next token (9)  -> would complete the marker.

This demo arms a step-aware poison fault (``after_step=5``) immediately after
submitting.  The fault stays dormant while the first five samples commit, so
the job durably reaches published=[12,20,19] + pending=[28,19], and only then
raises MemoryError.  The batch shrinks to 1, the order fails
(``out_of_memory_single``) with body/pending/position retained.  Clearing the
fault (memory recovered) and calling the original /resume endpoint continues
at sampling position 5 with [28,19] still in context, draws token 9, hits the
marker and finishes with finish_reason="stop" and body [12,20,19] -- identical
to a fault-free solo run with the same stop marker.

Stdlib only:
    python3 demo/stop_oom_demo.py
    BASE_URL=http://127.0.0.1:8000 python3 demo/stop_oom_demo.py
"""
from __future__ import annotations

import json
import os
import sys
import time
import urllib.error
import urllib.request

BASE_URL = os.environ.get("BASE_URL", "http://127.0.0.1:8000").rstrip("/")
POLL_INTERVAL = float(os.environ.get("POLL_INTERVAL", "0.05"))
WAIT_TIMEOUT = float(os.environ.get("WAIT_TIMEOUT", "60"))

PREFIX = [9, 8, 7, 6]
SEED = 555
LENGTH = 8
STOP = [[28, 19, 9]]
EXPECTED_BODY = [12, 20, 19]
EXPECTED_PENDING = [28, 19]
EXPECTED_SAMPLED = 5

failures: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f" -- {detail}" if detail else ""))
    if not ok:
        failures.append(name)


def request(method: str, path: str, body=None, quiet: bool = False):
    url = BASE_URL + path
    data = json.dumps(body).encode() if body is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    if not quiet:
        body_txt = f"\n        body={json.dumps(body)}" if body is not None else ""
        print(f"\n--> {method} {path}{body_txt}")
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            payload = json.loads(resp.read().decode())
            if not quiet:
                print(f"<-- {resp.status} "
                      f"{json.dumps(payload, ensure_ascii=False)[:1200]}")
            return resp.status, payload
    except urllib.error.HTTPError as exc:
        payload = json.loads(exc.read().decode())
        if not quiet:
            print(f"<-- {exc.code} "
                  f"{json.dumps(payload, ensure_ascii=False)[:1200]}")
        return exc.code, payload


def wait_health() -> None:
    deadline = time.time() + WAIT_TIMEOUT
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(BASE_URL + "/healthz", timeout=3) as resp:
                if resp.status == 200:
                    print(f"service healthy at {BASE_URL}")
                    return
        except Exception:
            time.sleep(0.4)
    raise SystemExit(f"service at {BASE_URL} not reachable")


def poll(job_id: str):
    _, snap = request("GET", f"/v1/jobs/{job_id}", quiet=True)
    return snap


# Demonstrates the caller contract: keep a client-side body and append only
# the newly published suffix of each poll.  Published body is append-only and
# never contains the staged pending tail or a completed marker.
client_body: list[int] = []


def append_new_tokens(snap: dict) -> list[int]:
    published = snap.get("published_tokens", [])
    new_tokens = published[len(client_body):]
    # The server list must always extend what the caller already appended.
    if published[: len(client_body)] != client_body:
        raise AssertionError("published body was retracted/rewritten")
    client_body.extend(new_tokens)
    return new_tokens


def wait_terminal(job_id: str, terminal=("succeeded", "failed")) -> dict:
    deadline = time.time() + WAIT_TIMEOUT
    last = None
    while time.time() < deadline:
        last = poll(job_id)
        if last["status"] in terminal:
            return last
        time.sleep(POLL_INTERVAL)
    raise TimeoutError(f"job {job_id} did not reach {terminal}: {last}")


def main() -> int:
    wait_health()

    print("\n=== 1) Fault-free reference run with stop=[[28,19,9]] ===")
    _, ref_job = request(
        "POST",
        "/v1/completions",
        {
            "prefix": PREFIX, "seed": SEED, "length": LENGTH, "stop": STOP,
        },
    )
    ref = wait_terminal(ref_job["id"])
    check("reference finish_reason=stop", ref.get("finish_reason") == "stop",
          str(ref.get("finish_reason")))
    check("reference body excludes marker",
          ref.get("published_tokens") == EXPECTED_BODY,
          str(ref.get("published_tokens")))

    print("\n=== 2) Target job + arm poison after 5 committed samples ===")
    _, job = request(
        "POST",
        "/v1/completions",
        {"prefix": PREFIX, "seed": SEED, "length": LENGTH, "stop": STOP},
    )
    job_id = job["id"]
    _, armed = request(
        "POST",
        "/admin/faults/poison",
        {"job_id": job_id, "after_step": EXPECTED_SAMPLED},
    )
    check("step-aware poison armed", armed.get("armed") is True)

    # Best-effort live observation of the running staged tail.  The hard
    # guarantee is checked on the failed snapshot below, which retains it.
    saw_live_pending = False
    deadline = time.time() + 10
    while time.time() < deadline:
        snap = poll(job_id)
        append_new_tokens(snap)
        if snap.get("pending_tokens") == EXPECTED_PENDING:
            saw_live_pending = True
            print("\n(live poll caught the staged tail before OOM)")
            request("GET", f"/v1/jobs/{job_id}")
            break
        if snap["status"] == "failed":
            break
        time.sleep(POLL_INTERVAL)
    print(f"live staged-tail observation: {saw_live_pending}")

    print("\n=== 3) Singleton OOM: job failed, body + pending tail retained ===")
    failed = wait_terminal(job_id, terminal=("failed",))
    appended = append_new_tokens(failed)
    if appended:
        print(f"caller appended catch-up tokens this poll: {appended}")
    request("GET", f"/v1/jobs/{job_id}")  # print the authoritative snapshot
    check("status=failed", failed["status"] == "failed", failed["status"])
    check("error_code=out_of_memory_single",
          failed.get("error_code") == "out_of_memory_single",
          str(failed.get("error_code")))
    check("caller-appended body equals confirmed body [12,20,19]",
          client_body == failed.get("published_tokens") == EXPECTED_BODY,
          f"caller={client_body}")
    check("pending tail [28,19] retained after voided split/OOM",
          failed.get("pending_tokens") == EXPECTED_PENDING,
          str(failed.get("pending_tokens")))
    check("sampling position stays 5",
          failed.get("sampled_count") == EXPECTED_SAMPLED,
          str(failed.get("sampled_count")))
    check("staged tokens count toward length budget",
          failed["progress"]["remaining_to_sample"] == LENGTH - EXPECTED_SAMPLED,
          str(failed.get("progress")))

    print("\n=== 4) Memory recovers (DELETE faults), then original /resume ===")
    code, cleared = request("DELETE", "/admin/faults")
    check("faults cleared", code == 200 and cleared.get("cleared") is True)

    code, resumed = request("POST", f"/v1/jobs/{job_id}/resume")
    check("resume accepted and requeued",
          code == 200 and resumed["status"] == "queued",
          f"{code} {resumed.get('status')}")
    check("resume response still carries pending tail",
          resumed.get("pending_tokens") == EXPECTED_PENDING,
          str(resumed.get("pending_tokens")))
    check("resume continues at sampling position 5",
          resumed.get("sampled_count") == EXPECTED_SAMPLED,
          str(resumed.get("sampled_count")))

    done = wait_terminal(job_id)
    final_new = append_new_tokens(done)
    if final_new:
        print(f"caller appended after resume: {final_new}")
    request("GET", f"/v1/jobs/{job_id}")
    check("resumed job succeeded", done["status"] == "succeeded", done["status"])
    check("caller body built by appending polled tokens == [12,20,19]",
          client_body == EXPECTED_BODY, f"caller={client_body}")
    check("final body == fault-free solo body",
          done.get("published_tokens") == ref.get("published_tokens") == EXPECTED_BODY,
          str(done.get("published_tokens")))
    check("final finish_reason == fault-free solo reason ('stop')",
          done.get("finish_reason") == ref.get("finish_reason") == "stop",
          str(done.get("finish_reason")))
    check("matched marker reported as [28,19,9]",
          done.get("matched_stop") == [28, 19, 9],
          str(done.get("matched_stop")))
    check("pending tail cleared after marker hit",
          done.get("pending_tokens") == [])

    print("\n" + "=" * 72)
    if failures:
        print(f"FAILED: {len(failures)} check(s): {failures}")
        return 1
    print("ALL CHECKS PASSED -- staged tail survived singleton OOM and resume "
          "matches solo")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:  # noqa: BLE001
        print(f"\nDEMO ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(2)
