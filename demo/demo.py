#!/usr/bin/env python3
"""End-to-end API demo for the memory-safe batched continuation service.

Scenarios
----------
1. Solo runs establish token-for-token baselines.
2. Four identical-style requests submitted together run in one batch and must
   reproduce the solo continuations exactly.
3. A fault injects OOM after 2 samples of a round: the partial sampling is
   discarded, the batch shrinks 4 -> 2 and retries; already published tokens
   stay queryable; final continuations still match solo.
4. A "poisoned" order fails only after shrinking to batch size 1; other orders
   continue. Clearing the memory fault and calling /resume continues from the
   last published token and reproduces the solo continuation exactly.

Stdlib only so it can run on the host or in the compose ``demo`` service.

    python demo/demo.py
    BASE_URL=http://127.0.0.1:8000 python demo/demo.py
"""
from __future__ import annotations

import json
import os
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

BASE_URL = os.environ.get("BASE_URL", "http://127.0.0.1:8000").rstrip("/")
POLL_INTERVAL = float(os.environ.get("POLL_INTERVAL", "0.2"))
WAIT_TIMEOUT = float(os.environ.get("WAIT_TIMEOUT", "60"))

# (prefix, seed, length)
CASES = [
    ([1, 2, 3, 4], 101, 10),
    ([7, 7, 9, 12, 20], 202, 10),
    ([31, 0, 15, 15, 8, 2], 303, 10),
    ([5, 6, 7, 8, 9, 10, 11, 12, 13], 404, 10),
]
POISON_CASE = ([9, 8, 7, 6], 555, 8)

PASS = "PASS"
FAIL = "FAIL"
checks: list[tuple[str, bool, str]] = []


def record(name: str, ok: bool, detail: str = "") -> bool:
    checks.append((name, ok, detail))
    print(f"  [{PASS if ok else FAIL}] {name}" + (f" -- {detail}" if detail else ""))
    return ok


def banner(title: str) -> None:
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


def request(method: str, path: str, body=None, quiet: bool = False):
    url = BASE_URL + path
    data = json.dumps(body).encode() if body is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    if not quiet:
        body_txt = f"  body={json.dumps(body, ensure_ascii=False)}" if body is not None else ""
        print(f"\n--> {method} {path}{body_txt}")
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            payload = json.loads(resp.read().decode())
            if not quiet:
                print(f"<-- {resp.status} {json.dumps(payload, ensure_ascii=False)[:600]}")
            return resp.status, payload
    except urllib.error.HTTPError as exc:
        payload = json.loads(exc.read().decode())
        if not quiet:
            print(f"<-- {exc.code} {json.dumps(payload, ensure_ascii=False)[:600]}")
        return exc.code, payload


def wait_health() -> None:
    deadline = time.time() + WAIT_TIMEOUT
    last_err = None
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(BASE_URL + "/healthz", timeout=3) as resp:
                if resp.status == 200:
                    print(f"service healthy at {BASE_URL}")
                    return
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            time.sleep(0.5)
    raise SystemExit(f"service at {BASE_URL} not reachable: {last_err}")


def wait_job(job_id: str, terminal=("succeeded", "failed")) -> dict:
    deadline = time.time() + WAIT_TIMEOUT
    last = None
    while time.time() < deadline:
        _, job = request("GET", f"/v1/jobs/{job_id}", quiet=True)
        last = job
        if job["status"] in terminal:
            return job
        time.sleep(POLL_INTERVAL)
    raise TimeoutError(f"job {job_id} did not finish: {last}")


def submit(case) -> str:
    prefix, seed, length = case
    _, job = request(
        "POST",
        "/v1/completions",
        {"prefix": prefix, "seed": seed, "length": length},
    )
    return job["id"]


def submit_concurrent(cases) -> list[str]:
    with ThreadPoolExecutor(max_workers=len(cases)) as pool:
        return list(pool.map(submit, cases))


def wait_min_progress(job_ids: list[str], minimum: int) -> list[dict]:
    deadline = time.time() + WAIT_TIMEOUT
    snaps = []
    while time.time() < deadline:
        snaps = [request("GET", f"/v1/jobs/{jid}", quiet=True)[1] for jid in job_ids]
        if all(s["progress"]["published"] >= minimum for s in snaps):
            return snaps
        time.sleep(POLL_INTERVAL)
    raise TimeoutError(f"jobs did not all reach progress>={minimum}: {snaps}")


def wait_event(event_type: str, after_seq: int = 0, timeout: float = 15.0) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        _, payload = request("GET", "/v1/events?limit=500", quiet=True)
        for ev in payload["events"]:
            if ev["seq"] > after_seq and ev["type"] == event_type:
                return ev
        time.sleep(POLL_INTERVAL)
    raise TimeoutError(f"event {event_type} after seq {after_seq} not seen")


def last_event_seq() -> int:
    _, payload = request("GET", "/v1/events?limit=1", quiet=True)
    events = payload["events"]
    return events[-1]["seq"] if events else 0


def tokens_of(job_id: str) -> list[int]:
    return request("GET", f"/v1/jobs/{job_id}", quiet=True)[1]["published_tokens"]


def main() -> int:
    wait_health()
    _, info = request("GET", "/v1/model")
    print(f"model: {info['version']} params={info['param_count']} "
          f"weights_sha256={info['weights_sha256'][:16]}...")

    # ------------------------------------------------------------------
    banner("场景 1/5: 单跑建立逐 token 基线 (solo baselines)")
    baselines: dict[tuple, list[int]] = {}
    for case in CASES + [POISON_CASE]:
        jid = submit(case)
        job = wait_job(jid)
        key = (tuple(case[0]), case[1], case[2])
        baselines[key] = job["published_tokens"]
        print(f"  solo seed={case[1]:>3} job={jid} tokens={job['published_tokens']}")
        record(f"solo {case[1]} completed", job["status"] == "succeeded")

    # ------------------------------------------------------------------
    banner("场景 2/5: 四单同时提交 -> 合批运行，结果必须与单跑一致")
    batch_ids = submit_concurrent(CASES)
    print(f"submitted batch jobs: {batch_ids}")
    batch_jobs = [wait_job(jid) for jid in batch_ids]
    for case, job in zip(CASES, batch_jobs):
        key = (tuple(case[0]), case[1], case[2])
        ok = job["published_tokens"] == baselines[key]
        record(
            f"batched seed={case[1]} matches solo",
            ok and job["status"] == "succeeded",
            f"tokens={job['published_tokens']}",
        )
    _, stats = request("GET", "/v1/stats")
    print(f"  committed batch-size histogram: "
          f"{stats['batch_size_committed_counts']}")

    # ------------------------------------------------------------------
    banner("场景 3/5: 一轮抽样完成 2 单后注入 OOM -> 作废本轮 + 4 缩 2 重试")
    oom_ids = submit_concurrent(CASES)
    print(f"submitted OOM-demo jobs: {oom_ids}")

    # Let a few tokens publish normally first, so we can show they survive.
    early = wait_min_progress(oom_ids, minimum=3)
    before_tokens = {s["id"]: list(s["published_tokens"]) for s in early}
    demo_id = oom_ids[0]
    print(f"\nOOM 前 job {demo_id} 已公布: {before_tokens[demo_id]}")

    seq = last_event_seq()
    code, _ = request(
        "POST", "/admin/faults/oom-round", {"after_samples": 2, "times": 1}
    )
    record("fault armed (2 samples then OOM)", code == 201)

    oom_ev = wait_event("round_oom", after_seq=seq)
    print("\n捕获 round_oom 事件:")
    print(json.dumps(oom_ev, ensure_ascii=False, indent=2)[:1400])
    shrink_ev = wait_event("batch_shrink", after_seq=oom_ev["seq"] - 1)
    print("\n捕获 batch_shrink 事件:")
    print(json.dumps(shrink_ev, ensure_ascii=False, indent=2))
    record("OOM round recorded with 2 completed/voided samples",
           oom_ev["completed_samples"] == 2 and len(oom_ev["discarded_samples"]) == 2)
    record("batch shrank 4 -> 2",
           shrink_ev["from_batch_size"] == 4 and shrink_ev["to_batch_size"] == 2)

    after_oom_tokens = tokens_of(demo_id)
    record(
        "already-published tokens still queryable and unchanged",
        after_oom_tokens[: len(before_tokens[demo_id])] == before_tokens[demo_id],
        f"before={before_tokens[demo_id]} after_prefix="
        f"{after_oom_tokens[:len(before_tokens[demo_id])]}",
    )

    oom_jobs = [wait_job(jid) for jid in oom_ids]
    all_match = True
    for case, job in zip(CASES, oom_jobs):
        key = (tuple(case[0]), case[1], case[2])
        ok = job["status"] == "succeeded" and job["published_tokens"] == baselines[key]
        all_match &= ok
        record(f"post-OOM seed={case[1]} matches solo", ok,
               f"oom_count={job['oom_count']} tokens={job['published_tokens']}")
    record("all split-recovery continuations token-identical", all_match)

    # ------------------------------------------------------------------
    banner("场景 4/5: 缩到单条仍 OOM -> 只失败该单；清故障后续跑一致")
    poison_id = submit(POISON_CASE)
    snap = wait_min_progress([poison_id], minimum=3)[0]
    retained = list(snap["published_tokens"])
    print(f"poison job {poison_id} pre-published tokens: {retained}")

    code, _ = request("POST", "/admin/faults/poison", {"job_id": poison_id})
    record("poison fault armed for one job", code == 201)

    bystander_ids = submit_concurrent(CASES[:2])
    print(f"bystander jobs: {bystander_ids}")

    bad = wait_job(poison_id, terminal=("failed",))
    print(f"\npoison job terminal state: status={bad['status']} "
          f"code={bad['error_code']} error={bad['error']}")
    record("poison job failed only at singleton",
           bad["status"] == "failed" and bad["error_code"] == "out_of_memory_single")
    record("failed job's published continuation retained",
           bad["published_tokens"] == retained)

    bystanders = [wait_job(jid) for jid in bystander_ids]
    record("other requests continue and succeed",
           all(j["status"] == "succeeded" for j in bystanders),
           f"{[j['id'] for j in bystanders]}")

    # Fault still present -> resume fails again, proving the guard.
    request("POST", f"/v1/jobs/{poison_id}/resume")
    again = wait_job(poison_id, terminal=("failed",))
    record("resume while memory still broken fails again", again["status"] == "failed")

    code, _ = request("DELETE", "/admin/faults")
    record("memory pressure cleared (faults deleted)", code == 200)
    code, resumed = request("POST", f"/v1/jobs/{poison_id}/resume")
    record("resume accepted after recovery", code == 200 and resumed["status"] == "queued")

    recovered = wait_job(poison_id)
    pkey = (tuple(POISON_CASE[0]), POISON_CASE[1], POISON_CASE[2])
    record("resumed prefix equals retained tokens",
           recovered["published_tokens"][: len(retained)] == retained)
    record("resumed full continuation token-identical to solo",
           recovered["status"] == "succeeded"
           and recovered["published_tokens"] == baselines[pkey],
           f"tokens={recovered['published_tokens']}")

    # ------------------------------------------------------------------
    banner("场景 5/5: 暂存结束标记尾部 -> 单条 OOM -> 原 /resume 续跑命中标记")
    # Same deterministic triple as POISON_CASE; its no-stop baseline is
    # [12,20,19,28,19,9,13,16].  Marker [28,19,9] stages [28] then [28,19]
    # before the would-be completing token 9.
    stop_marker = [28, 19, 9]
    stop_body = baselines[pkey][:3]          # [12, 20, 19]
    staged_tail = baselines[pkey][3:5]       # [28, 19]
    staged_position = 5

    _, ref_stop_job = request(
        "POST",
        "/v1/completions",
        {
            "prefix": POISON_CASE[0],
            "seed": POISON_CASE[1],
            "length": POISON_CASE[2],
            "stop": [stop_marker],
        },
    )
    ref_stop = wait_job(ref_stop_job["id"])
    record("fault-free stop run ends with finish_reason=stop",
           ref_stop["status"] == "succeeded"
           and ref_stop.get("finish_reason") == "stop",
           f"body={ref_stop['published_tokens']} reason={ref_stop.get('finish_reason')}")
    record("fault-free stop body excludes the marker",
           ref_stop["published_tokens"] == stop_body
           and ref_stop.get("matched_stop") == stop_marker,
           f"expected {stop_body}")

    _, staged_job = request(
        "POST",
        "/v1/completions",
        {
            "prefix": POISON_CASE[0],
            "seed": POISON_CASE[1],
            "length": POISON_CASE[2],
            "stop": [stop_marker],
        },
    )
    staged_id = staged_job["id"]

    # Arm immediately but activate only after 5 committed samples, so the
    # pending tail [28,19] is durably staged before MemoryError is raised.
    code, _ = request(
        "POST",
        "/admin/faults/poison",
        {"job_id": staged_id, "after_step": staged_position},
    )
    record("step-aware poison armed (after_step=5)", code == 201)

    saw_live_tail = False
    deadline = time.time() + 15
    while time.time() < deadline:
        live = request("GET", f"/v1/jobs/{staged_id}", quiet=True)[1]
        if live.get("pending_tokens") == staged_tail:
            saw_live_tail = True
            print("\n捕获运行中的暂存尾部 (published 正文之外的 pending_tokens):")
            request("GET", f"/v1/jobs/{staged_id}")
            break
        if live["status"] == "failed":
            break
        time.sleep(0.05)
    # NOTE: we do not hard-fail purely on missing the short live window under
    # very fast tick settings; the failed snapshot deterministically retains
    # the same pending tail and is asserted below.

    staged_failed = wait_job(staged_id, terminal=("failed",))
    print("\n暂存尾部后单条 OOM 的失败快照:")
    print(json.dumps(staged_failed, ensure_ascii=False, indent=2)[:1600])
    record("pending tail [28,19] staged and queryable "
           + ("(caught live between rounds)" if saw_live_tail
              else "(preserved on failed snapshot)"),
           saw_live_tail or staged_failed.get("pending_tokens") == staged_tail,
           str(staged_failed.get("pending_tokens")))
    record("staged-tail job failed as out_of_memory_single",
           staged_failed["status"] == "failed"
           and staged_failed["error_code"] == "out_of_memory_single")
    record("OOM 未推进正文: published == [12,20,19]",
           staged_failed["published_tokens"] == stop_body,
           str(staged_failed["published_tokens"]))
    record("最后一轮的待定尾部 [28,19] 保留",
           staged_failed.get("pending_tokens") == staged_tail,
           str(staged_failed.get("pending_tokens")))
    record("抽样位置停在 5 (正文3 + 尾部2)",
           staged_failed.get("sampled_count") == staged_position,
           str(staged_failed.get("sampled_count")))

    code, _ = request("DELETE", "/admin/faults")
    record("memory recovered (faults cleared)", code == 200)
    code, resume_snap = request("POST", f"/v1/jobs/{staged_id}/resume")
    record("original /resume requeues from saved position + pending tail",
           code == 200 and resume_snap["status"] == "queued"
           and resume_snap.get("pending_tokens") == staged_tail
           and resume_snap.get("sampled_count") == staged_position,
           f"pending={resume_snap.get('pending_tokens')} "
           f"sampled={resume_snap.get('sampled_count')}")

    staged_done = wait_job(staged_id)
    record("resumed run hits marker and stops",
           staged_done["status"] == "succeeded"
           and staged_done.get("finish_reason") == "stop"
           and staged_done.get("matched_stop") == stop_marker,
           f"reason={staged_done.get('finish_reason')} "
           f"matched={staged_done.get('matched_stop')}")
    record("resumed body + reason identical to fault-free stop solo run",
           staged_done["published_tokens"] == ref_stop["published_tokens"] == stop_body
           and staged_done.get("finish_reason") == ref_stop.get("finish_reason"),
           f"body={staged_done['published_tokens']}")

    # ------------------------------------------------------------------
    banner("汇总")
    failed = [c for c in checks if not c[1]]
    for name, ok, detail in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
    print(f"\n{len(checks) - len(failed)}/{len(checks)} checks passed")
    if failed:
        print(f"{len(failed)} CHECK(S) FAILED")
        return 1
    print("ALL KEY SCENARIOS VERIFIED -- 单跑/合批/拆批恢复/暂存尾部续跑逐 token 一致")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:  # noqa: BLE001
        print(f"\nDEMO ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(2)
