"""Prefill process (Flask service on port 8001).

Runs the same deterministic model as the decode process. A background worker
thread advances prompts one token at a time; one token of one job is one
**prefill model step**.  Interactive jobs may arrive with a first-token
promise: "the first token must be ready within at most S prefill steps,
counting a step that is already being computed, no matter which job owns it".

Admission control and scheduling are analytic (EDF cumulative-work test): the
scheduler only looks at the distinct promised deadline steps and sums the
remaining prompt work due by each of them.  It never builds a per-step
timetable and never dry-runs a schedule.

  * A new interactive job is accepted only if every existing promise *and*
    the new promise still hold under that test; otherwise it is rejected with
    an explanation of the conflicting deadline(s).
  * Ordinary (background) jobs have no promise.  They run in submission order
    whenever the next step can be spent on them without endangering any
    promise.
  * Pausing an interactive job releases its promise.  Resuming it re-applies
    with the *remaining* prompt tokens and the *original* step cap; if that
    application fails the job stays paused.

Jobs without ``max_wait_steps`` keep the original background behavior.
"""
from __future__ import annotations

import os
import threading
import time

from flask import Flask, jsonify, request

from model import (
    greedy_id,
    kv_body_bytes,
    load_weights,
    new_cache,
    serialize_kv_slice,
    step,
)
from scheduling import (
    Inflight,
    Promise,
    explain,
    feasibility,
    ordinary_step_is_safe,
)

WEIGHTS_PATH = os.environ.get("MODEL_WEIGHTS", "/data/weights.npz")
# Simulated per-token compute latency so pause/handover behavior is observable.
TOKEN_DELAY = float(os.environ.get("PREFILL_TOKEN_DELAY", "0.25"))

app = Flask(__name__)
WEIGHTS = load_weights(WEIGHTS_PATH)

_jobs: dict[str, dict] = {}
_lock = threading.Lock()
_cond = threading.Condition(_lock)

# Global count of completed prefill model steps (one processed prompt token).
_step = 0
# Job whose token is being computed right now (outside the lock), or None.
_inflight_id: str | None = None
_seq = 0


# ---------------------------------------------------------------------------
# Public view
# ---------------------------------------------------------------------------

def _remaining(j: dict) -> int:
    return len(j["prompt"]) - j["processed"]


def _job_public(j: dict) -> dict:
    return {
        "job_id": j["job_id"],
        "prompt": j["prompt"],
        "gen_len": j["gen_len"],
        "processed": j["processed"],
        "status": j["status"],
        "paused": j["paused"],
        "first_token": j["first_token"],
        "process": "prefill",
        "error": j.get("error"),
        # First-token promise bookkeeping
        "role": "interactive" if j["max_wait_steps"] is not None else "background",
        "max_wait_steps": j["max_wait_steps"],
        "promise_state": j["promise_state"],
        "promise_valid": j["promise_valid"],
        "deadline_step": j["deadline_step"],
        "last_deadline_step": j["last_deadline_step"],
        "admitted_step": j["admitted_step"],
        "first_token_step": j["first_token_step"],
        "promise_met": j["promise_met"],
        "promise_note": j["promise_note"],
        "remaining_prompt_tokens": _remaining(j),
    }


def _accepted(j: dict) -> dict:
    """Accepted-response wrapper for new interactive jobs.

    Interactive submissions return ``{"accepted": true, "job": {...fields}}``
    mirroring the 409 conflict payload.  Background jobs keep their original
    flat shape.
    """
    body = _job_public(j)
    if j["max_wait_steps"] is None:
        return body
    return {"accepted": True, "job": body, **body}


# ---------------------------------------------------------------------------
# Analytic admission / EDF feasibility
# ---------------------------------------------------------------------------

def _is_pending(j: dict) -> bool:
    return (j["status"] == "running" and not j["paused"]
            and j["promise_state"] == "pending"
            and j["deadline_step"] is not None)


def _pending_jobs_locked(exclude_id: str | None = None) -> list[dict]:
    return [j for j in _jobs.values()
            if _is_pending(j) and j["job_id"] != exclude_id]


def _promises_locked(exclude_id: str | None = None) -> list[Promise]:
    return [Promise(j["job_id"], _remaining(j), j["deadline_step"])
            for j in _pending_jobs_locked(exclude_id)]


def _inflight_locked() -> Inflight | None:
    if _inflight_id is None:
        return None
    owner = _jobs.get(_inflight_id)
    if owner is None:
        return None
    dl = owner["deadline_step"] if _is_pending(owner) else None
    return Inflight(_inflight_id, dl)


def _conflict_payload(
    *,
    step_now: int,
    violations: list,
    subject: str,
    work: int,
    max_wait: int,
    deadline: int,
    accepted_key: str,
    candidate_id: str | None = None,
) -> dict:
    inflight = _inflight_locked()
    # A step computing the candidate's own token is already part of the
    # candidate's remaining work; any other in-flight step is occupied work
    # that does not serve the promises being tested.
    inflight_counted = (inflight is not None
                        and inflight.job_id != candidate_id)
    msg = explain(step=step_now, subject=subject, work=work,
                  max_wait=max_wait, deadline=deadline,
                  violations=violations,
                  inflight_counted=inflight_counted)
    return {
        "accepted": False,
        accepted_key: False,
        "error": "promise conflict",
        "reason": msg,
        "conflict": {
            "step": step_now,
            "subject": subject,
            "work_tokens": work,
            "max_wait_steps": max_wait,
            "deadline_step": deadline,
            "inflight_job": _inflight_id,
            "inflight_step_counted": inflight_counted,
            "violations": [v.as_dict() for v in violations],
        },
    }


# ---------------------------------------------------------------------------
# Worker / scheduling
# ---------------------------------------------------------------------------

def _ordinary_step_is_safe_locked(interactive_promises: list[Promise]) -> bool:
    """Can the next step go to an ordinary job without endangering a promise?"""
    return ordinary_step_is_safe(_step, interactive_promises,
                                 inflight=_inflight_locked())


def _next_job_locked() -> dict | None:
    interactive = [j for j in _jobs.values() if _is_pending(j)]
    ordinary = [j for j in _jobs.values()
                if j["status"] == "running" and not j["paused"]
                and j["max_wait_steps"] is None]
    if not interactive and not ordinary:
        return None
    if ordinary and (not interactive
                     or _ordinary_step_is_safe_locked(
                         _promises_locked())):
        # Background work keeps its submission order whenever a step is free.
        return ordinary[0]
    # Earliest deadline first; ties keep submission order.
    return min(interactive, key=lambda j: (j["deadline_step"], j["seq"]))


def _worker() -> None:
    global _step, _inflight_id
    while True:
        with _cond:
            job = _next_job_locked()
            if job is None:
                # Short poll so newly submitted / resumed jobs are picked up.
                _cond.wait(timeout=0.1)
                continue
            # Snapshot under the lock, then compute outside it.
            pos = job["processed"]
            token_id = job["prompt"][pos]
            cache = job["cache"]
            _inflight_id = job["job_id"]

        # One token step outside the lock; the GIL is released during the
        # NumPy matmuls, so HTTP handlers (including pause and other jobs)
        # stay responsive.  The step is already committed to `job` now, which
        # is exactly what admission control counts as "in flight".
        time.sleep(TOKEN_DELAY)
        logits = step(token_id, pos, WEIGHTS, cache)
        with _cond:
            _step += 1
            job["processed"] += 1
            _inflight_id = None
            if job["processed"] == len(job["prompt"]):
                job["first_token"] = greedy_id(logits)
                job["first_token_step"] = _step
                job["status"] = "first_token_ready"
                if job["promise_state"] == "pending":
                    met = _step <= job["deadline_step"]
                    job["promise_met"] = met
                    job["promise_state"] = "fulfilled" if met else "missed"
                    job["promise_valid"] = met
                    job["promise_note"] = (
                        f"首个 token 在预填充步 {_step} 产出，"
                        f"截止步 {job['deadline_step']}"
                        + ("，承诺兑现。" if met else "，承诺未兑现。"))
            _cond.notify_all()


threading.Thread(target=_worker, name="prefill-worker", daemon=True).start()


# ---------------------------------------------------------------------------
# HTTP API
# ---------------------------------------------------------------------------

@app.post("/prefill")
def submit_prefill():
    data = request.get_json(force=True)
    prompt = [int(x) for x in data["prompt"]]
    gen_len = int(data["gen_len"])
    raw_wait = data.get("max_wait_steps")
    if not prompt:
        return jsonify({"error": "prompt must be non-empty"}), 400
    if gen_len < 1:
        return jsonify({"error": "gen_len must be >= 1"}), 400
    if raw_wait is None or raw_wait == "":
        max_wait = None
    else:
        try:
            max_wait = int(raw_wait)
        except (TypeError, ValueError):
            return jsonify({"error": "max_wait_steps must be an integer"}), 400
        if max_wait < 0:
            return jsonify({"error": "max_wait_steps must be >= 0"}), 400

    global _seq
    with _cond:
        if max_wait is not None:
            t = _step
            deadline = t + max_wait
            violations = feasibility(
                t, _promises_locked(),
                inflight=_inflight_locked(),
                extra=Promise("<new>", len(prompt), deadline))
            if violations:
                return jsonify(_conflict_payload(
                    step_now=t, violations=violations,
                    subject="新交互请求", work=len(prompt),
                    max_wait=max_wait, deadline=deadline,
                    accepted_key="accepted")), 409

        _seq += 1
        job_id = f"pf-{_seq}-{int(time.time() * 1000) % 100000}"
        job = {
            "job_id": job_id,
            "seq": _seq,
            "prompt": prompt,
            "gen_len": gen_len,
            "processed": 0,
            "status": "running",
            "paused": False,
            "first_token": None,
            "cache": new_cache(),
            "error": None,
            "max_wait_steps": max_wait,
            "promise_state": "pending" if max_wait is not None else "none",
            "promise_valid": True if max_wait is not None else None,
            "deadline_step": (_step + max_wait) if max_wait is not None else None,
            "last_deadline_step": None,
            "admitted_step": _step if max_wait is not None else None,
            "first_token_step": None,
            "promise_met": None,
            "promise_note": None,
        }
        _jobs[job_id] = job
        _cond.notify_all()
    return jsonify(_accepted(job)), 202


@app.get("/jobs/<job_id>")
def get_job(job_id: str):
    with _lock:
        job = _jobs.get(job_id)
        if not job:
            return jsonify({"error": "unknown job"}), 404
        return jsonify(_job_public(job))


@app.post("/jobs/<job_id>/pause")
def pause_job(job_id: str):
    with _cond:
        job = _jobs.get(job_id)
        if not job:
            return jsonify({"error": "unknown job"}), 404
        job["paused"] = True
        if job["promise_state"] == "pending":
            # Pausing releases the first-token promise, freeing the deadline
            # for other work.  The original cap is kept for a later resume.
            job["last_deadline_step"] = job["deadline_step"]
            job["deadline_step"] = None
            job["promise_state"] = "released"
            job["promise_valid"] = False
            job["promise_note"] = (
                f"暂停于预填充步 {_step}，原承诺（截止步 "
                f"{job['last_deadline_step']}）已释放；恢复时将以剩余 "
                f"{_remaining(job)} 个提示 token、原上限 "
                f"{job['max_wait_steps']} 步重新申请。")
        _cond.notify_all()
        return jsonify(_job_public(job))


@app.post("/jobs/<job_id>/resume")
def resume_job(job_id: str):
    with _cond:
        job = _jobs.get(job_id)
        if not job:
            return jsonify({"error": "unknown job"}), 404
        if not job["paused"]:
            return jsonify(_job_public(job))

        # Background jobs, jobs whose prefill already finished, and interactive
        # jobs with nothing left need no admission.
        if (job["max_wait_steps"] is None or job["status"] != "running"
                or _remaining(job) <= 0):
            job["paused"] = False
            _cond.notify_all()
            return jsonify(_job_public(job))
        t = _step
        remaining = _remaining(job)
        deadline = t + job["max_wait_steps"]
        violations = feasibility(
            t, _promises_locked(exclude_id=job["job_id"]),
            inflight=_inflight_locked(),
            extra=Promise(job["job_id"], remaining, deadline))
        if violations:
            job["promise_state"] = "denied"
            job["promise_valid"] = False
            job["last_deadline_step"] = deadline
            job["deadline_step"] = None
            payload = _conflict_payload(
                step_now=t, violations=violations,
                subject="恢复请求", work=remaining,
                max_wait=job["max_wait_steps"], deadline=deadline,
                accepted_key="resume_accepted",
                candidate_id=job["job_id"])
            payload["reason"] += " 恢复申请未通过，作业保持暂停。"
            payload["job"] = _job_public(job)
            return jsonify(payload), 409

        job["deadline_step"] = deadline
        job["last_deadline_step"] = deadline
        job["admitted_step"] = t
        job["promise_state"] = "pending"
        job["promise_valid"] = True
        job["promise_met"] = None
        job["promise_note"] = (
            f"恢复申请通过：剩余 {remaining} 个提示 token，原上限 "
            f"{job['max_wait_steps']} 步，截止步 {deadline}。")
        job["paused"] = False
        _cond.notify_all()
        return jsonify({"resume_accepted": True, "job": _job_public(job),
                        **_job_public(job)})


@app.get("/jobs/<job_id>/kv")
def get_kv(job_id: str):
    """Serve a raw KV slice [start, end).

    The response body is pure float32 payload (K rows then V rows), so its
    Content-Length equals the bytes charged against the transfer budget.
    """
    with _lock:
        job = _jobs.get(job_id)
        if not job:
            return jsonify({"error": "unknown job"}), 404
        if job["status"] not in ("first_token_ready", "handed_over", "done"):
            return jsonify({"error": "prefill not finished yet",
                            "status": job["status"]}), 409
        cache = job["cache"]
        total = cache["K"].shape[0]

    start = int(request.args.get("start", 0))
    end = int(request.args.get("end", total))
    if not (0 <= start <= end <= total):
        return jsonify({"error": f"bad range, total={total}"}), 400

    body = serialize_kv_slice(cache, start, end)
    resp = app.response_class(body, mimetype="application/octet-stream")
    resp.headers["X-KV-Tokens"] = str(end - start)
    resp.headers["X-KV-Bytes"] = str(kv_body_bytes(end - start))
    return resp


@app.post("/jobs/<job_id>/handed-over")
def mark_handed_over(job_id: str):
    with _cond:
        job = _jobs.get(job_id)
        if not job:
            return jsonify({"error": "unknown job"}), 404
        job["status"] = "handed_over"
        _cond.notify_all()
        return jsonify(_job_public(job))


@app.get("/stats")
def stats():
    """Scheduler snapshot: step clock, in-flight job, live promises."""
    with _lock:
        pending = [{
            "job_id": j["job_id"],
            "deadline_step": j["deadline_step"],
            "remaining_tokens": _remaining(j),
        } for j in _pending_jobs_locked()]
        return jsonify({
            "process": "prefill",
            "step": _step,
            "inflight_job": _inflight_id,
            "pending_promises": pending,
            "jobs": len(_jobs),
            "kv_bytes_per_token": kv_body_bytes(1),
        })


@app.get("/health")
def health():
    return jsonify({"process": "prefill", "jobs": len(_jobs),
                    "kv_bytes_per_token": kv_body_bytes(1)})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", "8001")),
            threaded=True, use_reloader=False)
