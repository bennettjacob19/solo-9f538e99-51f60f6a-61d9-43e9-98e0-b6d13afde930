#!/usr/bin/env python3
"""End-to-end tests for the first-token-promise scheduler (prefill service).

Spawns isolated prefill processes (fast clock and slow clock) plus one gateway
pointed at them, so timing is controlled and the shared demo stack is not
disturbed.  Exercises:

  * admitting an interactive job only when every promise (new + existing)
    still holds, with a conflict explanation otherwise;
  * counting a step already being computed, whoever owns it;
  * pause releasing the promise, resume re-applying with the remaining prompt
    and the original cap (accepted or denied-and-stays-paused);
  * ordinary jobs advancing in FIFO order on steps that do not endanger any
    promise, and being withheld when they would.

Usage: python tests/test_scheduler_e2e.py [--weights PATH]
"""
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
WEIGHTS = os.environ.get("MODEL_WEIGHTS", os.path.join(ROOT, "data", "weights.npz"))
PASS = FAIL = 0


def check(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  PASS  {name}")
    else:
        FAIL += 1
        print(f"  FAIL  {name}  {detail}")


def call(method, path, payload=None, base=None, allow_fail=True):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(
        base + path, data=data, method=method,
        headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=15) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        body = json.loads(e.read())
        if allow_fail:
            return e.code, body
        raise AssertionError(f"{method} {path} -> {e.code}: {body}")


class Service:
    def __init__(self, script, port, extra_env=None):
        self.port = port
        self.base = f"http://127.0.0.1:{port}"
        env = dict(os.environ)
        env["PYTHONPATH"] = os.pathsep.join(
            p for p in (os.path.join(ROOT, "app"), env.get("PYTHONPATH", "")) if p)
        env.update({"PORT": str(port), "MODEL_WEIGHTS": WEIGHTS,
                    "PYTHONUNBUFFERED": "1"})
        env.update(extra_env or {})
        self.proc = subprocess.Popen(
            [sys.executable, os.path.join(ROOT, "app", script)],
            cwd=ROOT, env=env,
            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        self._wait_ready()

    def _wait_ready(self, timeout=25):
        deadline = time.time() + timeout
        while time.time() < deadline:
            if self.proc.poll() is not None:
                err = self.proc.stderr.read().decode(errors="replace")
                raise RuntimeError(f"service on {self.port} died:\n{err}")
            try:
                code, _ = call("GET", "/health", base=self.base)
                if code == 200:
                    return
            except OSError:
                pass
            time.sleep(0.05)
        raise RuntimeError(f"service on {self.port} not ready")

    def stop(self):
        self.proc.terminate()
        try:
            self.proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.proc.kill()


def submit(base, prompt, gen_len=3, max_wait=None):
    payload = {"prompt": prompt, "gen_len": gen_len}
    if max_wait is not None:
        payload["max_wait_steps"] = max_wait
    return call("POST", "/prefill", payload, base=base)


def job(base, jid):
    return call("GET", f"/jobs/{jid}", base=base)[1]


def stats(base):
    return call("GET", "/stats", base=base)[1]


def wait_first_token(base, jid, timeout=30):
    deadline = time.time() + timeout
    while time.time() < deadline:
        j = job(base, jid)
        if j["first_token"] is not None:
            return j
        time.sleep(0.02)
    raise AssertionError(f"{jid} never produced a first token")


def wait_inflight(base, jid, timeout=10):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if stats(base)["inflight_job"] == jid:
            return True
        time.sleep(0.01)
    return False


def wait_no_promises(base, timeout=40):
    """Wait until no live promise remains (the promise clock has drained)."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        if not stats(base)["pending_promises"]:
            return True
        time.sleep(0.02)
    return False


# ---------------------------------------------------------------------------
print("== A. fast clock: admission conflict, pause releases, resume re-applies ==")
pf = Service("prefill_app.py", 8111, {"PREFILL_TOKEN_DELAY": "0.05"})
B = pf.base
try:
    _, s0 = call("GET", "/stats", base=B)
    check("step clock starts at 0", s0["step"] == 0, str(s0))

    code, A = submit(B, list(range(20)), max_wait=20)
    check("interactive A accepted with exact-fit promise",
          code == 202 and A["job_id"] and A["deadline_step"] == 20,
          str(A))
    check("A fields: role/promise/deadline",
          A["role"] == "interactive" and A["promise_state"] == "pending"
          and A["promise_valid"] is True, str(A))

    code, conflict = submit(B, [1], max_wait=1)
    check("B with 1 slack rejected (409)", code == 409 and conflict["accepted"] is False,
          str(conflict))
    check("conflict names A's deadline and job",
          "截止步" in conflict["reason"] and A["job_id"] in conflict["reason"],
          conflict["reason"])
    check("conflict payload has structured violations",
          conflict["conflict"]["violations"]
          and conflict["conflict"]["violations"][0]["shortfall_steps"] >= 1,
          json.dumps(conflict["conflict"]))

    # Let A make some progress, then pause it.
    deadline = time.time() + 5
    while job(B, A["job_id"])["processed"] < 3 and time.time() < deadline:
        time.sleep(0.02)
    code, paused = call("POST", f"/jobs/{A['job_id']}/pause", base=B)
    check("pause releases the promise",
          code == 200 and paused["promise_state"] == "released"
          and paused["promise_valid"] is False
          and paused["deadline_step"] is None
          and paused["last_deadline_step"] == 20, str(paused))
    remaining_at_pause = paused["remaining_prompt_tokens"]
    check("pause kept remaining prompt work", 0 < remaining_at_pause < 20,
          str(remaining_at_pause))

    time.sleep(0.2)  # let any in-flight step finish so the next check is pure
    now_step = stats(B)["step"]
    code, C = submit(B, [2], max_wait=3)
    check("after pause, the freed slot is available to a new promise",
          code == 202, str(C))
    wait_first_token(B, C["job_id"])
    check("C's promise fulfilled", job(B, C["job_id"])["promise_met"] is True)

    code, resumed = call("POST", f"/jobs/{A['job_id']}/resume", base=B)
    check("resume re-applied with remaining prompt + original cap",
          code == 200 and resumed["promise_state"] == "pending"
          and resumed["max_wait_steps"] == 20
          # A step in flight at pause time may still complete (one token),
          # so the remaining count can drop by at most one.
          and remaining_at_pause - 1 <= resumed["remaining_prompt_tokens"] <= remaining_at_pause
          and resumed["deadline_step"] == resumed["admitted_step"] + 20,
          f"at_pause={remaining_at_pause} {resumed}")
    check("resume note states remaining tokens and original cap",
          "剩余" in (resumed["promise_note"] or "")
          and "20" in (resumed["promise_note"] or ""), resumed["promise_note"])
    A_done = wait_first_token(B, A["job_id"])
    check("A first token met its resumed deadline",
          A_done["first_token_step"] <= A_done["deadline_step"]
          and A_done["promise_met"] is True,
          f"step={A_done['first_token_step']} dl={A_done['deadline_step']}")

    # Ordinary FIFO: first submitted ordinary job finishes before the second runs.
    code, O1 = submit(B, [3, 4, 5, 6, 7, 8])
    code, O2 = submit(B, [9, 10, 11, 12, 13, 14])
    o2_started_early = False
    while job(B, O1["job_id"])["first_token"] is None:
        if job(B, O2["job_id"])["processed"] > 0:
            o2_started_early = True
        time.sleep(0.02)
    check("ordinary jobs run in submission order (O2 waits for O1)",
          not o2_started_early)
    wait_first_token(B, O2["job_id"])
    check("ordinary O2 eventually completes", job(B, O2["job_id"])["first_token"] is not None)

    # Ordinary is withheld while an exact-fit promise runs, resumes afterwards.
    # Wait until no promise is live so the next submission is judged on a
    # quiet clock, then verify an exact-fit promise is fulfilled to the step.
    check("promise clock drains after A and C", wait_no_promises(B))
    code, P = submit(B, [15] * 12, max_wait=12)
    check("exact-fit interactive P accepted", code == 202, str(P))
    code, Q = submit(B, [16, 17, 18, 19])
    ordinary_ran = False
    deadline = time.time() + 10
    while job(B, P["job_id"])["first_token"] is None and time.time() < deadline:
        if job(B, Q["job_id"])["processed"] > 0:
            ordinary_ran = True
        time.sleep(0.02)
    check("ordinary Q gets no step while exact-fit promise has no slack",
          not ordinary_ran)
    p_done = job(B, P["job_id"])
    check("interactive P fulfilled its exact-fit promise",
          p_done["promise_met"] is True and p_done["first_token_step"] == p_done["deadline_step"],
          f"step={p_done['first_token_step']} dl={p_done['deadline_step']}")
    wait_first_token(B, Q["job_id"])
    check("ordinary Q resumes once the promise is done",
          job(B, Q["job_id"])["first_token"] is not None)
finally:
    pf.stop()

print("\n== B. slow clock: a step already computing counts, whoever owns it ==")
pf2 = Service("prefill_app.py", 8112, {"PREFILL_TOKEN_DELAY": "1.2"})
B2 = pf2.base
try:
    code, O = submit(B2, [1, 2, 3, 4, 5])
    check("ordinary O admitted", code == 202, str(O))
    check("O's step is observed in flight", wait_inflight(B2, O["job_id"]))
    step_now = stats(B2)["step"]

    code, I0 = submit(B2, [6], max_wait=0)
    check("new promise rejects while a background step is in flight",
          code == 409 and I0["accepted"] is False, str(I0))
    check("conflict counts the in-flight step",
          I0["conflict"]["inflight_step_counted"] is True
          and I0["conflict"]["inflight_job"] == O["job_id"], json.dumps(I0["conflict"]))
    check("explanation mentions the in-flight step", "已在计算" in I0["reason"],
          I0["reason"])

    code, I2 = submit(B2, [7], max_wait=2)
    check("promise with enough slack absorbs the in-flight step", code == 202,
          str(I2))

    # An in-flight step owned by another promise is likewise unavailable to a
    # new zero-slack promise.
    code, PA = submit(B2, [8] * 6, max_wait=30)
    check("interactive PA admitted with slack", code == 202, str(PA))
    check("PA's step observed in flight", wait_inflight(B2, PA["job_id"]))
    code, PB = submit(B2, [9], max_wait=0)
    check("in-flight step of another promise does not serve a new 0-slack promise",
          code == 409, str(PB))
finally:
    pf2.stop()

print("\n== C. resume denied when another promise takes the capacity ==")
pf3 = Service("prefill_app.py", 8113, {"PREFILL_TOKEN_DELAY": "0.05"})
B3 = pf3.base
try:
    code, A = submit(B3, list(range(10)), max_wait=10)
    check("A exact-fit accepted", code == 202, str(A))
    time.sleep(0.15)
    code, paused = call("POST", f"/jobs/{A['job_id']}/pause", base=B3)
    rem = paused["remaining_prompt_tokens"]
    check("A paused with remaining <= original cap", 0 < rem <= 10, str(rem))

    code, Cp = submit(B3, list(range(10)), max_wait=12)
    check("C with its own promise accepted after A paused", code == 202, str(Cp))
    C_dl = Cp["deadline_step"]

    code, denied = call("POST", f"/jobs/{A['job_id']}/resume", base=B3)
    check("resume denied by competing promise (409)", code == 409
          and denied["resume_accepted"] is False, str(denied))
    check("denied resume explains the conflict", "保持暂停" in denied["reason"],
          denied["reason"])
    still = job(B3, A["job_id"])
    check("A stays paused after denied resume",
          still["paused"] is True and still["deadline_step"] is None
          and still["promise_state"] == "denied", str(still))

    wait_first_token(B3, Cp["job_id"])
    check("C met its promise", job(B3, Cp["job_id"])["promise_met"] is True)
    code, ok = call("POST", f"/jobs/{A['job_id']}/resume", base=B3)
    check("resume accepted once the competing promise is done",
          code == 200 and ok["paused"] is False
          and ok["promise_state"] == "pending", str(ok))
    A_done = wait_first_token(B3, A["job_id"])
    check("A's resumed promise fulfilled",
          A_done["promise_met"] is True,
          f"step={A_done['first_token_step']} dl={A_done['deadline_step']}")
finally:
    pf3.stop()

print("\n== D. gateway forwards the promise form and serves the page ==")
pf4 = Service("prefill_app.py", 8114, {"PREFILL_TOKEN_DELAY": "0.05"})
web = Service("web_app.py", 8115, {
    "PREFILL_URL": pf4.base, "DECODE_URL": pf4.base})
try:
    G = web.base
    html = urllib.request.urlopen(G + "/", timeout=10).read().decode()
    check("page has the max-wait input", 'id="max_wait"' in html)
    check("page shows promise state/deadline/first-token-step",
          "截止步" in html and "实际出首词步" in html)
    code, A = call("POST", "/api/jobs",
                   {"prompt": list(range(12)), "gen_len": 3, "max_wait_steps": 12},
                   base=G)
    check("gateway forwards max_wait_steps", code == 202
          and A["deadline_step"] == 12, str(A))
    code, conflict = call("POST", "/api/jobs",
                          {"prompt": [1], "gen_len": 3, "max_wait_steps": 0},
                          base=G)
    check("gateway relays the admission conflict as 409",
          code == 409 and conflict["accepted"] is False, str(conflict))
    code, s = call("GET", "/api/stats", base=G)
    check("gateway exposes the scheduler clock", s["step"] >= 0
          and "inflight_job" in s, str(s))
finally:
    web.stop()
    pf4.stop()

print(f"\n==== RESULT: {PASS} passed, {FAIL} failed ====")
sys.exit(1 if FAIL else 0)
