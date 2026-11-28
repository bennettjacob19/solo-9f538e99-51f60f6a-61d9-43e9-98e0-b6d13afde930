#!/usr/bin/env python3
"""Unit tests for the analytic first-token-promise scheduler (stdlib only).

Checks the closed-form cumulative-work test against a brute-force EDF
simulator over randomized instances.  The brute force is used only *here*, in
the test, to validate the analytic formula; the server never simulates.
"""
import itertools
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "app"))

from scheduling import (  # noqa: E402
    Inflight,
    Promise,
    explain,
    feasibility,
    ordinary_step_is_safe,
)

PASS = FAIL = 0


def check(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  PASS  {name}")
    else:
        FAIL += 1
        print(f"  FAIL  {name}  {detail}")


def brute_force_ok(step, promises, inflight=None, extra=None,
                   reserved_unused=0):
    """Step-at-a-time EDF simulation, used only to validate the formula.

    An in-flight step is modelled as a *forced* choice at ``step + 1``: its
    token is still part of its job's remaining work.  ``reserved_unused``
    steps are burned first (worst case for deadlines).
    """
    jobs = [{"id": p.job_id, "rem": p.remaining, "dl": p.deadline}
            for p in promises]
    if extra is not None:
        jobs.append({"id": extra.job_id, "rem": extra.remaining,
                     "dl": extra.deadline})
    now = step

    def overdue():
        return any(j["rem"] > 0 and j["dl"] < now for j in jobs)

    if overdue():
        return False

    if inflight is not None:
        now += 1
        if inflight.deadline is not None:
            if now > inflight.deadline:
                return False
            for j in jobs:
                if j["id"] == inflight.job_id and j["rem"] > 0:
                    j["rem"] -= 1
                    break

    for _ in range(reserved_unused):
        now += 1
        if overdue():
            return False

    while any(j["rem"] > 0 for j in jobs):
        now += 1
        pending = [j for j in jobs if j["rem"] > 0]
        pick = min(pending, key=lambda j: j["dl"])
        pick["rem"] -= 1
        if now > pick["dl"]:
            return False
    return True


print("== basic acceptance / rejection ==")
v = feasibility(0, [], extra=Promise("a", 5, 5))
check("exact fit accepted", v == [])
v = feasibility(0, [], extra=Promise("a", 6, 5))
check("one step short rejected", len(v) == 1 and v[0].shortfall_steps == 1,
      str([x.as_dict() for x in v]))

existing = [Promise("a", 4, 4)]
v = feasibility(0, existing, extra=Promise("b", 2, 2))
check("new later promise conflicts with earlier promise",
      any(x.deadline_step == 4 for x in v) and not any(
          x.deadline_step == 2 for x in v),
      str([x.as_dict() for x in v]))
v = feasibility(0, existing, extra=Promise("b", 1, 5))
check("work that fits before existing deadline accepted", v == [])
v = feasibility(0, [Promise("a", 3, 3)], extra=Promise("b", 4, 10))
check("later deadline is fine when total work fits by then", v == [])
v = feasibility(0, [Promise("a", 3, 3)], extra=Promise("b", 8, 10))
check("later deadline rejected when its own total is short",
      [x.deadline_step for x in v] == [10], str([x.as_dict() for x in v]))

print("\n== in-flight step accounting ==")
# One step already being computed for a background job: it consumes a step
# and serves no promise, so 5 tokens by step 5 is now infeasible.
inf_bg = Inflight("bg", None)
v = feasibility(0, [], inflight=inf_bg, extra=Promise("a", 5, 5))
check("background in-flight step consumes promise capacity",
      len(v) == 1 and v[0].capacity_steps == 4, str([x.as_dict() for x in v]))
# 4 tokens by step 5 with a burned step is fine.
v = feasibility(0, [], inflight=inf_bg, extra=Promise("a", 4, 5))
check("smaller promise still fits around burned step", v == [])
# An in-flight step belonging to a due promise is *not* deducted from
# capacity: its completion is already part of that job's remaining work.
own = feasibility(0, [], inflight=Inflight("a", 2),
                  extra=Promise("a", 2, 2))
check("own in-flight step is not deducted from its promise's capacity",
      own == [], str([x.as_dict() for x in own]))
bg = feasibility(0, [], inflight=Inflight("bg", None),
                 extra=Promise("a", 2, 2))
check("a background in-flight step is deducted instead",
      len(bg) == 1 and bg[0].capacity_steps == 1,
      str([x.as_dict() for x in bg]))

print("\n== ordinary (background) steps yield to promises ==")
p1 = [Promise("p", 2, 3)]
check("free step may go to background when promise has slack",
      ordinary_step_is_safe(0, p1) is True)
p2 = [Promise("p", 3, 3)]
check("background step withheld when promise has no slack",
      ordinary_step_is_safe(0, p2) is False)
check("no promises -> background always safe",
      ordinary_step_is_safe(10, []) is True)

print("\n== analytic test == brute-force EDF (randomized) ==")
rng = random.Random(20261128)
mismatches = 0
checked = 0
for _ in range(4000):
    step = rng.randint(0, 12)
    n = rng.randint(0, 4)
    existing = []
    for i in range(n):
        rem = rng.randint(1, 6)
        dl = step + rng.randint(0, 12)
        existing.append(Promise(f"e{i}", rem, dl))
    extra = None
    if rng.random() < 0.8:
        extra = Promise("x", rng.randint(1, 6), step + rng.randint(0, 12))
    inflight = None
    r = rng.random()
    if r < 0.3:
        inflight = Inflight("bg", None)
    elif r < 0.5 and existing:
        inflight = Inflight(existing[0].job_id, existing[0].deadline)
    reserved = 1 if rng.random() < 0.2 else 0

    analytic = not feasibility(step, existing, inflight=inflight,
                               extra=extra, reserved_unused=reserved)
    brute = brute_force_ok(step, existing, inflight=inflight,
                           extra=extra, reserved_unused=reserved)
    checked += 1
    if analytic != brute:
        mismatches += 1
        if mismatches <= 3:
            print("    mismatch:", step, existing,
                  None if extra is None else (extra.remaining, extra.deadline),
                  inflight, reserved, "analytic=", analytic, "brute=", brute)
check(f"analytic feasibility matches brute force on {checked} random cases",
      mismatches == 0, f"{mismatches} mismatches")

print("\n== explanation text ==")
v = feasibility(2, [Promise("a", 4, 4)], inflight=Inflight("bg", None),
                extra=Promise("b", 3, 3))
msg = explain(step=2, subject="新交互请求", work=3, max_wait=1, deadline=3,
              violations=v, inflight_counted=True)
check("explanation names the deadline", "截止步" in msg, msg)
check("explanation mentions in-flight accounting", "已在计算" in msg, msg)

print(f"\n==== RESULT: {PASS} passed, {FAIL} failed ====")
sys.exit(1 if FAIL else 0)
