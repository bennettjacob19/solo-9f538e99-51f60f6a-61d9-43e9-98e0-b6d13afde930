"""Analytic first-token-promise scheduler for the prefill process.

A prefill **model step** is one prompt token processed by the prefill worker.
An interactive request may carry a first-token promise: its first token must
be produced within at most ``max_wait_steps`` model steps from submission,
counting a step that is already being computed, whoever owns it.

Feasibility is checked analytically, never by building a per-step timetable
and never by simulating a schedule.  For every *distinct* promised deadline
``d`` we require

    total remaining prompt work whose deadline is <= d   <=   d - now

i.e. by step ``d`` there are ``d - now`` step completions available and every
promise due by then must fit in them (EDF is optimal for unit-work jobs with
release times, which this is).  Checking only the distinct deadline steps is
sufficient because the set of jobs due by ``d`` only changes at those points.

An in-flight step completes at ``now + 1``.  If it belongs to a job whose
promise is due by ``d`` its completion is already part of that job's remaining
work and counts as capacity for it.  Otherwise it consumes a step without
serving any promise, so capacity available to promised work is reduced by one.

Background ("ordinary") jobs have no promise.  A step may be spent on them
only when reserving that step for background work leaves every promise
feasible (``reserved_unused=1``).
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Promise:
    job_id: str
    remaining: int          # prompt tokens still to process
    deadline: int           # absolute prefill step number


@dataclass(frozen=True)
class Inflight:
    job_id: str
    deadline: int | None    # None when the owner has no live promise


@dataclass
class Violation:
    deadline_step: int
    work_due_tokens: int
    capacity_steps: int
    shortfall_steps: int
    due_jobs: list[dict] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "deadline_step": self.deadline_step,
            "work_due_tokens": self.work_due_tokens,
            "capacity_steps": self.capacity_steps,
            "shortfall_steps": self.shortfall_steps,
            "due_jobs": self.due_jobs,
        }


def feasibility(
    step: int,
    promises: list[Promise],
    *,
    inflight: Inflight | None = None,
    extra: Promise | None = None,
    reserved_unused: int = 0,
) -> list[Violation]:
    """Return every violated deadline constraint (empty list == feasible).

    ``promises`` holds the *existing* live promises; ``extra`` is the
    candidate promise being tested (a new submission or a resume), which must
    not already be present in ``promises``.  ``reserved_unused`` steps are
    reserved for background work and therefore unavailable to promises.
    """
    deadlines = {p.deadline for p in promises}
    if extra is not None:
        deadlines.add(extra.deadline)

    violations: list[Violation] = []
    for d in sorted(deadlines):
        work = 0
        due: list[dict] = []
        for p in promises:
            if p.deadline <= d:
                work += p.remaining
                due.append({"job_id": p.job_id,
                            "remaining_tokens": p.remaining,
                            "deadline_step": p.deadline})
        if extra is not None and extra.deadline <= d:
            work += extra.remaining
            due.append({"job_id": extra.job_id,
                        "remaining_tokens": extra.remaining,
                        "deadline_step": extra.deadline})

        capacity = d - step - reserved_unused
        if inflight is not None:
            serves_due = (
                (inflight.deadline is not None and inflight.deadline <= d)
                or (extra is not None
                    and inflight.job_id == extra.job_id
                    and extra.deadline <= d))
            if not serves_due:
                capacity -= 1
        if work > 0 and work > capacity:
            violations.append(Violation(
                deadline_step=d,
                work_due_tokens=work,
                capacity_steps=capacity,
                shortfall_steps=work - capacity,
                due_jobs=due,
            ))
    return violations


def ordinary_step_is_safe(
    step: int,
    promises: list[Promise],
    *,
    inflight: Inflight | None = None,
) -> bool:
    """True if the next step may go to background work.

    Reserves that one step for background and re-checks every promise.
    """
    return not feasibility(step, promises, inflight=inflight,
                           reserved_unused=1)


def explain(
    *,
    step: int,
    subject: str,
    work: int,
    max_wait: int,
    deadline: int,
    violations: list[Violation],
    inflight_counted: bool,
) -> str:
    """Human-readable conflict explanation (Chinese, matching the drill page)."""
    parts = []
    for v in violations:
        involved = ", ".join(sorted(
            {"新请求" if x["job_id"] == "<new>" else x["job_id"]
             for x in v.due_jobs}))
        parts.append(
            f"截止步 {v.deadline_step} 前可用 {v.capacity_steps} 个预填充步，"
            f"需 {v.work_due_tokens} 步（缺 {v.shortfall_steps} 步；涉及 {involved}）")
    msg = (f"{subject}在预填充步 {step} 申请：需处理 {work} 个剩余提示 token，"
           f"最多等 {max_wait} 个预填充步（截止步 {deadline}）；"
           + "；".join(parts))
    if inflight_counted:
        msg += "；已在计算的 1 个预填充步已按占用计入。"
    return msg
