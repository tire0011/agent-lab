"""Tick replay, part 1 (#945, first split of #755): a pure counterfactual replay.

:func:`replay` walks finished experiment rows in start order and asks every
policy ``policy(history, row) -> "allow" | ("skip", reason)`` for each start.
A start any policy skips would not have been paid for, so it counts as
``saved``; if that run really ended merged it is also counted under
``lost_merges``, so a policy that blocks good work shows up.

The module is pure: no clock reads, no DB, no subprocess, no network. The same
input always gives the same report. Rows are plain dicts with ``started_at``,
``ended_at``, ``issue``, ``provider``, ``status``, ``error``,
``implementation_usage_json`` and ``duration`` (ISO strings or datetimes).

:func:`provider_cooldown` is the #753 policy: a "weekly limit" message, or a
run under 10 s with empty implementation usage, cools that provider for an
hour; when every provider in play is cooling, the start is skipped.

#946 (part 2 of #755) adds three more policies, all registered in
:data:`POLICIES`:

- :func:`issue_loop_guard`: more than 3 no-change ends on the same issue
  within 1 h skips that issue for 6 h.
- :func:`same_gate_reason_x3` (#730): the same gate failure reason 3 times in
  a row skips the next start that would hit that gate.
- :func:`already_on_main_repeat`: an issue whose last end recorded
  ``no_changes_cause=already_on_main`` is skipped.

The row markers mirror the stored error formats of ``modules/no_changes_cause``
and ``modules/timing_check`` as plain string constants: this module stays pure
and never imports those (side-effecting) modules.
"""

from __future__ import annotations

import copy
import json
import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Iterable, Mapping, Sequence, Union

Decision = Union[str, tuple[str, str]]
Policy = Callable[[Sequence[Mapping[str, Any]], Mapping[str, Any]], Decision]

ALLOW = "allow"
FIRST_SKIPS = 5
# #753: a usage limit without a parsed reset cools the provider for one hour
# (mirrors coding_provider.DEFAULT_LIMIT_COOLDOWN).
LIMIT_COOLDOWN = timedelta(hours=1)
# A run this short with no token usage never reached the model: the provider
# is down or locked out, the same as a limit without a reset time.
QUICK_RUN_SECONDS = 10.0
QUICK_EMPTY_COOLDOWN = timedelta(hours=1)
MERGED_STATUSES = frozenset({"merged", "adopted"})

_WEEKLY_LIMIT_RE = re.compile(r"weekly\s+limit", re.IGNORECASE)

# #946: the stored markers, mirrored as constants to keep this module pure.
# A "no-change end" is a run whose error carries the no-publishable text of
# modules/no_changes_cause.NO_PUBLISHABLE, optionally tagged with a
# ``no_changes_cause=<cause>`` token (#909). A gate failure is a ``failed``
# run whose error starts with the timing-check prefix
# (modules/timing_check.TIMING_SENSITIVE_PREFIX, #730); its reason is the
# canonical flagged-test set, so the same failure with the ids in a different
# order still counts as the same reason.
NO_CHANGE_MARKER = "no publishable source/test/documentation changes"
NO_CHANGES_CAUSE_TOKEN = "no_changes_cause="
ALREADY_ON_MAIN_CAUSE = "already_on_main"
GATE_FAILURE_PREFIX = "timing_sensitive: "

# issue_loop_guard: more than LOOP_MAX no-change ends on one issue inside
# LOOP_WINDOW skip that issue for LOOP_SKIP (#946).
LOOP_WINDOW = timedelta(hours=1)
LOOP_MAX_NO_CHANGE_ENDS = 3
LOOP_SKIP = timedelta(hours=6)
# same_gate_reason_x3: this many consecutive identical gate failure reasons in
# the ended history skip the next start (#730, #946).
GATE_STREAK = 3


def _parse_time(value: Any) -> datetime | None:
    if value is None or value == "":
        return None
    if isinstance(value, datetime):
        parsed = value
    else:
        try:
            parsed = datetime.fromisoformat(str(value).strip().replace("Z", "+00:00"))
        except ValueError:
            return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def _has_positive_number(value: Any) -> bool:
    if isinstance(value, bool):
        return False
    if isinstance(value, (int, float)):
        return value > 0
    if isinstance(value, Mapping):
        return any(_has_positive_number(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return any(_has_positive_number(v) for v in value)
    return False


def usage_is_empty(usage_json: Any) -> bool:
    """True when the stored usage holds no positive token or cost number."""
    if usage_json is None:
        return True
    if isinstance(usage_json, (Mapping, list, tuple)):
        return not _has_positive_number(usage_json)
    text = str(usage_json).strip()
    if not text:
        return True
    try:
        return not _has_positive_number(json.loads(text))
    except ValueError:
        return False  # unreadable is not proof of "empty"


def row_started(row: Mapping[str, Any]) -> datetime | None:
    return _parse_time(row.get("started_at"))


def row_ended(row: Mapping[str, Any]) -> datetime | None:
    return _parse_time(row.get("ended_at"))


def row_duration(row: Mapping[str, Any]) -> float:
    duration = row.get("duration")
    if duration is not None:
        try:
            return float(duration)
        except (TypeError, ValueError):
            pass
    started, ended = row_started(row), row_ended(row)
    if started is None or ended is None:
        return 0.0
    return max(0.0, (ended - started).total_seconds())


def row_is_merged(row: Mapping[str, Any]) -> bool:
    if row.get("merged"):
        return True
    return str(row.get("status") or "") in MERGED_STATUSES


_RECORDED_CAUSE_RE = re.compile(re.escape(NO_CHANGES_CAUSE_TOKEN) + r"([a-z_]+)")


def row_no_changes_cause(row: Mapping[str, Any]) -> str | None:
    """The ``no_changes_cause=<cause>`` token in the row's error, if any (#909)."""
    match = _RECORDED_CAUSE_RE.search(str(row.get("error") or ""))
    return match.group(1) if match else None


def row_is_no_change_end(row: Mapping[str, Any]) -> bool:
    """True when the row ended with the no-publishable-changes outcome."""
    return NO_CHANGE_MARKER in str(row.get("error") or "")


def row_gate_failure_reason(row: Mapping[str, Any]) -> str | None:
    """The canonical gate failure reason of a ``failed`` row, or None (#730).

    Only ``failed`` rows count: a ``needs_review`` row keeps the timing prefix
    but is a review, not a failure, and breaks the streak. The reason is the
    sorted flagged-test id set, so the same failure with ids in a different
    order is the same reason.
    """
    if str(row.get("status") or "") != "failed":
        return None
    error = str(row.get("error") or "")
    if not error.startswith(GATE_FAILURE_PREFIX):
        return None
    ids = sorted(t.strip() for t in error[len(GATE_FAILURE_PREFIX):].split(",") if t.strip())
    return json.dumps(ids)


def _decision_reason(decision: Decision) -> str | None:
    """The skip reason, or ``None`` for allow. Anything not a skip is an allow."""
    if isinstance(decision, tuple) and len(decision) == 2 and decision[0] == "skip":
        return str(decision[1])
    return None


def _cooled_until(history: Sequence[Mapping[str, Any]]) -> dict[str, datetime]:
    """``provider -> cooled until`` from *history* (#753 + quick empty runs).

    *history* is in end order; a later end of the same provider wins.
    """
    until: dict[str, datetime] = {}
    for row in history:
        provider = row.get("provider")
        if not provider:
            continue
        provider = str(provider)
        ended = row_ended(row)
        if ended is None:
            continue
        ends = []
        if _WEEKLY_LIMIT_RE.search(str(row.get("error") or "")):
            ends.append(ended + LIMIT_COOLDOWN)
        if row_duration(row) < QUICK_RUN_SECONDS and usage_is_empty(row.get("implementation_usage_json")):
            ends.append(ended + QUICK_EMPTY_COOLDOWN)
        for end in ends:
            if provider not in until or end > until[provider]:
                until[provider] = end
    return until


def provider_cooldown(history: Sequence[Mapping[str, Any]], row: Mapping[str, Any]) -> Decision:
    """Skip when every provider in play is cooling down (#753).

    A "weekly limit" message cools the provider for an hour; a run under 10 s
    with empty implementation usage cools it for an hour as well. Providers in
    play are the candidate's and those seen in *history*. If only some are
    cooling, the tick would start another one: still allowed.
    """
    now = row_started(row)
    if now is None:
        return ALLOW
    providers = {str(row["provider"])} if row.get("provider") else set()
    providers |= {str(r["provider"]) for r in history if r.get("provider")}
    cooled = {p: t for p, t in _cooled_until(history).items() if t > now}
    if providers and all(p in cooled for p in providers):
        resets = ", ".join(f"{p} until {cooled[p].isoformat()}" for p in sorted(providers))
        return ("skip", f"providers_cooling_down: {resets}")
    return ALLOW


def issue_loop_guard(history: Sequence[Mapping[str, Any]], row: Mapping[str, Any]) -> Decision:
    """Skip an issue with more than 3 no-change ends within 1 h, for 6 h (#946).

    The no-change ends of the candidate's issue that ended in the hour before
    its start are counted; when there are more than :data:`LOOP_MAX_NO_CHANGE_ENDS`,
    the issue is skipped until :data:`LOOP_SKIP` after the latest of those
    ends. Other issues are never skipped by this policy.
    """
    now = row_started(row)
    issue = row.get("issue")
    if now is None or issue is None:
        return ALLOW
    ends = sorted(
        ended
        for r in history
        if r.get("issue") == issue and row_is_no_change_end(r)
        for ended in (row_ended(r),)
        if ended is not None and ended <= now
    )
    recent = [ended for ended in ends if ended > now - LOOP_WINDOW]
    if len(recent) <= LOOP_MAX_NO_CHANGE_ENDS:
        return ALLOW
    skip_until = recent[-1] + LOOP_SKIP
    if now < skip_until:
        return (
            "skip",
            f"issue_loop_guard: issue {issue} had {len(recent)} no-change ends "
            f"within 1 h, skipped until {skip_until.isoformat()}",
        )
    return ALLOW


def same_gate_reason_x3(history: Sequence[Mapping[str, Any]], row: Mapping[str, Any]) -> Decision:
    """Skip the next start while one gate failure reason streaks 3 in a row (#730).

    The ended history is walked in end order; the trailing streak of
    consecutive ``failed`` rows with the *same* gate failure reason is counted
    (any other end breaks the streak). With a streak of at least
    :data:`GATE_STREAK` the candidate would hit the same gate, so it is
    skipped. A skipped start never ends, so the streak holds until a real run
    ends with something else.
    """
    streak_reason: str | None = None
    streak = 0
    for r in sorted(history, key=lambda r: (row_ended(r), row_started(r))):  # type: ignore[type-var]
        reason = row_gate_failure_reason(r)
        if reason is None or reason != streak_reason:
            streak_reason = reason
            streak = 1 if reason is not None else 0
        else:
            streak += 1
    if streak_reason is not None and streak >= GATE_STREAK:
        return (
            "skip",
            f"same_gate_reason_x3: gate failure {streak_reason} ended {streak} "
            "times in a row",
        )
    return ALLOW


def already_on_main_repeat(history: Sequence[Mapping[str, Any]], row: Mapping[str, Any]) -> Decision:
    """Skip an issue whose last end recorded ``no_changes_cause=already_on_main``.

    The latest ended history row of the candidate's issue decides: only when
    that row carries the ``already_on_main`` cause is the issue skipped. An
    issue with no ended history, or whose last end was anything else, runs.
    """
    issue = row.get("issue")
    if issue is None:
        return ALLOW
    same_issue = [
        r for r in history
        if r.get("issue") == issue and row_ended(r) is not None
    ]
    if not same_issue:
        return ALLOW
    last = max(same_issue, key=lambda r: (row_ended(r), row_started(r)))  # type: ignore[type-var]
    if row_no_changes_cause(last) == ALREADY_ON_MAIN_CAUSE:
        return (
            "skip",
            f"already_on_main_repeat: issue {issue} last ended "
            f"no_changes_cause={ALREADY_ON_MAIN_CAUSE}",
        )
    return ALLOW


POLICIES: dict[str, Policy] = {
    "provider_cooldown": provider_cooldown,
    "issue_loop_guard": issue_loop_guard,
    "same_gate_reason_x3": same_gate_reason_x3,
    "already_on_main_repeat": already_on_main_repeat,
}


@dataclass(frozen=True)
class Report:
    """The counterfactual outcome of one replay.

    ``actual_starts`` are the finished rows that started in ``[start, end)``;
    ``simulated_starts`` the ones no policy skipped; ``saved`` the difference.
    ``lost_merges`` counts the skipped rows that ended merged. ``skips`` holds
    the first :data:`FIRST_SKIPS` skips as ``{"row": <copy of the input row>,
    "reason": <first skip reason>, "reasons": [<all skip reasons>],
    "merged": bool}``.
    """

    actual_starts: int
    simulated_starts: int
    saved: int
    lost_merges: int
    skips: list[dict[str, Any]] = field(default_factory=list)


def replay(
    rows: Iterable[Mapping[str, Any]],
    policies: Iterable[Policy] | Mapping[str, Policy],
    start: Any = None,
    end: Any = None,
) -> Report:
    """Replay the finished experiments that started in ``[start, end)``.

    Rows are walked in ``started_at`` order. For each start, *history* is the
    rows that had ended by then (including rows before *start*), oldest end
    first. Every policy is asked for every start. A row any policy skips
    counts once as ``saved`` and, when it ended merged, once under
    ``lost_merges``. Its skip record keeps a copy of the full row, the reason
    of the first skipping policy (in policy order) and all skip reasons.

    A policy that raises propagates the error: there is no state outside this
    call, so a failed replay leaves nothing behind and can simply be rerun.
    """
    chosen = list(policies.values()) if isinstance(policies, Mapping) else list(policies)
    start_at = _parse_time(start)
    end_at = _parse_time(end)
    finished = [r for r in rows if row_started(r) is not None and row_ended(r) is not None]
    by_end = sorted(finished, key=lambda r: (row_ended(r), row_started(r)))  # type: ignore[arg-type]
    candidates = sorted(
        (
            r for r in finished
            if (start_at is None or row_started(r) >= start_at)  # type: ignore[operator]
            and (end_at is None or row_started(r) < end_at)  # type: ignore[operator]
        ),
        key=lambda r: (row_started(r), row_ended(r)),  # type: ignore[arg-type]
    )
    actual = simulated = saved = lost = 0
    skips: list[dict[str, Any]] = []
    for row in candidates:
        actual += 1
        started = row_started(row)
        history = [r for r in by_end if row_ended(r) <= started]  # type: ignore[operator]
        # Ask every policy; each skipping policy contributes its reason in
        # policy order, so the first one is the deterministic report reason.
        # Each call gets its own copies: a policy that mutates its input cannot
        # change the caller's rows or what the next policy sees.
        reasons = []
        for policy in chosen:
            reason = _decision_reason(policy([dict(r) for r in history], dict(row)))
            if reason is not None:
                reasons.append(reason)
        if not reasons:
            simulated += 1
            continue
        saved += 1  # once per row, however many policies skipped it
        merged = row_is_merged(row)
        if merged:
            lost += 1
        if len(skips) < FIRST_SKIPS:
            skips.append(
                {
                    "row": copy.deepcopy(dict(row)),
                    "reason": reasons[0],
                    "reasons": reasons,
                    "merged": merged,
                }
            )
    return Report(
        actual_starts=actual,
        simulated_starts=simulated,
        saved=saved,
        lost_merges=lost,
        skips=skips,
    )
