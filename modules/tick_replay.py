"""Tick replay, part 1 (#945, first split of #755): a pure counterfactual replay.

:func:`replay` walks finished experiment rows in start order and asks every
policy ``policy(history, row) -> "allow" | ("skip", reason)`` for each start.
A start any policy skips would not have been paid for, so it counts as
``saved``; if that run really ended merged it is also counted under
``lost_merges``, so a policy that blocks good work shows up.

The module is pure: no clock reads, no DB, no subprocess, no network. The same
input always gives the same report. Rows are mappings with ``started_at``,
``ended_at``, ``issue``, ``provider``, ``status``, ``error``, ``diff_text``,
``implementation_usage_json`` and ``duration`` (ISO strings or datetimes).

:func:`provider_cooldown` is the #753 policy: a "weekly limit" message, or a
run under 10 s with empty implementation usage, cools that provider for an
hour; when every provider in play is cooling, the start is skipped. Providers
in play come from the supplied eligible provider list (#950), so a provider
that has never run still counts. Without a list, replay infers providers from
the history and candidate.

#946 (part 2 of #755) adds three more policies, all registered in
:data:`POLICIES`:

- :func:`issue_loop_guard`: more than 3 no-change ends on the same issue
  within 1 h skips that issue for 6 h, measured from the fourth end of the
  latest such group (the same trigger the live loop guard in
  ``modules/nexus_initiative`` uses).
- :func:`same_gate_reason_x3` (#730): the same gate failure reason 3 times in
  a row skips the next start that would hit that gate.
- :func:`already_on_main_repeat`: an issue whose last end recorded
  ``no_changes_cause=already_on_main`` is skipped.

The row markers mirror the stored error formats of ``modules/no_changes_cause``
and ``modules/timing_check`` as plain string constants: this module stays pure
and never imports those (side-effecting) modules. The one exception is
``modules/gate_signature``, a side-effect-free helper holding the #730
gate-failure signature rules, shared with ``modules/gate_self_repair`` so the
replay and the live switch-off detection classify gate failures identically.

#955 (review follow-up for #950) changed the isolation copies in
:func:`replay`: each policy gets one deep copy of the full history per replay
and a fresh prefix slice per candidate, instead of a full deep copy per policy
per candidate, cutting the copying cost from O(policies x candidates x
history) to O(policies x rows + candidates x history) cheap list slices. The
#950 contract is unchanged: a policy that mutates its input still cannot change
the caller's rows or what another policy sees.
"""

from __future__ import annotations

import copy
import inspect
import json
import re
from bisect import bisect_right
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Iterable, Mapping, Sequence, Union

from modules.gate_signature import timing_failure_signature

Decision = Union[str, tuple[str, str]]
# A policy may also accept a ``providers`` keyword (#950).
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
# A "no-change end" reproduces the eligibility of the live loop guard in
# modules/nexus_initiative._loop_guarded_issues: a run in one of the
# no-change statuses (modules/nexus_initiative._NO_CHANGE_STATUSES) that
# either produced an empty diff or whose error carries the no-publishable
# text of modules/no_changes_cause.NO_PUBLISHABLE, minus goal-policy
# rejections (status ``rejected`` with a ``goal ...`` reason, which
# modules/experiment_service/policy.py rejects before any work). The
# ``no_changes_cause=<cause>`` token (#909) is read separately. A gate failure
# is a ``failed`` run whose error starts with the timing-check prefix
# (modules/timing_check.TIMING_SENSITIVE_PREFIX, #730); its reason is the
# #730 signature from modules/gate_signature.timing_failure_signature.
NO_CHANGE_MARKER = "no publishable source/test/documentation changes"
NO_CHANGES_CAUSE_TOKEN = "no_changes_cause="
ALREADY_ON_MAIN_CAUSE = "already_on_main"
NO_CHANGE_STATUSES = frozenset(
    {"failed", "timed_out", "rejected", "interrupted", "needs_review", "cancelled"}
)
# The ``goal ``-prefixed rejection reasons of
# modules/experiment_service/policy._POLICY_RULE_PREFIXES, mirrored here so a
# goal-policy rejection never counts as a no-change end.
GOAL_POLICY_REJECTION_PREFIXES = (
    "goal mentions disallowed keyword",
    "goal describes an actual secret/credential action",
)

# issue_loop_guard: more than LOOP_MAX no-change ends on one issue inside
# LOOP_WINDOW skip that issue for LOOP_SKIP (#946).
LOOP_WINDOW = timedelta(hours=1)
LOOP_MAX_NO_CHANGE_ENDS = 3
LOOP_SKIP = timedelta(hours=6)
# same_gate_reason_x3: this many consecutive identical gate failure reasons in
# the ended history skip the next start (#730, #946).
GATE_STREAK = 3


def _accepts_providers(policy: Policy) -> bool:
    """Check that the policy accepts providers alongside the two row arguments."""
    try:
        inspect.signature(policy).bind(None, None, providers=())
    except (TypeError, ValueError):
        return False
    return True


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


def row_diff_is_empty(row: Mapping[str, Any]) -> bool:
    """True when the row's publishable diff is empty (a missing diff is empty,
    the same ``COALESCE(diff_text, '') = ''`` the live loop guard queries)."""
    return not str(row.get("diff_text") or "")


def row_is_goal_policy_rejection(row: Mapping[str, Any]) -> bool:
    """True for a run the goal policy rejected before any work (#408).

    Mirrors ``modules/nexus_initiative._is_goal_policy_rejection``: status
    ``rejected`` with an error starting with a ``goal `` rejection reason.
    """
    if str(row.get("status") or "") != "rejected":
        return False
    return str(row.get("error") or "").startswith(GOAL_POLICY_REJECTION_PREFIXES)


def row_is_no_change_end(row: Mapping[str, Any]) -> bool:
    """True when the row counts as a no-change end for the loop guard (#753).

    Same eligibility as the live loop guard in
    ``modules/nexus_initiative._loop_guarded_issues``: a terminal run in
    :data:`NO_CHANGE_STATUSES` with an empty diff or the no-publishable marker
    in its error, except goal-policy rejections, which stopped before any
    work and must not count.
    """
    if str(row.get("status") or "") not in NO_CHANGE_STATUSES:
        return False
    if row_is_goal_policy_rejection(row):
        return False
    return row_diff_is_empty(row) or NO_CHANGE_MARKER in str(row.get("error") or "")


def row_gate_failure_reason(row: Mapping[str, Any]) -> str | None:
    """The canonical gate failure reason of a ``failed`` row, or None (#730).

    Only ``failed`` rows count: a ``needs_review`` row keeps the timing prefix
    but is a review, not a failure, and breaks the streak. The reason is the
    #730 signature from :func:`modules.gate_signature.timing_failure_signature`
    - the sorted, deduplicated set of complete flagged-test ids, ignoring the
    ``; hint:`` suffix - so the same failure with the ids in a different order
    is the same reason and ambiguous legacy errors give None.
    """
    if str(row.get("status") or "") != "failed":
        return None
    return timing_failure_signature(str(row.get("error") or ""))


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


def provider_cooldown(
    history: Sequence[Mapping[str, Any]],
    row: Mapping[str, Any],
    providers: Iterable[str] | None = None,
) -> Decision:
    """Skip when every provider in play is cooling down (#753, #950).

    A "weekly limit" message cools the provider for an hour; a run under 10 s
    with empty implementation usage cools it for an hour as well. Providers in
    play come from *providers* when supplied. A provider with no prior runs
    has no cooldown. Without *providers*, infer eligibility from the history
    and the candidate.
    """
    now = row_started(row)
    if now is None:
        return ALLOW
    if providers is None:
        in_play = {str(r["provider"]) for r in history if r.get("provider")}
        if row.get("provider"):
            in_play.add(str(row["provider"]))
    else:
        in_play = {str(p) for p in providers if p}
    cooled = {p: t for p, t in _cooled_until(history).items() if t > now}
    if in_play and all(p in cooled for p in in_play):
        resets = ", ".join(f"{p} until {cooled[p].isoformat()}" for p in sorted(in_play))
        return ("skip", f"providers_cooling_down: {resets}")
    return ALLOW


def issue_loop_guard(history: Sequence[Mapping[str, Any]], row: Mapping[str, Any]) -> Decision:
    """Skip an issue with more than 3 no-change ends within 1 h, for 6 h (#946).

    All no-change ends of the candidate's issue that ended by its start are
    considered, not only the ones inside the hour before it. Among the sorted
    end times, the *latest* group of :data:`LOOP_MAX_NO_CHANGE_ENDS` + 1 ends
    spanning at most :data:`LOOP_WINDOW` decides: when such a group exists,
    its fourth (latest) end is the trigger and the issue is skipped until
    :data:`LOOP_SKIP` after that trigger - the same trigger the live loop
    guard in ``modules/nexus_initiative._loop_guarded_issues`` computes. So
    four ends at minutes 1, 11, 21 and 31 pause the issue until minute 391,
    and a retry at minute 90 (the ends have aged out of the one-hour window)
    is still skipped. Other issues are never skipped by this policy.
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
    quick = LOOP_MAX_NO_CHANGE_ENDS + 1
    trigger: datetime | None = None
    for i in range(quick - 1, len(ends)):
        if ends[i] - ends[i - quick + 1] <= LOOP_WINDOW:
            trigger = ends[i]
    if trigger is None or now >= trigger + LOOP_SKIP:
        return ALLOW
    skip_until = trigger + LOOP_SKIP
    return (
        "skip",
        f"issue_loop_guard: issue {issue} had more than {LOOP_MAX_NO_CHANGE_ENDS} "
        f"no-change ends within 1 h (triggered at {trigger.isoformat()}), "
        f"skipped until {skip_until.isoformat()}",
    )


def same_gate_reason_x3(history: Sequence[Mapping[str, Any]], row: Mapping[str, Any]) -> Decision:
    """Skip the next start that would hit a gate failing 3 times in a row (#730).

    The ended history is walked in end order; the trailing streak of
    consecutive ``failed`` rows with the *same* gate failure reason is counted
    (any other end breaks the streak). With a streak of at least
    :data:`GATE_STREAK`, a candidate is skipped only when it *would hit that
    gate* - in replay that is read from the candidate's own recorded end: its
    gate failure reason must equal the streaking reason. A candidate that
    would have merged, failed before the gate (``kaboom``) or hit a different
    gate stays eligible.

    In replay the recorded end of a skipped start still enters the history of
    later starts (the replay is counterfactual over the recorded rows), but a
    start is skipped only when its own recorded reason equals the streak's
    reason, so a skipped end can only extend the streak, never reset it. The
    streak ends at the first recorded end that is not the same gate failure.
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
    if streak_reason is None or streak < GATE_STREAK:
        return ALLOW
    if row_gate_failure_reason(row) != streak_reason:
        return ALLOW
    return (
        "skip",
        f"same_gate_reason_x3: gate failure {streak_reason} ended {streak} "
        "times in a row, the candidate would hit the same gate",
    )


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
    providers: Iterable[str] | None = None,
) -> Report:
    """Replay the finished experiments that started in ``[start, end)``.

    Rows are walked in ``started_at`` order. For each start, *history* is the
    rows that had ended by then (including rows before *start*), oldest end
    first. Every policy is asked for every start. A row any policy skips
    counts once as ``saved`` and, when it ended merged, once under
    ``lost_merges``. Its skip record keeps a copy of the full row, the reason
    of the first skipping policy (in policy order) and all skip reasons.

    Isolation copies (#950, scaled down in #955): each policy gets one deep
    copy of the full history per replay (its *master*) plus a deep copy of the
    candidate row per call. Per candidate the policy is handed a fresh prefix
    slice of its master - ``by_end`` is end-ordered, so the rows ended by the
    candidate's start are a prefix of it. That is O(policies x rows) deep
    copies instead of the O(policies x candidates x history) of #950, which
    matters when the CLI runs over much larger databases. A policy that
    mutates its input still cannot change the caller's rows or what another
    policy sees (#950); only its own later candidate views share the mutated
    master rows, so a mutating policy can at worst corrupt its own later
    decisions, deterministically.

    When supplied, *providers* is forwarded as an immutable tuple to policies
    that accept the keyword alongside the two row arguments. Otherwise the
    usual two-argument call preserves each policy's defaults.

    A policy that raises propagates the error: there is no state outside this
    call, so a failed replay leaves nothing behind and can simply be rerun.
    """
    chosen = list(policies.values()) if isinstance(policies, Mapping) else list(policies)
    provider_list = tuple(str(p) for p in providers if p) if providers is not None else None
    forward_providers = [
        provider_list is not None and _accepts_providers(policy) for policy in chosen
    ]
    start_at = _parse_time(start)
    end_at = _parse_time(end)
    finished = [r for r in rows if row_started(r) is not None and row_ended(r) is not None]
    by_end = sorted(finished, key=lambda r: (row_ended(r), row_started(r)))  # type: ignore[arg-type]
    end_times = [row_ended(r) for r in by_end]  # type: ignore[misc]
    candidates = sorted(
        (
            r for r in finished
            if (start_at is None or row_started(r) >= start_at)  # type: ignore[operator]
            and (end_at is None or row_started(r) < end_at)  # type: ignore[operator]
        ),
        key=lambda r: (row_started(r), row_ended(r)),  # type: ignore[arg-type]
    )
    # #955: one deep copy of the full history per policy (its master), not one
    # per policy per candidate. The caller's rows are never handed out.
    base_history = [dict(r) for r in by_end]
    masters = [copy.deepcopy(base_history) for _ in chosen]
    actual = simulated = saved = lost = 0
    skips: list[dict[str, Any]] = []
    for row in candidates:
        actual += 1
        started = row_started(row)
        # by_end is end-ordered, so the rows that ended by `started` are the
        # prefix of length bisect_right(end_times, started).
        history_len = bisect_right(end_times, started)  # type: ignore[arg-type]
        # Ask every policy; each skipping policy contributes its reason in
        # policy order, so the first one is the deterministic report reason.
        # Each call gets a fresh prefix slice of the policy's master and its
        # own deep copy of the candidate row: a policy that mutates its input
        # cannot change the caller's rows or what the next policy sees (#950).
        reasons = []
        for policy, master, forward in zip(chosen, masters, forward_providers):
            history_view = master[:history_len]
            row_copy = copy.deepcopy(dict(row))
            kwargs = {"providers": provider_list} if forward else {}
            reason = _decision_reason(policy(history_view, row_copy, **kwargs))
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
