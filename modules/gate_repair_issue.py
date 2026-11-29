"""#731: the part-2 repair-issue producer, landed so the adoption hook can consume it.

The persisted gate switch-off state (#851/#852) names a ``repair_issue`` - the
GitHub issue whose merge is expected to repair the host blocker - but nothing
in the production workflow wrote that number (only tests called
:func:`modules.gate_self_repair.set_repair_issue`), so the part-3 adoption hook
could never match a merged issue. This module is that producer: when the state
is switched off and has no repair issue yet, it opens (or reuses) the repair
issue on GitHub and persists its number with ``set_repair_issue``.

It is called from the adoption service's restart recovery
(:meth:`ExperimentAdoptionService.recover_after_restart` via
:meth:`_ensure_gate_repair_issue`), so any switch-off state written by the
blocker detector gets its repair issue at the next startup - the prerequisite
the part-3 hook consumes. Idempotent: an already recorded number, or an open
issue with the exact same title, is reused, never duplicated.
"""

from __future__ import annotations

import logging
from typing import Any

from modules import gate_self_repair as gate
from modules.run_store import DEFAULT_DB_PATH, init_db

logger = logging.getLogger("modules.gate_self_repair")

TITLE_PREFIX = "Gate self-repair: fix the repeated timing-check host blocker"


def repair_issue_title(record: dict[str, Any]) -> str:
    """The exact, reusable title of the repair issue for a switch-off *record*."""
    ids = gate.stored_test_ids(record)
    shown = ", ".join(f"`{test_id}`" for test_id in ids[:5])
    if len(ids) > 5:
        shown += f" (+{len(ids) - 5} more)"
    title = f"{TITLE_PREFIX} ({shown or 'unknown tests'})"
    return " ".join(title.split())[:240]


def repair_issue_body(record: dict[str, Any]) -> str:
    """The body of the repair issue: what repeats, and what merging it triggers."""
    ids = gate.stored_test_ids(record)
    lines = [
        "The timing-check self-repair switched the gate off (#851/#852): the same "
        "timing-check host blocker ended the last "
        f"{gate.REPEAT_WINDOW} finished experiments.",
        "",
        f"- detected at: `{record.get('detected_at', '')}`",
        f"- experiments: {', '.join(f'`{e}`' for e in record.get('experiment_ids') or [])}",
        "- flagged tests:",
        "",
    ]
    if ids:
        lines.extend(f"  - `{test_id}`" for test_id in ids)
    else:
        lines.append("  - _(no test ids recoverable from the signature)_")
    lines.extend([
        "",
        "While the gate is off, the timing check is bypassed in experiment "
        "verification. Merging the change that fixes this host blocker re-runs "
        "the timing check once on the new `main` with these test ids (#731): on a "
        "pass the gate switches back on and this issue is closed with the result; "
        "on a failure the gate stays off and exactly one comment with the failure "
        "tails is posted here for the owner.",
    ])
    return "\n".join(lines)


def produce_repair_issue(
    db_path: str = DEFAULT_DB_PATH,
    work_tracking: Any = None,
    *,
    now: str | None = None,
) -> dict[str, Any] | None:
    """Open (or reuse) the repair issue for the persisted switch-off state and
    persist its number (#731).

    Returns the updated switch-off record (with ``repair_issue``), or None when
    there is no switch-off state, when GitHub work tracking is not configured,
    or when no number could be recorded. Never raises into the caller's
    lifecycle beyond a GitHub failure, which propagates to the caller's own
    error handling.
    """
    if work_tracking is None or not getattr(work_tracking, "configured", False):
        return None
    conn = init_db(db_path)
    try:
        record = gate.read_switch_off_state(conn)
        if record is None:
            return None
        if gate.is_valid_repair_issue(record.get("repair_issue")):
            return record  # already recorded
        title = repair_issue_title(record)
        issue = work_tracking.open_issue(title, repair_issue_body(record))
        number = issue.get("number") if isinstance(issue, dict) else None
        if not gate.is_valid_repair_issue(number):
            raise RuntimeError(
                f"GitHub returned no issue number for the repair issue {title!r}"
            )
        updated = gate.set_repair_issue(conn, int(number), now=now)
        if updated is None:
            # The state vanished between the read and the write (reset): the
            # issue exists, but there is no switch-off to attach it to anymore.
            logger.warning(
                "gate self-repair: opened repair issue #%s but the switch-off state "
                "is gone; nothing recorded",
                number,
            )
            return None
        logger.info("gate self-repair: opened repair issue #%s (%s)", number, title)
        return updated
    finally:
        conn.close()
