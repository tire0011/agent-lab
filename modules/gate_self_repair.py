"""#851 (part 2a of #730): detect a repeated timing-check host blocker and persist the switch-off state.

The timing local repair (#711) spends a local coding round whenever an
experiment ends ``failed`` with a drift-only timing-check verdict. When the
*same* timing-check failure ends the last ``REPEAT_WINDOW`` finished
experiments, no single change caused it - the host did (a wall-clock budget
this machine cannot meet under the drift fixture, say) - so repairing it
experiment by experiment cannot help. This module detects that repetition and
persists a durable switch-off state; part 2b (#852) reads it - exposed as the
``gate_self_repair`` block of ``/status`` via :func:`status` - to bypass the
timing check in experiment verification while the switch is off.

Only finished (terminal) experiments count: a run still in
``queued``/``implementing``/``verifying`` has no outcome yet. The window is
the last ``REPEAT_WINDOW`` terminal rows, and *every* row in it must have
status ``failed`` - a ``needs_review`` row (for example a timing failure whose
GitHub diagnostics update raised and whose error was rewritten to
``...; GitHub verification update failed: ...``) keeps the timing prefix but
is a review, not a failure, and breaks the streak. A "timing check failure"
is a ``failed`` experiment error starting with
``modules.timing_check.TIMING_SENSITIVE_PREFIX``; a fail-closed check
(``timing check failed closed: ...``, status ``needs_review``) never counts.
Two failures are "the same" when they flag the same set of complete pytest
node ids, regardless of order or the ``; hint:`` suffix; the signature is the
JSON encoding of the sorted id list, so parameter ids containing ``;`` or
``,`` (``test_clock[slow;1]``) stay distinct and complete. Errors whose id
boundaries cannot be recovered unambiguously (a stray second hint marker, an
id split across the joiner leaving unbalanced brackets) are treated as *not*
a timing failure, so ambiguous legacy errors can never switch repair off.

The switch-off state lives in the ``service_settings`` table of the run-store
database, so it survives restarts and is shared by every process opening the
same database. The window scan, the state read, and the setting update run in
one SQLite write transaction (rolled back on any failure), so an older scan
can never persist its outcome after a newer scan already processed a different
one. When the last finished window no longer repeats one failure, the state is
cleared again (reset). An unreadable or incomplete stored value counts as not
switched off: a corrupt gate must not silently disable self-repair.

Part 3 (#731) builds on that state: the record may also carry ``repair_issue``
(the GitHub issue whose merge is expected to repair the host blocker) and
``needs_owner`` (set when the one verification run on the new main failed, so
no further automatic switch-on is tried for that issue). Every switch-on/off
is appended to a persisted event log (``gate_switched_off`` / ``gate_switched_on``)
that :func:`status` exposes; :func:`switch_on` clears the switch-off state and
logs the switch-on, :func:`mark_needs_owner` flags the record for the owner.

Part 3 also persists the *pending repair verification* under
``PENDING_SETTING_KEY``: when confirmed merge evidence shows the stored repair
issue merged, the adoption path records the pending verification here before
anything else (local sync, issue closing, terminal adoption status) can fail,
and a restart reconciles it independently of the adoption rows. The record is
claimed atomically (:func:`claim_pending_repair`, one write transaction with a
fresh ``claim_token``), the timing-check verdict is written only while that
claim still holds (:func:`record_repair_verdict`, which also applies the gate
transition - switch-on or ``needs_owner`` - conditionally on the *current*
switch-off record still naming the same repair issue), and the GitHub reporting
work (result comment, issue close) is persisted as pending report flags and
retried without rerunning the check (:func:`mark_repair_reported` removes the
record once reporting is complete).

#882 (review follow-up for #731): every claim also stamps a ``claim_owner``
token (:func:`new_claim_owner` - host, pid, boot id, process start, unique id)
so a *force* re-claim of a verdict-less claimed record can tell a dead claimer
from a live one (:func:`claim_owner_alive`). The force-re-claim decision is
made inside the claim's ``BEGIN IMMEDIATE`` write transaction on the *shared
database* and depends only on the persisted record - never on a caller
assertion about held filesystem/adoption locks - so it holds for any two live
processes sharing the database, whatever their lock paths: a force re-claim
is refused while the recorded owner is provably alive, and allowed only when
the previous claim carries no owner (a legacy record from before owner
tracking: presumed dead), belongs to the same owner (this process re-driving
its own interrupted attempt), is provably dead (the restart case: a dead
process's pid is gone, and a recycled pid is caught by the boot id and the
process start ticks), or is stale beyond ``CLAIM_STALE_AFTER_SECONDS`` when
liveness is indeterminate (another host). This keeps the restart recovery
while preventing two live processes sharing the database from rerunning the
check concurrently.

#885 (review follow-up for #882) tightens those force-re-claim rules: a claim
that carries no ``claim_owner`` (a legacy record from before owner tracking)
is no longer presumed dead on sight - it is force-reclaimable only once it is
stale beyond ``CLAIM_STALE_AFTER_SECONDS``, because a fresh owner-less claim
could still belong to a live process that did not stamp an owner, and a second
live process must not force-reclaim underneath it. New claims therefore always
stamp an owner: an omitted *owner* defaults to this process's token
(:func:`process_claim_owner`), so owner-less records can only be legacy ones.
The staleness limit also applies to *live* owners now: a claim older than
``CLAIM_STALE_AFTER_SECONDS`` is re-claimed whatever the liveness answer, so a
check that hangs forever in a still-live owner is eventually re-driven instead
of blocking the repair forever ("run once" for the *verdict* is still protected
by the claim token: a re-claimed record invalidates the previous token, so the
hung owner's late verdict is refused). The same-host liveness answer of
:func:`claim_owner_alive` reads /proc and the hostname, so it assumes every
process sharing the database runs on the same host, with the same hostname and
a shared PID namespace: two containers that share a database and a hostname but
have separate PID namespaces would make a live owner in the other container
look dead here (its pid is invisible in this /proc) and get re-claimed. Deploy
one host per shared database - or give each container a distinct hostname, the
default - because a database lease/heartbeat would be needed to lift that
assumption (documented here instead of implemented).

The follow-up review of that change (the merge-blocking findings of #885) is
also closed here:

- :func:`process_claim_owner` caches the token keyed by the process id, so a
  forked child (which inherits the parent's module state) mints its own token
  instead of force-reclaiming the live parent's fresh default-owned claim
  through the same-owner shortcut;
- :func:`_force_reclaim_allowed` decides staleness BEFORE probing liveness, so a
  stale claim is re-claimed whatever the owner token looks like - including a
  malformed token whose pid is outside the OS integer range, which used to raise
  ``OverflowError`` out of the claim transaction and roll back every retry even
  after the claim expired. :func:`claim_owner_alive` reports such a pid as
  indeterminate (None), never as dead, and never raises; for a FRESH claim an
  indeterminate owner is still refused.

The terminal status strings mirror ``modules.experiment_service.models`` and
are kept local on purpose, so this leaf module never imports the experiment
service package.
"""

from __future__ import annotations

import json
import os
import socket
import sqlite3
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from modules.run_store import DEFAULT_DB_PATH, get_setting, init_db
from modules.timing_check import TIMING_SENSITIVE_PREFIX

# How many of the most recently finished experiments must share one timing
# failure before the self-repair switch-off state is persisted.
REPEAT_WINDOW = 3

# ``service_settings`` key holding the JSON switch-off state.
SETTING_KEY = "gate_self_repair.switch_off"

# ``service_settings`` key holding the JSON list of gate switch events
# (#731): ``{"event": ..., "at": ...}`` entries, oldest first.
EVENTS_SETTING_KEY = "gate_self_repair.events"

# ``service_settings`` key holding the JSON pending-repair-verification record
# (#731): written from confirmed merge evidence, reconciled across restarts.
PENDING_SETTING_KEY = "gate_self_repair.pending_repair"

# Lifecycle of the pending repair verification record (#731).
PENDING_PENDING = "pending"    # merge evidence recorded, no attempt claimed yet
PENDING_CLAIMED = "claimed"    # a process durably claimed the one check run
PENDING_VERDICT = "verdict"    # the check ran once; reporting may still be open
_PENDING_STATUSES = (PENDING_PENDING, PENDING_CLAIMED, PENDING_VERDICT)

# Cap for the event log, so a long-lived database cannot grow it without bound.
EVENTS_MAX = 100

# A claim older than this is stale and force-reclaimable (#882, #885) whatever
# the owner liveness answer: far beyond any legitimate check run, so it
# re-drives a claim whose owner vanished without a same-host liveness answer
# (another host, an unreadable token, a legacy owner-less record) AND a check
# that hung forever in a still-live owner. A provably dead owner is reclaimed
# immediately (restart recovery); the staleness limit is the backstop for
# every other case.
CLAIM_STALE_AFTER_SECONDS = 6 * 3600

# The two switch events of the gate self-repair lifecycle.
EVENT_SWITCHED_OFF = "gate_switched_off"
EVENT_SWITCHED_ON = "gate_switched_on"

# Only a run that ended ``failed`` carries a timing-check *failure*; every
# other terminal status (needs_review included) breaks the streak.
STATUS_FAILED = "failed"

_TERMINAL_STATUSES = (
    "rejected", "succeeded", "failed", "timed_out", "needs_review",
    "cancelled", "interrupted",
)

# Wire format of a timing failure (see
# modules/experiment_service/service_parts/verification.py):
# ``timing_sensitive: <id>, <id>; hint: <text>``.
_HINT_SEPARATOR = "; hint: "
_ID_SEPARATOR = ", "

_SAVEPOINT = "gate_self_repair"


def _utcnow_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _validate_window(window: int) -> int:
    """A scan window must be a positive integer; anything else is a bug, not an empty scan."""
    if isinstance(window, bool) or not isinstance(window, int) or window <= 0:
        raise ValueError(f"window must be a positive integer, got {window!r}")
    return window


@dataclass(frozen=True, slots=True)
class BlockerDetection:
    """Outcome of scanning the last finished experiments for a repeated blocker."""

    triggered: bool
    signature: str | None = None
    # Newest first; the scanned window even when not triggered.
    experiment_ids: tuple[str, ...] = ()
    statuses: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class GateSelfRepairResult:
    """Result of :func:`check_and_persist_conn` / :func:`check_and_persist`."""

    triggered: bool
    signature: str | None
    experiment_ids: tuple[str, ...]
    # Persisted switch-off state after the call.
    switched_off: bool
    # Whether the call changed the persisted record: created it, replaced it
    # with different evidence, or removed it. An identical retry changes
    # nothing and reports False.
    changed: bool


def _unbalanced_brackets(test_id: str) -> bool:
    return test_id.count("[") != test_id.count("]")


def timing_failure_signature(error: str | None) -> str | None:
    """The normalized signature of a timing-check failure error, else None.

    The signature is the JSON array of the flagged test ids, sorted and
    deduplicated, so the same failure written in a different order still
    matches and the ``; hint:`` suffix is ignored. Complete node ids are
    preserved: the hint is split off only at the literal ``"; hint: "``
    marker and ids only at the ``", "`` joiner the producer uses, so a
    parameter id such as ``test_clock[slow;1]`` or ``test_clock[slow,1]``
    stays whole and distinct from ``test_clock[slow;2]``. Errors whose id
    boundaries cannot be recovered - a second hint marker inside the text, an
    id that the joiner split into unbalanced bracket pieces, or an empty id -
    are ambiguous legacy errors and conservatively give None, as does
    anything that does not start with the timing-sensitive prefix (including
    fail-closed ``needs_review`` errors).
    """
    if not error or not error.startswith(TIMING_SENSITIVE_PREFIX):
        return None
    body = error[len(TIMING_SENSITIVE_PREFIX):]
    if body.count(_HINT_SEPARATOR) > 1:
        return None
    ids_part = body.split(_HINT_SEPARATOR, 1)[0]
    ids = ids_part.split(_ID_SEPARATOR)
    if any(not test_id for test_id in ids):
        return None
    if any(_unbalanced_brackets(test_id) for test_id in ids):
        return None
    return json.dumps(sorted(set(ids)), separators=(",", ":"))


def finished_experiments(
    conn: sqlite3.Connection, limit: int = REPEAT_WINDOW
) -> list[tuple[str, str, str | None]]:
    """The last *limit* finished experiments as ``(id, status, error)``, newest first.

    "Finished" means a terminal status; runs still active are not outcomes
    and never appear. All terminal statuses are returned - a non-``failed``
    terminal row must stay in the window so it can break a failure streak.
    Ordering is by end time (falling back to creation time for legacy rows),
    newest first, with the id as tiebreak - the same ordering convention as
    ``ExperimentService.list_experiments``.
    """
    limit = _validate_window(limit)
    placeholders = ", ".join("?" for _ in _TERMINAL_STATUSES)
    rows = conn.execute(
        f"""
        SELECT id, status, error FROM experiments
        WHERE status IN ({placeholders})
        ORDER BY COALESCE(ended_at, created_at) DESC, id DESC
        LIMIT ?
        """,
        (*_TERMINAL_STATUSES, limit),
    ).fetchall()
    return [(row[0], row[1], row[2]) for row in rows]


def detect_repeated_blocker(
    conn: sqlite3.Connection, window: int = REPEAT_WINDOW
) -> BlockerDetection:
    """Whether the last *window* finished experiments all ended ``failed`` with
    the same timing-check failure.

    Triggers only when exactly the last *window* finished rows exist (fewer
    says nothing), every one has status ``failed``, every one carries a
    timing-check failure, and all signatures are identical. Any other terminal
    row in the window (``needs_review``, ``succeeded``, ...) breaks the
    streak. Non-finished experiments are ignored by the query, so they neither
    count toward the window nor break it.
    """
    window = _validate_window(window)
    rows = finished_experiments(conn, window)
    ids = tuple(row[0] for row in rows)
    statuses = tuple(row[1] for row in rows)
    if len(rows) < window:
        return BlockerDetection(False, None, ids, statuses)
    if any(status != STATUS_FAILED for status in statuses):
        return BlockerDetection(False, None, ids, statuses)
    signatures = [timing_failure_signature(row[2]) for row in rows]
    if any(signature is None for signature in signatures):
        return BlockerDetection(False, None, ids, statuses)
    first = signatures[0]
    if all(signature == first for signature in signatures):
        return BlockerDetection(True, first, ids, statuses)
    return BlockerDetection(False, None, ids, statuses)


def _is_valid_switch_off_record(data: Any) -> bool:
    """A stored record only counts when every required field is present and typed."""
    return (
        isinstance(data, dict)
        and data.get("switched_off") is True
        and isinstance(data.get("signature"), str)
        and bool(data["signature"])
        and isinstance(data.get("experiment_ids"), list)
        and bool(data["experiment_ids"])
        and all(isinstance(experiment_id, str) and experiment_id for experiment_id in data["experiment_ids"])
        and isinstance(data.get("detected_at"), str)
        and bool(data["detected_at"])
    )


def read_switch_off_state(conn: sqlite3.Connection) -> dict[str, Any] | None:
    """The persisted switch-off record, or None when self-repair is not switched off.

    A stored value that is not a complete, valid record counts as not switched
    off: a corrupt gate must not silently disable self-repair.
    """
    raw = get_setting(conn, SETTING_KEY)
    if raw is None:
        return None
    try:
        data = json.loads(raw)
    except ValueError:
        return None
    if _is_valid_switch_off_record(data):
        return data
    return None


def is_switched_off(conn: sqlite3.Connection) -> bool:
    """Whether the persisted switch-off state is active on this connection."""
    return read_switch_off_state(conn) is not None


def _switch_off_record(detection: BlockerDetection, timestamp: str) -> dict[str, Any]:
    return {
        "switched_off": True,
        "signature": detection.signature,
        "experiment_ids": list(detection.experiment_ids),
        "detected_at": timestamp,
    }


def _write_switch_off_record(
    conn: sqlite3.Connection, record: dict[str, Any], updated_at: str | None = None
) -> None:
    """Upsert the record without committing; the caller owns the transaction."""
    conn.execute(
        """
        INSERT INTO service_settings (key, value, updated_at)
        VALUES (?, ?, ?)
        ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at
        """,
        (SETTING_KEY, json.dumps(record), updated_at or record["detected_at"]),
    )


def _delete_switch_off(conn: sqlite3.Connection) -> bool:
    """Remove the setting row without committing; True when a row was removed."""
    cursor = conn.execute("DELETE FROM service_settings WHERE key = ?", (SETTING_KEY,))
    return cursor.rowcount > 0


def persist_switch_off(
    conn: sqlite3.Connection, detection: BlockerDetection, *, now: str | None = None
) -> dict[str, Any]:
    """Write the switch-off state for a triggered *detection*; returns the record.

    A non-triggered detection is rejected before anything is written: only a
    repeated blocker may switch the self-repair off. The switch-off is also
    appended to the persisted event log (#731), so every switch-off appears in
    :func:`status`.
    """
    if not detection.triggered:
        raise ValueError("only a triggered detection can be persisted as switched off")
    if not detection.signature:
        raise ValueError("a triggered detection must carry a signature")
    timestamp = now or _utcnow_iso()
    record = _switch_off_record(detection, timestamp)
    _write_switch_off_record(conn, record, updated_at=timestamp)
    _append_event(conn, EVENT_SWITCHED_OFF, timestamp, signature=record["signature"])
    conn.commit()
    return record


def clear_switch_off(conn: sqlite3.Connection) -> bool:
    """Remove any persisted switch-off state; True when a row was removed.

    A single DELETE decides: its rowcount says whether a state was present, so
    no separate read can disagree with the removal.
    """
    removed = _delete_switch_off(conn)
    conn.commit()
    return removed


def is_valid_repair_issue(value: Any) -> bool:
    """Whether *value* can be a stored repair issue number: a positive int."""
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def stored_test_ids(record: dict[str, Any]) -> list[str]:
    """The flagged test ids stored in a switch-off *record*'s signature (#731).

    The signature is the JSON array of the sorted, deduplicated node ids the
    repeated blocker flagged, so the ids the repair must clear on main are
    recovered from it. Anything unreadable yields no ids - a repair check
    without ids is no verdict, never a pass.
    """
    try:
        ids = json.loads(record.get("signature") or "")
    except ValueError:
        return []
    if not isinstance(ids, list):
        return []
    return [item for item in ids if isinstance(item, str) and item]


def read_events(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    """The persisted gate switch events, oldest first; [] when none or unreadable.

    A corrupt or malformed log reads as empty: a broken log must never hide
    the switch-off state it accompanies, and must never fabricate events.
    """
    raw = get_setting(conn, EVENTS_SETTING_KEY)
    if raw is None:
        return []
    try:
        data = json.loads(raw)
    except ValueError:
        return []
    if not isinstance(data, list):
        return []
    events: list[dict[str, Any]] = []
    for item in data:
        if (
            isinstance(item, dict)
            and isinstance(item.get("event"), str)
            and bool(item["event"])
            and isinstance(item.get("at"), str)
            and bool(item["at"])
        ):
            events.append(item)
    return events


def _append_event(
    conn: sqlite3.Connection, event: str, timestamp: str, **fields: Any
) -> dict[str, Any]:
    """Append one switch event to the log without committing; returns the entry.

    The log is capped at ``EVENTS_MAX`` entries (oldest dropped), so a
    long-lived database cannot grow it without bound.
    """
    entry: dict[str, Any] = {"event": event, "at": timestamp}
    for key, value in fields.items():
        if value is not None:
            entry[key] = value
    events = read_events(conn)
    events.append(entry)
    conn.execute(
        """
        INSERT INTO service_settings (key, value, updated_at)
        VALUES (?, ?, ?)
        ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at
        """,
        (EVENTS_SETTING_KEY, json.dumps(events[-EVENTS_MAX:]), timestamp),
    )
    return entry


def set_repair_issue(
    conn: sqlite3.Connection, issue_number: int, *, now: str | None = None
) -> dict[str, Any] | None:
    """Record *issue_number* as the repair issue of the persisted switch-off state.

    Returns the updated record, or None when no valid switch-off state exists
    (with the gate on there is no repair issue to store). The issue number must
    be a positive integer; anything else is a bug, not a repair issue.
    """
    if not is_valid_repair_issue(issue_number):
        raise ValueError(f"repair issue must be a positive integer, got {issue_number!r}")
    record = read_switch_off_state(conn)
    if record is None:
        return None
    record["repair_issue"] = int(issue_number)
    _write_switch_off_record(conn, record, updated_at=now or _utcnow_iso())
    conn.commit()
    return record


def mark_needs_owner(conn: sqlite3.Connection, *, now: str | None = None) -> dict[str, Any] | None:
    """Mark the persisted switch-off state ``needs_owner`` (#731); returns the record.

    Set when the one verification run on the new main after the repair issue
    merged did not pass: the gate stays off and no further automatic switch-on
    is tried for that issue. None when no valid switch-off state exists.
    """
    record = read_switch_off_state(conn)
    if record is None:
        return None
    timestamp = now or _utcnow_iso()
    record["needs_owner"] = True
    record["needs_owner_at"] = timestamp
    _write_switch_off_record(conn, record, updated_at=timestamp)
    conn.commit()
    return record


def switch_on(
    conn: sqlite3.Connection, *, now: str | None = None, **event_fields: Any
) -> bool:
    """Switch the gate back on (#731): log ``gate_switched_on`` and clear the state.

    The event is appended and the switch-off row removed in one commit, so a
    crash between the two cannot leave a half-switched gate. Returns True when
    a switch-off state was actually removed.
    """
    timestamp = now or _utcnow_iso()
    _append_event(conn, EVENT_SWITCHED_ON, timestamp, **event_fields)
    removed = _delete_switch_off(conn)
    conn.commit()
    return removed


def _read_boot_id() -> str:
    """The Linux boot id, or "" when it cannot be read (#882 owner tokens)."""
    try:
        return Path("/proc/sys/kernel/random/boot_id").read_text(encoding="ascii").strip()
    except OSError:
        return ""


def _read_process_start_ticks(pid: int) -> str:
    """The starttime field of ``/proc/<pid>/stat``, or "" when unavailable.

    Compared on a same-host liveness check so a recycled pid is not mistaken
    for the original claimer. Field 22 overall; after the comm field the
    remaining fields start at field 3, so starttime is index 19.
    """
    try:
        stat = Path(f"/proc/{pid}/stat").read_text(encoding="ascii")
        return stat.rsplit(")", 1)[1].split()[19]
    except (OSError, IndexError):
        return ""


def _pid_exists(pid: int) -> bool | None:
    """Whether *pid* exists on this host; None when the answer is indeterminate.

    A pid that cannot be probed at all - a numeric value outside the OS
    integer range makes ``os.kill`` raise :class:`OverflowError` - is NOT
    evidence of death: the answer is None and the caller must fall back to
    staleness (#885 review: a malformed pid must never raise out of the claim
    transaction, and for a fresh claim it must read as indeterminate, not
    dead).
    """
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OverflowError:
        return None
    except OSError:
        return True
    return True


def new_claim_owner() -> str:
    """A fresh claim-owner token for this process (#882).

    ``host|pid|boot_id|start_ticks|uuid``: :func:`claim_owner_alive` can decide
    from it whether the owning process is still alive on the same host.
    """
    pid = os.getpid()
    return "|".join(
        [
            socket.gethostname(),
            str(pid),
            _read_boot_id(),
            _read_process_start_ticks(pid),
            uuid.uuid4().hex,
        ]
    )


_PROCESS_CLAIM_OWNER: str | None = None
_PROCESS_CLAIM_OWNER_PID: int | None = None


def process_claim_owner() -> str:
    """This process's claim-owner token, minted once per process (#885).

    The default *owner* of :func:`claim_pending_repair`, so every new claim is
    owned even when the caller passes no explicit token: an owner-less record
    can then only be a legacy one (pre owner tracking), which
    :func:`_force_reclaim_allowed` reclaims only once stale.

    The cache is keyed by the process id (#885 review): a forked child inherits
    the parent's module state, so without the pid check it would reuse the
    parent's token and immediately force-reclaim the live parent's fresh
    default-owned claim through the same-owner shortcut. When the pid changes
    (fork), a fresh token is minted for the child.
    """
    global _PROCESS_CLAIM_OWNER, _PROCESS_CLAIM_OWNER_PID
    pid = os.getpid()
    if _PROCESS_CLAIM_OWNER is None or _PROCESS_CLAIM_OWNER_PID != pid:
        _PROCESS_CLAIM_OWNER = new_claim_owner()
        _PROCESS_CLAIM_OWNER_PID = pid
    return _PROCESS_CLAIM_OWNER


def claim_owner_alive(token: str) -> bool | None:
    """Whether the process that minted *token* is still alive (#882).

    True/False when the token names this host and the pid/boot/start evidence
    answers; None when liveness cannot be determined (another host, an
    unreadable token, or a pid that cannot be probed at all - e.g. a numeric
    value outside the OS integer range, which :func:`_pid_exists` reports as
    indeterminate instead of raising :class:`OverflowError`, #885 review) -
    the caller must then fall back to staleness or refuse.

    Deployment assumption (#885): the same-host answer reads /proc and the
    hostname, so it is only meaningful when every process sharing the database
    runs on this host with this hostname and a shared PID namespace. Two
    containers sharing a database and a hostname but with separate PID
    namespaces would make a live owner in the other container look dead here
    (its pid is invisible in this /proc) and get re-claimed; deploy one host
    per shared database, or give each container a distinct hostname.
    """
    if not isinstance(token, str):
        return None
    parts = token.split("|")
    if len(parts) != 5 or not parts[1].isdigit():
        return None
    host, pid_text, boot, start, _uuid = parts
    if host != socket.gethostname():
        return None
    pid = int(pid_text)
    exists = _pid_exists(pid)
    if exists is None:
        # Malformed pid (out of the OS integer range): indeterminate, not dead.
        return None
    if exists is False:
        return False
    current_boot = _read_boot_id()
    if boot and current_boot and boot != current_boot:
        return False  # pid recycled after a reboot: the claimer is gone
    if start.isdigit():
        current_start = _read_process_start_ticks(pid)
        if current_start and current_start != start:
            return False  # pid recycled within this boot
    return True


def claim_is_stale(claimed_at: Any, now: str | None = None) -> bool:
    """Whether a claim timestamp is older than ``CLAIM_STALE_AFTER_SECONDS``.

    Public wrapper around :func:`_claim_is_stale` for the adoption-side hung
    -claim recovery, which decides from the persisted record alone whether a
    verdict-less claim is old enough to be a hung attempt.
    """
    return _claim_is_stale(claimed_at, now or _utcnow_iso())


def _claim_is_stale(claimed_at: Any, now: str) -> bool:
    """Whether a claim timestamp is older than ``CLAIM_STALE_AFTER_SECONDS``.

    An unparseable timestamp is NOT stale: a corrupt ``claimed_at`` cannot
    prove freshness either, but it must also not let a fresh claim be
    re-claimed on a technicality - only a provably old claim is.
    """
    try:
        claimed = datetime.fromisoformat(str(claimed_at))
        current = datetime.fromisoformat(now)
    except ValueError:
        return False
    if claimed.tzinfo is None:
        claimed = claimed.replace(tzinfo=timezone.utc)
    if current.tzinfo is None:
        current = current.replace(tzinfo=timezone.utc)
    return (current - claimed).total_seconds() > CLAIM_STALE_AFTER_SECONDS


def _force_reclaim_allowed(existing: dict[str, Any], owner: str | None, now: str) -> bool:
    """Whether a *force* re-claim of the verdict-less claimed *existing* record is allowed (#882, #885).

    The decision runs inside the claim's ``BEGIN IMMEDIATE`` write transaction on
    the shared database and depends only on the persisted record and the recorded
    owner's liveness - never on a caller assertion about held locks - so it is
    enforced by the database itself for any two processes sharing it, whatever
    their lock paths.

    #885 review: staleness is decided FIRST, before any liveness probe. A claim
    older than ``CLAIM_STALE_AFTER_SECONDS`` is re-claimed whatever the owner
    token looks like - a live owner whose check hung forever, an indeterminate
    owner (another host, unreadable token), a legacy owner-less record, and a
    malformed token whose pid cannot even be probed (an out-of-range pid used to
    raise :class:`OverflowError` out of the claim transaction, rolling back every
    retry even after the claim expired). Only a FRESH claim probes liveness, and
    it is re-claimed only when the owner is provably dead (the restart case);
    a fresh claim whose owner is alive or indeterminate - including a legacy
    owner-less record, which may still belong to a live process that did not
    stamp an owner - is refused, because two live processes sharing the database
    must not rerun the check concurrently. The same owner can always re-drive
    its own interrupted attempt. The verdict's "run once" survives a stale
    re-claim itself: the re-claim mints a fresh ``claim_token``, so the previous
    owner's late verdict is refused by :func:`record_repair_verdict`.
    """
    existing_owner = existing.get("claim_owner")
    if owner and existing_owner == owner:
        return True
    if _claim_is_stale(existing.get("claimed_at"), now):
        # Stale before probing liveness (#885 review): whatever the token says,
        # the claim is far beyond any legitimate check run.
        return True
    if not existing_owner:
        # Legacy record from before owner tracking (#882): a fresh owner-less
        # claim may still belong to a live process that did not stamp an owner,
        # so it is NOT reclaimed before the staleness limit (#885).
        return False
    alive = claim_owner_alive(str(existing_owner))
    if alive is False:
        return True
    # A live owner (True) or an indeterminate one (None, including a malformed
    # pid): only a stale claim is re-claimed, and this one is fresh.
    return False


def _is_valid_pending_record(data: Any) -> bool:
    """A stored pending record only counts when every required field is typed."""
    if not isinstance(data, dict):
        return False
    if not is_valid_repair_issue(data.get("repair_issue")):
        return False
    if data.get("status") not in _PENDING_STATUSES:
        return False
    if not isinstance(data.get("recorded_at"), str) or not data["recorded_at"]:
        return False
    status = data["status"]
    if status in (PENDING_CLAIMED, PENDING_VERDICT):
        token = data.get("claim_token")
        if not isinstance(token, str) or not token:
            return False
        # #882/#885: the claim owner stays optional on read (legacy claims
        # have none) but, when present, must be a non-empty string. New claims
        # always stamp one (see claim_pending_repair).
        claim_owner = data.get("claim_owner")
        if claim_owner is not None and (not isinstance(claim_owner, str) or not claim_owner):
            return False
    if status == PENDING_VERDICT:
        if not isinstance(data.get("verdict"), str) or not data["verdict"]:
            return False
        report = data.get("report")
        if report is not None and not isinstance(report, dict):
            return False
    return True


def read_pending_repair(conn: sqlite3.Connection) -> dict[str, Any] | None:
    """The persisted pending repair verification record, or None.

    A stored value that is not a complete, valid record reads as None: a
    corrupt pending record must never drive a check run or a gate transition.
    """
    raw = get_setting(conn, PENDING_SETTING_KEY)
    if raw is None:
        return None
    try:
        data = json.loads(raw)
    except ValueError:
        return None
    if _is_valid_pending_record(data):
        return data
    return None


def _write_pending(conn: sqlite3.Connection, record: dict[str, Any], updated_at: str) -> None:
    """Upsert the pending record without committing; the caller owns the transaction."""
    conn.execute(
        """
        INSERT INTO service_settings (key, value, updated_at)
        VALUES (?, ?, ?)
        ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at
        """,
        (PENDING_SETTING_KEY, json.dumps(record), updated_at),
    )


def _delete_pending(conn: sqlite3.Connection) -> bool:
    """Remove the pending record without committing; True when a row was removed."""
    cursor = conn.execute("DELETE FROM service_settings WHERE key = ?", (PENDING_SETTING_KEY,))
    return cursor.rowcount > 0


def record_pending_repair(
    conn: sqlite3.Connection,
    *,
    repair_issue: int,
    experiment_id: str = "",
    merge_sha: str = "",
    now: str | None = None,
) -> bool:
    """Persist the pending repair verification from confirmed merge evidence (#731).

    Returns True when a new pending record was written. The write runs in one
    write transaction together with the switch-off state read, and only happens
    when the state is switched off, is not ``needs_owner``, names *repair_issue*
    as its repair issue, and no pending record exists yet - so a merge of
    another issue, a repeated merge, or a needs_owner state are all no-ops, and
    an older writer can never overwrite a newer pending record. Any failure
    rolls the whole transaction back.
    """
    if not is_valid_repair_issue(repair_issue):
        raise ValueError(f"repair issue must be a positive integer, got {repair_issue!r}")
    timestamp = now or _utcnow_iso()
    owns: bool | None = None
    try:
        owns = _begin_write_transaction(conn)
        state = read_switch_off_state(conn)
        if (
            state is None
            or state.get("needs_owner")
            or state.get("repair_issue") != repair_issue
        ):
            _finish_write_transaction(conn, owns)
            return False
        if read_pending_repair(conn) is not None:
            # Already recorded (or already finished): the processor owns it now.
            _finish_write_transaction(conn, owns)
            return False
        _write_pending(
            conn,
            {
                "repair_issue": int(repair_issue),
                "experiment_id": str(experiment_id or ""),
                "merge_sha": str(merge_sha or ""),
                "recorded_at": timestamp,
                "status": PENDING_PENDING,
            },
            timestamp,
        )
        _finish_write_transaction(conn, owns)
        return True
    except BaseException:
        if owns is not None:
            _abort_write_transaction(conn, owns)
        raise


def claim_pending_repair(
    conn: sqlite3.Connection,
    *,
    repair_issue: int,
    force: bool = False,
    owner: str | None = None,
    now: str | None = None,
) -> dict[str, Any] | None:
    """Atomically claim the one verification run for *repair_issue* (#731, #882, #885).

    Returns the claimed record (with its fresh ``claim_token`` and the stamped
    ``claim_owner`` - *owner* defaults to this process's token
    (:func:`process_claim_owner`), so every new claim is owned), or None when
    the claim is not allowed: no pending record, a different repair issue, a
    verdict already recorded, an already-claimed record (unless *force*), or
    the switch-off state no longer active for this repair issue (cleared,
    reset, or ``needs_owner``). A normal claim only takes a ``pending`` record,
    so two live processes cannot both run the check. *force* re-claims a
    verdict-less ``claimed`` record and exists for the defined restart
    handling of an interrupted check; since #882 the force re-claim of a
    record owned by someone else is gated by :func:`_force_reclaim_allowed`,
    which runs in the same write transaction on the shared database and
    decides purely from the persisted ``claim_owner`` and its liveness: it is
    refused while a fresh claim's owner is provably alive or indeterminate -
    two live processes sharing the database (whatever their lock paths) must
    not rerun the check concurrently - and allowed when it is the same owner,
    when the owner is provably dead (restart recovery), or when the claim is
    stale beyond ``CLAIM_STALE_AFTER_SECONDS`` whatever the liveness answer
    (#885): that last case covers an indeterminate owner, a legacy owner-less
    record, and a live owner whose check hung forever. There is deliberately
    no "serialized caller" bypass: a lock-holding assertion is unverifiable
    inside the database, so the previous review's concurrent-rerun hole stays
    closed by the record itself. The check has no result yet in all allowed
    cases, and a stale re-claim invalidates the previous ``claim_token``, so
    "run once" holds for the verdict too. The claim and the state re-read run
    in one write transaction, so a concurrent writer cannot interleave.
    """
    if not is_valid_repair_issue(repair_issue):
        raise ValueError(f"repair issue must be a positive integer, got {repair_issue!r}")
    # #885: an omitted owner defaults to this process's token, so no new claim
    # is ever owner-less; only legacy (pre owner tracking) records are, and
    # _force_reclaim_allowed reclaims those only once they are stale.
    if not owner:
        owner = process_claim_owner()
    timestamp = now or _utcnow_iso()
    owns: bool | None = None
    try:
        owns = _begin_write_transaction(conn)
        pending = read_pending_repair(conn)
        if (
            pending is None
            or pending["repair_issue"] != repair_issue
            or pending["status"] == PENDING_VERDICT
            or (pending["status"] == PENDING_CLAIMED and not force)
        ):
            _finish_write_transaction(conn, owns)
            return None
        if pending["status"] == PENDING_CLAIMED and not _force_reclaim_allowed(
            pending, owner, timestamp
        ):
            _finish_write_transaction(conn, owns)
            return None
        state = read_switch_off_state(conn)
        if (
            state is None
            or state.get("needs_owner")
            or state.get("repair_issue") != repair_issue
        ):
            _finish_write_transaction(conn, owns)
            return None
        token = uuid.uuid4().hex
        pending["status"] = PENDING_CLAIMED
        pending["claim_token"] = token
        pending["claimed_at"] = timestamp
        pending["claim_owner"] = str(owner)
        _write_pending(conn, pending, timestamp)
        _finish_write_transaction(conn, owns)
        return dict(pending)
    except BaseException:
        if owns is not None:
            _abort_write_transaction(conn, owns)
        raise


def record_repair_verdict(
    conn: sqlite3.Connection,
    *,
    claim_token: str,
    repair_issue: int,
    verdict: str,
    tails: dict[str, str] | None = None,
    commit: str = "",
    now: str | None = None,
) -> bool:
    """Write the one timing-check *verdict* while the claim still holds (#731).

    Returns True when the verdict was persisted. The whole update - verdict,
    report flags, and the gate transition - runs in one write transaction and
    only while the pending record is still claimed with *claim_token* for
    *repair_issue*: a re-entrant or interrupted attempt with a stale token, or
    a record another writer replaced meanwhile, changes nothing (False), so a
    result can never clear or mark the wrong repair. The transition itself is
    additionally conditioned on the *current* switch-off record still naming
    this repair issue and not being ``needs_owner``:

    - ``verdict == "ok"``: append ``gate_switched_on`` and clear the switch-off
      state (the gate is on again), and leave the pending record with open
      report flags so the issue close is retried, not rerun;
    - anything else: mark the switch-off record ``needs_owner`` (the gate
      stays off, no further automatic switch-on for this issue) and keep the
      pending record for the single owner comment.
    """
    if not isinstance(verdict, str) or not verdict:
        raise ValueError("verdict must be a non-empty string")
    timestamp = now or _utcnow_iso()
    owns: bool | None = None
    try:
        owns = _begin_write_transaction(conn)
        pending = read_pending_repair(conn)
        if (
            pending is None
            or pending["status"] != PENDING_CLAIMED
            or pending.get("claim_token") != claim_token
            or pending["repair_issue"] != repair_issue
        ):
            _finish_write_transaction(conn, owns)
            return False
        state = read_switch_off_state(conn)
        transition = (
            state is not None
            and state.get("repair_issue") == repair_issue
            and not state.get("needs_owner")
        )
        if verdict == "ok":
            if transition:
                _append_event(
                    conn, EVENT_SWITCHED_ON, timestamp,
                    repair_issue=repair_issue, commit=(commit or None),
                )
                _delete_switch_off(conn)
        else:
            if transition:
                state["needs_owner"] = True
                state["needs_owner_at"] = timestamp
                _write_switch_off_record(conn, state, updated_at=timestamp)
        pending["status"] = PENDING_VERDICT
        pending["verdict"] = verdict
        pending["tails"] = {str(k): str(v) for k, v in (tails or {}).items()}
        pending["commit"] = str(commit or "")
        pending["verdict_at"] = timestamp
        pending["report"] = {"comment_posted": False, "issue_closed": False}
        _write_pending(conn, pending, timestamp)
        _finish_write_transaction(conn, owns)
        return True
    except BaseException:
        if owns is not None:
            _abort_write_transaction(conn, owns)
        raise


def mark_repair_reported(
    conn: sqlite3.Connection,
    *,
    repair_issue: int,
    comment_posted: bool = False,
    issue_closed: bool = False,
    now: str | None = None,
) -> dict[str, Any] | None:
    """Record finished reporting work for the pending repair (#731).

    Sets the given report flags on the verdict record and removes the pending
    record once reporting is complete - the comment is posted, plus the issue
    close on a pass - so the repair is fully done exactly once. Returns the
    updated record, or None when it was removed (finished) or no matching
    verdict record exists.
    """
    timestamp = now or _utcnow_iso()
    owns: bool | None = None
    try:
        owns = _begin_write_transaction(conn)
        pending = read_pending_repair(conn)
        if (
            pending is None
            or pending["status"] != PENDING_VERDICT
            or pending["repair_issue"] != repair_issue
        ):
            _finish_write_transaction(conn, owns)
            return None
        report = dict(pending.get("report") or {})
        if comment_posted:
            report["comment_posted"] = True
        if issue_closed:
            report["issue_closed"] = True
        complete = bool(report.get("comment_posted")) and (
            bool(report.get("issue_closed")) if pending.get("verdict") == "ok" else True
        )
        if complete:
            _delete_pending(conn)
            _finish_write_transaction(conn, owns)
            return None
        pending["report"] = report
        _write_pending(conn, pending, timestamp)
        _finish_write_transaction(conn, owns)
        return dict(pending)
    except BaseException:
        if owns is not None:
            _abort_write_transaction(conn, owns)
        raise


def clear_pending_repair(conn: sqlite3.Connection) -> bool:
    """Remove any persisted pending repair record; True when a row was removed."""
    removed = _delete_pending(conn)
    conn.commit()
    return removed


def pending_repair_summary(record: dict[str, Any]) -> dict[str, Any]:
    """The status-facing summary of a pending repair record (no secrets, no paths)."""
    summary: dict[str, Any] = {
        "repair_issue": record["repair_issue"],
        "status": record["status"],
        "recorded_at": record["recorded_at"],
    }
    for key in ("experiment_id", "merge_sha", "verdict", "commit", "verdict_at"):
        if record.get(key):
            summary[key] = record[key]
    return summary


def _begin_write_transaction(conn: sqlite3.Connection) -> bool:
    """Start the scan+read+write transaction; True when this call owns it.

    ``BEGIN IMMEDIATE`` takes the write lock up front, so a concurrent scan on
    another connection cannot interleave between the window read and the
    setting write (an older scan can never persist after a newer one). When
    the caller already has a transaction open, a SAVEPOINT nests inside it.
    """
    if conn.in_transaction:
        conn.execute(f"SAVEPOINT {_SAVEPOINT}")
        return False
    conn.execute("BEGIN IMMEDIATE")
    return True


def _finish_write_transaction(conn: sqlite3.Connection, owns: bool) -> None:
    if owns:
        conn.commit()
    else:
        conn.execute(f"RELEASE SAVEPOINT {_SAVEPOINT}")


def _abort_write_transaction(conn: sqlite3.Connection, owns: bool) -> None:
    if owns:
        conn.rollback()
    else:
        conn.execute(f"ROLLBACK TO SAVEPOINT {_SAVEPOINT}")
        conn.execute(f"RELEASE SAVEPOINT {_SAVEPOINT}")


def check_and_persist_conn(
    conn: sqlite3.Connection, *, window: int = REPEAT_WINDOW, now: str | None = None
) -> GateSelfRepairResult:
    """Detect a repeated timing-check blocker on *conn* and persist the state.

    *conn* must come from :func:`modules.run_store.init_db` (the experiments
    and service_settings tables exist there). The window scan, the state read,
    and the setting update run in one write transaction; any failure rolls the
    whole transaction back, so a crash or interruption halfway leaves the
    previously persisted state untouched. When the last *window* finished
    experiments share one timing-check failure, the switch-off state is
    written - but an identical retry (same signature and experiment ids)
    preserves the existing record, timestamps included, and reports
    ``changed=False``. When they do not and a valid state was persisted
    before, it is cleared - the blocker no longer repeats, so the gate resets.
    """
    window = _validate_window(window)
    timestamp = now or _utcnow_iso()
    owns: bool | None = None
    try:
        owns = _begin_write_transaction(conn)
        detection = detect_repeated_blocker(conn, window=window)
        existing = read_switch_off_state(conn)
        if detection.triggered:
            record = _switch_off_record(detection, timestamp)
            identical = (
                existing is not None
                and existing.get("signature") == record["signature"]
                and existing.get("experiment_ids") == record["experiment_ids"]
            )
            if not identical:
                _write_switch_off_record(conn, record)
                # #731: every switch-off is logged and appears in status().
                _append_event(
                    conn, EVENT_SWITCHED_OFF, timestamp, signature=record["signature"]
                )
            changed = not identical
        elif existing is not None:
            changed = _delete_switch_off(conn)
            if changed:
                # The blocker no longer repeats, so the gate is on again.
                _append_event(conn, EVENT_SWITCHED_ON, timestamp, reason="reset")
        else:
            changed = False
        _finish_write_transaction(conn, owns)
    except BaseException:
        if owns is not None:
            _abort_write_transaction(conn, owns)
        raise
    return GateSelfRepairResult(
        triggered=detection.triggered,
        signature=detection.signature,
        experiment_ids=detection.experiment_ids,
        switched_off=detection.triggered,
        changed=changed,
    )


def check_and_persist(
    db_path: str = DEFAULT_DB_PATH, *, window: int = REPEAT_WINDOW, now: str | None = None
) -> GateSelfRepairResult:
    """Open *db_path*, then :func:`check_and_persist_conn` on it."""
    conn = init_db(db_path)
    try:
        return check_and_persist_conn(conn, window=window, now=now)
    finally:
        conn.close()


def is_switched_off_at(db_path: str = DEFAULT_DB_PATH) -> bool:
    """Whether the switch-off state is persisted in the database at *db_path*.

    This is the read side for part 2b: any process can ask whether the
    self-repair switch is off without constructing an ExperimentService.
    """
    conn = init_db(db_path)
    try:
        return is_switched_off(conn)
    finally:
        conn.close()


def status(db_path: str = DEFAULT_DB_PATH) -> dict[str, Any]:
    """The gate self-repair status block for the public API (#852, #731).

    Opens *db_path* read-only - a missing database is never created - and
    reports the persisted switch-off state: ``switched_off`` and ``available``,
    plus the record's ``signature``, ``experiment_ids`` and ``detected_at``
    while the switch is off. ``available`` is False when the database could not
    be read; an unreadable or corrupt record still counts as not switched off,
    so a broken gate never looks switched off in the API. The database path
    never appears in the result.

    ``events`` (#731) always lists the persisted switch events
    (``gate_switched_off`` / ``gate_switched_on``, oldest first) whenever the
    database is readable, so every switch-on/off is visible here - also after
    the state itself was cleared by a switch-on. ``pending_repair`` (#731)
    appears while a repair verification merged but has not finished reporting.
    """
    info: dict[str, Any] = {"switched_off": False, "available": False, "events": []}
    try:
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    except sqlite3.Error:
        return info
    try:
        record = read_switch_off_state(conn)
    except sqlite3.Error:
        return info
    try:
        events = read_events(conn)
    except sqlite3.Error:
        events = []
    try:
        pending = read_pending_repair(conn)
    except sqlite3.Error:
        pending = None
    finally:
        conn.close()
    info["available"] = True
    info["events"] = events
    if pending is not None:
        info["pending_repair"] = pending_repair_summary(pending)
    if record is not None:
        info["switched_off"] = True
        info["signature"] = record["signature"]
        info["experiment_ids"] = list(record["experiment_ids"])
        info["detected_at"] = record["detected_at"]
        if record.get("repair_issue") is not None:
            info["repair_issue"] = record["repair_issue"]
        if record.get("needs_owner"):
            info["needs_owner"] = True
    return info
