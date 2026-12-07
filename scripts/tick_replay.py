"""Tick replay CLI, part 3 of #755 (#947): replay the run_store's finished experiments.

Usage::

    python scripts/tick_replay.py --since 2026-11-06 [--until 2026-12-06] \
        --policy provider_cooldown,issue_loop_guard [--providers codex,claude] \
        [--json] [--db PATH]

The script opens the run_store SQLite database read-only (``mode=ro``, never
created, never written) and maps every finished experiment (terminal status
with both an implementation start and an end) to the row dicts of
:mod:`modules.tick_replay`: ``implementation_started_at``/``ended_at`` become
``started_at``/``ended_at``, the issue number comes from ``source_type`` /
``source_id``, ``implementation_provider`` becomes ``provider`` and
``implementation_runtime_ms`` becomes ``duration`` in seconds. A run counts as
merged when its ``experiment_adoptions`` row is ``adopted``.

It then calls :func:`modules.tick_replay.replay` over those rows and prints the
report: actual vs simulated paid starts in ``[--since, --until)``, saved
starts, lost merges and the first 5 skips. ``--json`` prints the same report as
JSON (``dataclasses.asdict`` of the :class:`~modules.tick_replay.Report`).

The configured provider list is passed to the replay (#950) so a policy like
``provider_cooldown`` counts a configured provider that has never run:
``--providers`` sets it explicitly, and by default it is the live system's
configuration - the ``AGENT_CODING_PROVIDER`` pin if set, else the
``AGENT_CODING_PROVIDERS`` allow list (all known providers when unset), the
same list ``modules/nexus_initiative`` treats as usable.

An unknown ``--policy`` name, or an empty policy list (``--policy ""`` or
``--policy ",,"``), exits with code 2 and lists the valid names.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from modules.run_store.schema import DEFAULT_DB_PATH  # noqa: E402
from modules.tick_replay import POLICIES, Report, replay  # noqa: E402

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_UNKNOWN_POLICY = 2

# Terminal statuses of the experiments table, mirrored from
# modules/experiment_service/models._TERMINAL_STATUSES so this script stays
# importable without the service package.
FINISHED_STATUSES = (
    "rejected",
    "succeeded",
    "failed",
    "timed_out",
    "needs_review",
    "cancelled",
    "interrupted",
    "retired",
)

# An experiment counts as merged when its adoption row reached this status
# (modules/local_shadow_replay.MERGED_ADOPTION_STATUS).
MERGED_ADOPTION_STATUS = "adopted"

# source_type values whose source_id is a GitHub issue number
# (modules/experiment_service/service_parts/records.py writes "issue").
ISSUE_SOURCE_TYPES = ("issue", "github_issue")

_EXPERIMENT_COLUMNS = """
    id, implementation_started_at, ended_at, source_type, source_id,
    implementation_provider, status, error, diff_text,
    implementation_usage_json, implementation_runtime_ms
"""


def connect_read_only(db_path: str) -> sqlite3.Connection:
    """Open the run_store with ``mode=ro``: never created, never written."""
    path = Path(db_path)
    if not path.is_file():
        raise FileNotFoundError(f"database not found: {db_path}")
    uri = f"{path.resolve().as_uri()}?mode=ro"
    return sqlite3.connect(uri, uri=True)


def _merged_experiment_ids(conn: sqlite3.Connection) -> set[str]:
    """Ids of experiments whose adoption row is ``adopted`` (merged)."""
    table = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='experiment_adoptions'"
    ).fetchone()
    if table is None:
        return set()
    return {
        str(row[0])
        for row in conn.execute(
            "SELECT experiment_id FROM experiment_adoptions WHERE status = ?",
            (MERGED_ADOPTION_STATUS,),
        )
    }


def row_from_record(record: Mapping[str, Any], merged_ids: set[str]) -> dict[str, Any]:
    """Map one experiments row to the part-1 replay row dict."""
    issue: Any = None
    if str(record["source_type"] or "") in ISSUE_SOURCE_TYPES and record["source_id"]:
        source_id = str(record["source_id"])
        issue = int(source_id) if source_id.isdigit() else source_id
    runtime_ms = record["implementation_runtime_ms"]
    return {
        "id": record["id"],
        "started_at": record["implementation_started_at"],
        "ended_at": record["ended_at"],
        "issue": issue,
        "provider": record["implementation_provider"],
        "status": record["status"],
        "error": record["error"],
        "diff_text": record["diff_text"],
        "implementation_usage_json": record["implementation_usage_json"],
        "duration": (float(runtime_ms) / 1000.0) if runtime_ms is not None else None,
        "merged": str(record["id"]) in merged_ids,
    }


def load_rows(db_path: str) -> list[dict[str, Any]]:
    """All finished experiments of the run_store as replay row dicts, read-only."""
    conn = connect_read_only(db_path)
    try:
        conn.row_factory = sqlite3.Row
        merged_ids = _merged_experiment_ids(conn)
        marks = ", ".join("?" for _ in FINISHED_STATUSES)
        records = conn.execute(
            f"""SELECT {_EXPERIMENT_COLUMNS}
                FROM experiments
                WHERE status IN ({marks})
                  AND implementation_started_at IS NOT NULL
                  AND implementation_started_at != ''
                  AND ended_at IS NOT NULL
                  AND ended_at != ''
            """,
            FINISHED_STATUSES,
        ).fetchall()
        return [row_from_record(record, merged_ids) for record in records]
    finally:
        conn.close()


def parse_date(value: str) -> datetime:
    """``--since``/``--until`` value: a YYYY-MM-DD date at midnight UTC."""
    try:
        return datetime.strptime(value, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"expected YYYY-MM-DD, got {value!r}"
        ) from None


def parse_policy_names(value: str) -> list[str]:
    """Split the ``--policy`` value at commas, dropping blank entries."""
    return [name.strip() for name in value.split(",") if name.strip()]


def parse_providers(value: str) -> list[str]:
    """Split the ``--providers`` value at commas, dropping blank entries."""
    return [name.strip() for name in value.split(",") if name.strip()]


def configured_providers() -> list[str]:
    """The configured provider list of the live tick (#950): the pinned
    provider when ``AGENT_CODING_PROVIDER`` is set, else the
    ``AGENT_CODING_PROVIDERS`` allow list (all known providers when unset).

    Mirrors ``modules/nexus_initiative._providers_cooling_down`` so the replay
    counts the same providers as in play. Imported lazily to keep this script
    importable without the worker modules.
    """
    from modules import coding_provider

    pinned = coding_provider.pinned_provider()
    if pinned is not None:
        return [pinned]
    return coding_provider.allowed_providers()


def select_policies(names: Sequence[str]) -> list[str]:
    """Resolve the comma-separated ``--policy`` names, in given order.

    Raises :class:`ValueError` listing the valid names for an unknown one or
    for an empty list (``--policy ""``, ``--policy ",,"``, ``--policy " , "``):
    the replay needs at least one policy, otherwise it silently reports
    "nothing saved" for a typo.
    """
    valid = ", ".join(sorted(POLICIES))
    if not names:
        raise ValueError(f"no policy given (valid policies: {valid})")
    unknown = [name for name in names if name not in POLICIES]
    if unknown:
        raise ValueError(
            f"unknown policy: {', '.join(unknown)} (valid policies: {valid})"
        )
    return list(names)


def format_text(
    report: Report,
    *,
    since: datetime,
    until: datetime | None,
    policies: Sequence[str],
    providers: Sequence[str] | None = None,
) -> str:
    window = f"{since.isoformat()} .. {(until.isoformat() if until else 'open')}"
    lines = [
        f"window: {window}",
        f"policies: {','.join(policies)}",
        f"providers: {','.join(providers) if providers else 'none'}",
        f"actual starts: {report.actual_starts}",
        f"simulated starts: {report.simulated_starts}",
        f"saved starts: {report.saved}",
        f"lost merges: {report.lost_merges}",
        f"skips (first {len(report.skips)}):",
    ]
    for index, skip in enumerate(report.skips, start=1):
        row = skip["row"]
        lines.append(
            f"  {index}. id={row.get('id')} issue={row.get('issue')} "
            f"provider={row.get('provider')} started_at={row.get('started_at')} "
            f"status={row.get('status')} merged={skip['merged']}"
        )
        lines.append(f"     reason: {skip['reason']}")
        if len(skip["reasons"]) > 1:
            lines.append("     reasons: " + " | ".join(skip["reasons"]))
    if not report.skips:
        lines.append("  none")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tick_replay.py",
        description="Replay the run_store's finished experiments with tick policies "
        "(read-only; #947, part 3 of #755).",
    )
    parser.add_argument(
        "--db",
        default=DEFAULT_DB_PATH,
        help=f"run_store SQLite path (default: AGENT_DB_PATH or {DEFAULT_DB_PATH})",
    )
    parser.add_argument(
        "--since",
        required=True,
        type=parse_date,
        metavar="YYYY-MM-DD",
        help="first day of the replay window (inclusive, UTC)",
    )
    parser.add_argument(
        "--until",
        type=parse_date,
        default=None,
        metavar="YYYY-MM-DD",
        help="day after the last replayed start (exclusive, UTC); default: open",
    )
    parser.add_argument(
        "--policy",
        required=True,
        metavar="a,b",
        help="comma-separated policy names (valid: " + ", ".join(sorted(POLICIES)) + ")",
    )
    parser.add_argument(
        "--providers",
        default=None,
        metavar="a,b",
        help="comma-separated configured provider list counted by provider_cooldown "
             "(#950); default: the AGENT_CODING_PROVIDER pin or the "
             "AGENT_CODING_PROVIDERS allow list",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="print the report as JSON instead of text",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        policies = select_policies(parse_policy_names(args.policy))
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_UNKNOWN_POLICY
    try:
        rows = load_rows(args.db)
    except (FileNotFoundError, sqlite3.Error) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_ERROR
    # #950: pass the configured provider list in, so a configured provider
    # that has never run is counted by provider_cooldown.
    providers = (
        parse_providers(args.providers)
        if args.providers is not None
        else configured_providers()
    )
    report = replay(
        rows,
        [POLICIES[name] for name in policies],
        start=args.since,
        end=args.until,
        providers=providers,
    )
    if args.json:
        print(json.dumps(dataclasses.asdict(report), indent=2))
    else:
        print(format_text(report, since=args.since, until=args.until,
                          policies=policies, providers=providers))
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
