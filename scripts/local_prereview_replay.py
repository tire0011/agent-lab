"""Local pre-review replay CLI (#1076): would the free local model find the blocker?

Usage::

    python scripts/local_prereview_replay.py --limit N [--via home-gpu|vm] [--dry-run] \
        [--db PATH] [--repo-root PATH] [--mailbox-dir PATH] [--out PATH] \
        [--provider local|gemini_free|codestral_free]

The script opens the run store read-only (``mode=ro``, never created, never
written), takes the last ``--limit`` review-blocked experiments (adoption
``failed`` with a ``Review by ...`` reason) plus the last ``--limit``
merged-without-block experiments (adoption ``adopted``/``succeeded``),
rebuilds each diff with ``git diff <base>..<branch>`` in the repo (experiments
whose refs are gone are skipped and counted), and asks the local model for a
pre-review through :func:`modules.home_gpu_batch_lane.run_prompt` with
``kind='review_draft'`` - which falls back to the VM llama-server when the PC
is off. ``--via vm`` skips the mailbox and runs the VM local model directly.

``--provider`` (#1170) selects the model arm: ``local`` (default, the ``--via``
lane above), ``gemini_free`` or ``codestral_free``. The free arms send the
unchanged :func:`modules.prereview_replay.prompt` text through
:mod:`modules.prereview_providers` (the ``config/models.json`` registry,
free-cost entries only). A missing free-tier key exits with a clear
``provider_unavailable`` message before any case runs; there is never a paid
fallback. Each stored row carries ``provider``, ``model``, ``latency_s``, the
hit/missed paid findings and a ``false_block`` flag (a blocking claim on a PR
that merged without a follow-up; merged PRs whose review opened a ``Review
follow-up for #N`` issue are marked ``followed_up`` and never count).

It prints one JSON report: recall on the blocked diffs (share of paid findings
the local answer caught), the false-alarm share on the clean diffs (any
blocking claim at all), how many cases were skipped, and tok/s plus the host
used. ``--dry-run`` only lists the cases and makes no model call. The report
also embeds ``summarize(cases)`` per provider and ``summary_markdown``; the
Markdown table is printed to stderr so stdout stays one JSON document.

``--out PATH`` appends one JSON line per case as soon as it is measured, so
an interrupted run keeps what it finished (suggested path:
``state/prereview_replay/<date>.jsonl``). On the next run with the same
``--out``, successful answers and explicit skips are skipped
(counted under ``resumed``) and included in the report - but only rows
measured with the same ``--provider`` are resumed, so each arm keeps its own
measurement (use a separate ``--out`` per provider). Failed calls are retried.
"""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import subprocess
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable, Sequence

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from modules import prereview_replay as prereview  # noqa: E402
from modules import prereview_providers  # noqa: E402
from modules.home_gpu_batch_lane import (  # noqa: E402
    HOST_HOME_GPU,
    HOST_VM,
    DEFAULT_MAX_TOKENS,
    LaneResult,
    run_local,
    run_prompt,
)
from modules.prereview_providers import (  # noqa: E402
    PROVIDER_LOCAL,
    PROVIDERS,
    ProviderUnavailableError,
)
from modules.review_size_stats import resolve_branch_ref  # noqa: E402
from modules.run_store.schema import DEFAULT_DB_PATH  # noqa: E402

EXIT_OK = 0
EXIT_ERROR = 1
#: A free-tier arm whose key is not configured (#1170): no paid fallback.
EXIT_PROVIDER_UNAVAILABLE = 2

#: Adoption statuses that count as merged without a review block
#: (modules/review_size_stats._MERGED_ADOPTION_STATUSES).
MERGED_ADOPTION_STATUSES = ("adopted", "succeeded")

#: The adoption reason prefix that marks a paid review block
#: (modules/review_size_stats.REVIEW_BLOCK_PREFIX).
REVIEW_BLOCK_PREFIX = "Review by "

_SYSTEM = (
    "You are a strict code reviewer. Answer only in the requested format: "
    "one '(N) <file path>: <problem>' line per blocking problem, or NONE."
)

_CASE_COLUMNS = """
    e.id AS id, e.source_type AS source_type, e.source_id AS source_id,
    e.goal AS goal, e.branch_name AS branch_name, e.base_commit_sha AS base_commit_sha,
    a.reason AS reason, a.ended_at AS adoption_ended_at
"""


@dataclass(frozen=True, slots=True)
class ReplayCase:
    """One experiment selected for the replay."""

    experiment_id: str
    issue: str
    title: str
    branch: str
    base: str
    reason: str
    blocked: bool
    #: A merged case whose review opened a follow-up issue (#1170): a
    #: blocking claim on it is not a false block.
    followed_up: bool = False


def connect_read_only(db_path: str) -> sqlite3.Connection:
    """Open the run store with ``mode=ro``: never created, never written."""
    path = Path(db_path)
    if not path.is_file():
        raise FileNotFoundError(f"database not found: {db_path}")
    uri = f"{path.resolve().as_uri()}?mode=ro"
    return sqlite3.connect(uri, uri=True)


def issue_title(goal: str) -> str:
    """The first non-empty line of the experiment goal (as the hunk replay does)."""
    for line in str(goal or "").splitlines():
        if line.strip():
            return line.strip()[:200]
    return ""


def _case(row: sqlite3.Row, *, blocked: bool) -> ReplayCase:
    source_id = str(row["source_id"] or "")
    return ReplayCase(
        experiment_id=str(row["id"]),
        issue=source_id,
        title=issue_title(str(row["goal"] or "")),
        branch=str(row["branch_name"] or ""),
        base=str(row["base_commit_sha"] or ""),
        reason=str(row["reason"] or ""),
        blocked=blocked,
    )


def load_cases(db_path: str, limit: int) -> tuple[list[ReplayCase], list[ReplayCase]]:
    """The last *limit* review-blocked and *limit* merged-without-block experiments.

    Read-only. Returns ``(blocked, clean)``; both need a stored branch and base
    to rebuild their diff.
    """
    limit = max(1, int(limit))
    conn = connect_read_only(db_path)
    try:
        conn.row_factory = sqlite3.Row
        merged_marks = ", ".join("?" for _ in MERGED_ADOPTION_STATUSES)
        blocked = [
            _case(row, blocked=True)
            for row in conn.execute(
                f"""SELECT {_CASE_COLUMNS}
                    FROM experiments e
                    JOIN experiment_adoptions a ON a.experiment_id = e.id
                    WHERE a.status = 'failed'
                      AND a.reason LIKE ?
                      AND e.branch_name IS NOT NULL AND e.branch_name != ''
                      AND e.base_commit_sha IS NOT NULL AND e.base_commit_sha != ''
                    ORDER BY a.ended_at DESC, e.id DESC
                    LIMIT ?""",
                (REVIEW_BLOCK_PREFIX + "%", limit),
            ).fetchall()
        ]
        clean = [
            _case(row, blocked=False)
            for row in conn.execute(
                f"""SELECT {_CASE_COLUMNS}
                    FROM experiments e
                    JOIN experiment_adoptions a ON a.experiment_id = e.id
                    WHERE a.status IN ({merged_marks})
                      AND e.branch_name IS NOT NULL AND e.branch_name != ''
                      AND e.base_commit_sha IS NOT NULL AND e.base_commit_sha != ''
                    ORDER BY a.ended_at DESC, e.id DESC
                    LIMIT ?""",
                (*MERGED_ADOPTION_STATUSES, limit),
            ).fetchall()
        ]
        followed = prereview.followed_up_issues(
            row["goal"] for row in conn.execute(
                """SELECT goal FROM experiments
                   WHERE goal LIKE '%follow-up for #%'
                      OR goal LIKE '%outside change from review of #%'"""
            ).fetchall()
        )
        clean = [
            replace(case, followed_up=True) if case.issue in followed else case
            for case in clean
        ]
        return blocked, clean
    finally:
        conn.close()


def rebuild_diff(repo_root: str, base: str, branch: str) -> str | None:
    """``git diff <base>..<branch>``, or ``None`` when a ref is gone.

    Local only: no fetch, no network. A missing branch, a missing base or a
    failed diff all mean the case is skipped, never counted as a miss.
    """
    ref = resolve_branch_ref(repo_root, branch)
    if ref is None or not base:
        return None
    try:
        proc = subprocess.run(
            ["git", "diff", "--no-color", "--no-ext-diff", base, ref, "--"],
            cwd=repo_root, capture_output=True, text=True, timeout=120,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    return proc.stdout


def _payload(prompt_text: str) -> dict[str, Any]:
    return {"prompt": prompt_text, "system": _SYSTEM, "max_tokens": DEFAULT_MAX_TOKENS}


def _tok_per_s(answer: str, elapsed_s: float, result: Any) -> float | None:
    """Completion tok/s of one answer: measured when the lane reports it."""
    completion = getattr(result, "completion_tokens", None)
    seconds = getattr(result, "seconds", None)
    if isinstance(completion, (int, float)) and isinstance(seconds, (int, float)) and seconds > 0:
        return float(completion) / float(seconds)
    if elapsed_s > 0:
        return max(1, len(answer) // 4) / elapsed_s
    return None


def replay(
    blocked: Sequence[ReplayCase],
    clean: Sequence[ReplayCase],
    *,
    repo_root: str,
    run_prompt: Callable[[str, dict[str, Any]], Any],
    dry_run: bool = False,
    out_path: str | None = None,
    done_ids: set[str] | None = None,
    provider: str = PROVIDER_LOCAL,
) -> dict[str, Any]:
    """Run the replay and return the JSON report dict.

    *run_prompt* is called as ``run_prompt('review_draft', payload)`` and must
    return an object with ``host`` and ``answer`` (optionally ``seconds``,
    ``completion_tokens``, ``model`` and ``provider``). With *dry_run* no case
    is diffed or sent: the report only lists them. *provider* labels every
    stored row (#1170) and selects which stored rows are resumed.

    Read completed results from *out_path* and score them alongside new ones.
    An optional *done_ids* restricts which stored records are reused. Only
    records stored with the same *provider* are resumed (rows without a
    ``provider`` key are pre-#1170 local-arm checkpoints), so one ``--out``
    file never mixes two arms' measurements.
    """
    stored = prereview.load_completed(out_path) if out_path and not dry_run else {}
    stored = {
        key: record for key, record in stored.items()
        if str(record.get("provider") or PROVIDER_LOCAL) == provider
    }
    report: dict[str, Any] = {
        "dry_run": bool(dry_run),
        "provider": provider,
        "blocked": {"cases": len(blocked), "skipped": 0, "answered": 0,
                    "findings": 0, "hits": 0, "recall": None},
        "clean": {"cases": len(clean), "skipped": 0, "answered": 0,
                  "false_alarms": 0, "false_alarm_share": None},
        "skipped": 0,
        "resumed": 0,
        "calls": 0,
        "total_seconds": 0.0,
        "errors": 0,
        "host": None,
        "tok_per_s": None,
        "out_path": out_path,
        "cases": [],
        "summary": {},
        "summary_markdown": "",
    }
    if dry_run:
        for case in (*blocked, *clean):
            report["cases"].append({
                "experiment_id": case.experiment_id, "issue": case.issue,
                "blocked": case.blocked, "branch": case.branch, "base": case.base,
                "provider": provider,
                "resumed": case.experiment_id in (done_ids or ()),
            })
        return report

    tok_rates: list[float] = []
    hosts: set[str] = set()

    def run_case(case: ReplayCase) -> None:
        entry: dict[str, Any] = {
            "experiment_id": case.experiment_id, "issue": case.issue,
            "blocked": case.blocked, "branch": case.branch, "base": case.base,
            "provider": provider, "model": None,
        }
        previous = stored.get(case.experiment_id)
        if previous and (done_ids is None or case.experiment_id in done_ids):
            entry.update(previous, resumed=True)
            report["resumed"] += 1
            report["cases"].append(entry)
            return
        diff = rebuild_diff(repo_root, case.base, case.branch)
        report["cases"].append(entry)
        if diff is None:
            entry["skipped"] = True
            if out_path:
                prereview.append_case(out_path, entry)
            return
        entry["diff_bytes"] = len(diff.encode("utf-8"))
        started = time.monotonic()
        try:
            result = run_prompt("review_draft", _payload(prereview.prompt(diff, case.title)))
        except Exception as exc:  # noqa: BLE001 - one failed call is an error, not a miss
            report["errors"] += 1
            entry["error"] = f"{type(exc).__name__}: {exc}"[:500]
            return
        elapsed = time.monotonic() - started
        answer = str(getattr(result, "answer", "") or "")
        host = str(getattr(result, "host", "") or "")
        tok_s = _tok_per_s(answer, elapsed, result)
        report["calls"] += 1
        entry["seconds"] = elapsed
        entry["latency_s"] = elapsed
        entry["host"] = host
        entry["provider"] = str(getattr(result, "provider", None) or provider)
        model = getattr(result, "model", None)
        entry["model"] = str(model) if model else None
        entry["tok_per_s"] = tok_s
        entry["answer"] = answer[:2000]
        score(case, entry, answer)
        if out_path:
            prereview.append_case(out_path, entry)

    def score(case: ReplayCase, entry: dict, answer: str) -> None:
        if case.blocked:
            findings = prereview.paid_findings(case.reason)
            outcome = prereview.match(answer, findings)
            entry["findings"] = len(findings)
            entry["hits"] = len(outcome.hit_findings)
            entry["hit_paths"] = sorted(outcome.hit_paths)
            entry["hit_findings"] = [
                f"{f.path}: {f.text}" for f in outcome.hit_findings
            ]
            entry["missed_findings"] = [
                f"{f.path}: {f.text}" for f in findings if f not in outcome.hit_findings
            ]
            # A block on a paid-blocked PR is a true block, never a false one.
            entry["false_block"] = False
        else:
            claims = prereview.local_claims(answer)
            entry["false_alarm"] = bool(claims)
            # #1170: a blocking claim on a PR that merged without a follow-up
            # is a false block; a merge whose review opened a follow-up issue
            # had real deferred findings, so a claim there is not.
            entry["followed_up"] = case.followed_up
            entry["false_block"] = bool(claims) and not case.followed_up
            entry["claims"] = [f"{f.path}: {f.text[:200]}" for f in claims]

    for case in (*blocked, *clean):
        run_case(case)
        entry = report["cases"][-1]
        # #1170: backfill the per-row provider fields on pre-#1170 checkpoints.
        entry.setdefault("provider", provider)
        entry.setdefault("model", None)
        if "latency_s" not in entry and entry.get("seconds") is not None:
            entry["latency_s"] = entry["seconds"]
        group = report["blocked" if case.blocked else "clean"]
        if entry.get("skipped"):
            report["skipped"] += 1
            group["skipped"] += 1
            continue
        if "error" in entry:
            continue
        # Older checkpoints may contain just the answer or lack timing.
        required = (("hits", "findings", "hit_findings", "false_block")
                    if case.blocked else ("false_alarm", "false_block", "followed_up"))
        if any(key not in entry for key in required):
            score(case, entry, entry["answer"])
        group["answered"] += 1
        if case.blocked:
            group["hits"] += entry["hits"]
            group["findings"] += entry["findings"]
        else:
            group["false_alarms"] += int(entry["false_alarm"])
        if entry.get("host"):
            hosts.add(entry["host"])
        if entry.get("tok_per_s") is not None:
            tok_rates.append(entry["tok_per_s"])
        if entry.get("seconds") is None:
            report["total_seconds"] = None
        elif report["total_seconds"] is not None:
            report["total_seconds"] += entry["seconds"]

    blocked_block = report["blocked"]
    findings = blocked_block["findings"]
    blocked_block["recall"] = (blocked_block["hits"] / findings) if findings else None
    clean_block = report["clean"]
    clean_block["false_alarm_share"] = (
        clean_block["false_alarms"] / clean_block["answered"] if clean_block["answered"] else None
    )
    if hosts:
        report["host"] = sorted(hosts)[0] if len(hosts) == 1 else ",".join(sorted(hosts))
    if tok_rates:
        report["tok_per_s"] = sum(tok_rates) / len(tok_rates)
    # #1170: the per-provider summary (recall, false-block rate, median
    # latency, n) plus its Markdown rendering for the issue.
    report["summary"] = prereview.summarize(report["cases"])
    report["summary_markdown"] = prereview.summarize_markdown(report["summary"])
    return report


def _default_mailbox_dir() -> str | None:
    return os.environ.get("AGENT_MAILBOX_REPO_PATH") or None


def make_run_prompt(via: str, mailbox_dir: str | None) -> Callable[[str, dict[str, Any]], Any]:
    """The real model call for *via*: the home-GPU lane or the VM local model."""
    if via == HOST_HOME_GPU:
        if not mailbox_dir:
            raise ValueError("--via home-gpu needs --mailbox-dir (or AGENT_MAILBOX_REPO_PATH)")

        def ask(kind: str, payload: dict[str, Any]) -> Any:
            return run_prompt(kind, payload, mailbox_dir=mailbox_dir, commit=False)

        return ask

    def ask(kind: str, payload: dict[str, Any]) -> Any:
        text = run_local(
            payload["prompt"], system=payload.get("system", ""),
            max_tokens=payload.get("max_tokens", DEFAULT_MAX_TOKENS),
        )
        return LaneResult(kind, HOST_VM, text, payload["prompt"], None, None, False)

    return ask


def make_provider_ask(provider: str) -> Callable[[str, dict[str, Any]], Any]:
    """The model call for a free-tier ``--provider`` arm (#1170).

    Raises :class:`ProviderUnavailableError` when the arm's free-tier key is
    missing - before any case runs, with no paid fallback.
    """
    return prereview_providers.make_run_prompt(provider)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="local_prereview_replay.py",
        description="Replay review-blocked and merged experiments through the free local "
        "pre-review (#1076, read-only).",
    )
    parser.add_argument("--limit", type=int, default=10, metavar="N",
                        help="last N review-blocked plus N merged-without-block experiments "
                        "(default: 10)")
    parser.add_argument("--via", choices=(HOST_HOME_GPU, HOST_VM), default=HOST_HOME_GPU,
                        help="home-gpu: the batch lane with VM fallback (default); "
                        "vm: the VM local model directly (only for --provider local)")
    parser.add_argument("--provider", choices=PROVIDERS, default=PROVIDER_LOCAL,
                        help="model arm to replay with (#1170): local (default, via --via), "
                        "gemini_free or codestral_free - free tiers only, through "
                        "config/models.json; a missing key exits with provider_unavailable "
                        "and no paid fallback")
    parser.add_argument("--dry-run", action="store_true",
                        help="only list the cases; make no model call")
    parser.add_argument("--db", default=DEFAULT_DB_PATH,
                        help=f"run_store SQLite path (default: AGENT_DB_PATH or {DEFAULT_DB_PATH})")
    parser.add_argument("--repo-root", default=str(ROOT),
                        help="git checkout used to rebuild the diffs (default: this repo)")
    parser.add_argument("--mailbox-dir", default=_default_mailbox_dir(),
                        help="mailbox working copy for --via home-gpu "
                        "(default: AGENT_MAILBOX_REPO_PATH)")
    parser.add_argument("--out", default=None, metavar="PATH",
                        help="append one JSON line per case to this file as soon as "
                        "it is measured; cases already in the file are skipped on "
                        "the next run (suggested: state/prereview_replay/<date>.jsonl; "
                        "default: disabled)")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.limit < 1:
        print("error: --limit must be a positive integer", file=sys.stderr)
        return EXIT_ERROR
    out_path = args.out or None
    try:
        blocked, clean = load_cases(args.db, args.limit)
        # --dry-run only lists the cases, so it needs no model call (and no
        # mailbox or provider key) at all.
        if args.dry_run:
            ask = None
        elif args.provider != PROVIDER_LOCAL:
            ask = make_provider_ask(args.provider)
        else:
            ask = make_run_prompt(args.via, args.mailbox_dir)
    except ProviderUnavailableError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_PROVIDER_UNAVAILABLE
    except (FileNotFoundError, sqlite3.Error, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_ERROR
    report = replay(blocked, clean, repo_root=args.repo_root,
                    run_prompt=ask or (lambda kind, payload: None),
                    dry_run=args.dry_run,
                    out_path=out_path,
                    provider=args.provider)
    report["limit"] = args.limit
    report["via"] = args.via
    report["provider"] = args.provider
    print(json.dumps(report, indent=2, default=str))
    # The Markdown summary table goes to stderr so stdout stays one JSON
    # document; it is also embedded as report["summary_markdown"].
    if report.get("summary"):
        print(report["summary_markdown"], file=sys.stderr)
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
