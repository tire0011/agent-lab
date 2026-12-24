"""Local pre-review replay CLI (#1076): would the free local model find the blocker?

Usage::

    python scripts/local_prereview_replay.py --limit N [--via home-gpu|vm|free] [--dry-run] \
        [--db PATH] [--repo-root PATH] [--mailbox-dir PATH] [--out PATH] [--model ID]

The script opens the run store read-only (``mode=ro``, never created, never
written), takes the last ``--limit`` review-blocked experiments (adoption
``failed`` with a ``Review by ...`` reason) plus the last ``--limit``
merged-without-block experiments (adoption ``adopted``/``succeeded``),
rebuilds each diff with ``git diff <base>..<branch>`` in the repo (experiments
whose refs are gone are skipped and counted), and asks the local model for a
pre-review through :func:`modules.home_gpu_batch_lane.run_prompt` with
``kind='review_draft'`` - which falls back to the VM llama-server when the PC
is off. ``--via vm`` skips the mailbox and runs the VM local model directly.
``--via free --model ID`` (#1187) sends the unchanged prompt text through
:func:`modules.model_registry.chat` (free-cost entries only). An unknown id,
non-free cost or missing key exits ``provider_unavailable: <id> (<why>)``
before any case runs - never a paid fallback; a failed call (e.g.
``rate_limited``) counts as an error, not a miss. Hosts are ``free:<id>``.

It prints one JSON report: recall on the blocked diffs (share of paid findings
the local answer caught), the false-alarm share on the clean diffs (any
blocking claim at all), how many cases were skipped, and tok/s plus the host
used. ``--dry-run`` only lists the cases and makes no model call.

``--out PATH`` appends one JSON line per case as soon as it is measured, so
an interrupted run keeps what it finished (suggested path:
``state/prereview_replay/<date>.jsonl``). On the next run with the same
``--out``, successful answers and explicit skips are skipped
(counted under ``resumed``) and included in the report. Failed calls are retried.
Each stored case records ``model`` (the ``--via free`` registry id, else
``local``) and ``latency_s`` (the same value as ``seconds``) (#1198).

``--summarize PATH...`` (#1200) reads one or more ``--out`` JSONL files with
:func:`modules.prereview_replay.load_completed`, merges their records (a
later file wins per ``(experiment_id, model)`` - the case id alone is not a
unique key, because two models replayed over the same cases share it),
prints the per-model markdown table of
:func:`modules.prereview_replay.summary_markdown` and exits before any
client is built - no database is opened and no model call is made. A path
that is not an existing file is an error on stderr with exit code 1, never a
silently empty table.
"""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from modules import model_registry  # noqa: E402
from modules import prereview_replay as prereview  # noqa: E402
from modules.home_gpu_batch_lane import (  # noqa: E402
    HOST_HOME_GPU,
    HOST_VM,
    DEFAULT_MAX_TOKENS,
    LaneResult,
    run_local,
    run_prompt,
)
from modules.review_size_stats import resolve_branch_ref  # noqa: E402
from modules.run_store.schema import DEFAULT_DB_PATH  # noqa: E402

EXIT_OK = 0
EXIT_ERROR = 1

#: ``--via`` label of the free-tier provider arm (#1187); hosts are ``free:<id>``.
HOST_FREE = "free"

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
    model: str | None = None,
) -> dict[str, Any]:
    """Run the replay and return the JSON report dict.

    *run_prompt* is called as ``run_prompt('review_draft', payload)`` and must
    return an object with ``host`` and ``answer`` (optionally ``seconds`` and
    ``completion_tokens``). With *dry_run* no case is diffed or sent: the report
    only lists them. *model* is the registry id of a ``--via free`` run; every
    entry records it (or ``'local'``) as ``model`` and, once answered,
    ``latency_s`` - the same value as ``seconds`` (#1198).

    Read completed results from *out_path* and score them alongside new ones.
    An optional *done_ids* restricts which stored records are reused.
    """
    stored = prereview.load_completed(out_path) if out_path and not dry_run else {}
    report: dict[str, Any] = {
        "dry_run": bool(dry_run),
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
    }
    if dry_run:
        for case in (*blocked, *clean):
            report["cases"].append({
                "experiment_id": case.experiment_id, "issue": case.issue,
                "blocked": case.blocked, "branch": case.branch, "base": case.base,
                "resumed": case.experiment_id in (done_ids or ()),
            })
        return report

    tok_rates: list[float] = []
    hosts: set[str] = set()

    def run_case(case: ReplayCase) -> None:
        entry: dict[str, Any] = {
            "experiment_id": case.experiment_id, "issue": case.issue,
            "blocked": case.blocked, "branch": case.branch, "base": case.base,
            "model": model or "local",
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
        # The lane-reported generation time wins when the result carries one;
        # the production arms return LaneResult, which has no ``seconds``, so
        # they keep the measured wall time.
        reported = getattr(result, "seconds", None)
        entry["seconds"] = (float(reported) if isinstance(reported, (int, float))
                            else elapsed)
        entry["latency_s"] = entry["seconds"]
        entry["host"] = host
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
            entry["missed_findings"] = [
                f"{f.path}: {f.text}" for f in findings if f not in outcome.hit_findings
            ]
        else:
            claims = prereview.local_claims(answer)
            entry["false_alarm"] = bool(claims)
            entry["claims"] = [f"{f.path}: {f.text[:200]}" for f in claims]

    for case in (*blocked, *clean):
        run_case(case)
        entry = report["cases"][-1]
        group = report["blocked" if case.blocked else "clean"]
        if entry.get("skipped"):
            report["skipped"] += 1
            group["skipped"] += 1
            continue
        if "error" in entry:
            continue
        # Older checkpoints may contain just the answer or lack timing.
        required = ("hits", "findings") if case.blocked else ("false_alarm",)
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
    return report


def _default_mailbox_dir() -> str | None:
    return os.environ.get("AGENT_MAILBOX_REPO_PATH") or None


def _free_spec(model_id: str) -> model_registry.ModelSpec:
    """The registry spec of a ``--via free`` arm (#1187), or why it cannot run."""
    spec = next((m for m in model_registry.load_models() if m.id == model_id), None)
    if spec is None:
        raise ValueError(f"provider_unavailable: {model_id} (unknown model id)")
    why = None
    if spec.cost != "free":
        why = f"cost {spec.cost}, not free"
    elif not spec.available:
        why = f"API key {spec.api_key_env} is not set"
    if why:
        raise ValueError(f"provider_unavailable: {model_id} ({why})")
    return spec


def make_run_prompt(via: str, mailbox_dir: str | None,
                    model_id: str | None = None) -> Callable[[str, dict[str, Any]], Any]:
    """The model call for *via*; *model_id* picks the ``--via free`` registry spec."""
    if via == HOST_FREE:
        if not model_id:
            raise ValueError("--via free needs --model ID")
        spec = _free_spec(model_id)

        def ask(kind: str, payload: dict[str, Any]) -> Any:
            result = model_registry.chat(spec, payload["prompt"],
                                         max_tokens=payload.get("max_tokens", DEFAULT_MAX_TOKENS))
            if not result.success:
                # No paid fallback: a failed call raises so the replay counts
                # an error, not a miss.
                raise RuntimeError(f"free provider {spec.id} failed: {result.error}")
            return LaneResult(kind, f"{HOST_FREE}:{spec.id}", result.content,
                              payload["prompt"], None, spec.model, False)

        return ask
    if model_id:
        raise ValueError("--model is only valid with --via free")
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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="local_prereview_replay.py",
        description="Replay review-blocked and merged experiments through the free local "
        "pre-review (#1076, read-only).",
    )
    parser.add_argument("--limit", type=int, default=10, metavar="N",
                        help="last N review-blocked plus N merged-without-block experiments "
                        "(default: 10)")
    parser.add_argument("--via", choices=(HOST_HOME_GPU, HOST_VM, HOST_FREE), default=HOST_HOME_GPU,
                        help="home-gpu: the batch lane with VM fallback (default); "
                        "vm: the VM local model directly; "
                        "free: a free-tier provider from the model registry (--model ID)")
    parser.add_argument("--model", default=None, metavar="ID",
                        help="model registry id for --via free (free-cost and available, "
                        "else provider_unavailable before any case; never a paid fallback)")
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
    parser.add_argument("--summarize", nargs="+", metavar="PATH", default=None,
                        help="read one or more --out JSONL files, print the per-model "
                        "summary table (n, scored, unscored, recall, false_alarm_share, "
                        "median_latency_s) and exit before any client is built")
    return parser


def summarize_files(paths: Sequence[str]) -> str:
    """The markdown summary table over one or more ``--out`` JSONL files (#1200).

    Each file is read with :func:`prereview.load_completed` (torn writes and
    old errors ignored). Records merge by ``(experiment_id, model)`` with a
    later file winning: the case id alone cannot key the merge, because two
    models replayed over the same cases share it and the later file would
    overwrite the earlier model's rows (the e84fd44e review block). Keying by
    the pair keeps both models while still letting a resumed run's file lay
    over an earlier one of the same model without double counting. A path
    that is not an existing file raises :class:`FileNotFoundError` instead of
    silently summarizing nothing. Pure reading and string building: no
    database, no client, no model call.
    """
    records: dict[tuple[str, str], dict] = {}
    for path in paths:
        file_path = Path(path)
        if not file_path.is_file():
            raise FileNotFoundError(f"--summarize file not found: {path}")
        for experiment_id, record in prereview.load_completed(file_path).items():
            model = record.get("model")
            group = str(model) if model else "local"
            records[(str(experiment_id), group)] = record
    return prereview.summary_markdown(prereview.summarize(records.values()))


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.summarize:
        # --summarize only reads --out files and prints the table: it exits
        # here, before the run store is opened or any client is built. A
        # missing path is an error, not an empty table (the e84fd44e review
        # block: a mistyped path must not look like a valid empty result).
        try:
            print(summarize_files(args.summarize))
        except OSError as exc:
            # FileNotFoundError from the existence check above, or any IO
            # error while reading (permissions, IO error): a clear stderr
            # message and EXIT_ERROR, never a traceback or an empty table.
            print(f"error: {exc}", file=sys.stderr)
            return EXIT_ERROR
        return EXIT_OK
    if args.limit < 1:
        print("error: --limit must be a positive integer", file=sys.stderr)
        return EXIT_ERROR
    out_path = args.out or None
    try:
        blocked, clean = load_cases(args.db, args.limit)
        # --dry-run only lists the cases, so it needs no model call (and no
        # mailbox) at all.
        ask = None if args.dry_run else make_run_prompt(args.via, args.mailbox_dir, args.model)
    except (FileNotFoundError, sqlite3.Error, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_ERROR
    report = replay(blocked, clean, repo_root=args.repo_root,
                    run_prompt=ask or (lambda kind, payload: None),
                    dry_run=args.dry_run,
                    out_path=out_path,
                    model=args.model)
    report["limit"] = args.limit
    report["via"] = args.via
    report["model"] = args.model
    print(json.dumps(report, indent=2, default=str))
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
