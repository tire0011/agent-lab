"""Token/cost savings report for the home-gpu batch lane (#1078).

Companion to :mod:`modules.home_gpu_batch_lane` and the time-based
:func:`modules.home_gpu.fallback.savings_summary`: where that summary counts
*VM seconds* saved, this module counts *tokens and money* - what the lane's
``code_draft`` / ``review_draft`` work would have cost on the paid baseline
(the Azure OpenAI deployment, list prices in
:mod:`modules.run_store.prices`) versus what it actually cost on the home GPU
or the VM local model (both free local compute, so the lane cost is 0 and the
saved cost equals the baseline cost of the lane's tokens).

Usage records (:class:`LaneUsage`) are read from any combination of:

- a JSONL results log (:func:`load_usage_from_log`, one JSON object per line);
- the mailbox outbox (:func:`load_usage_from_outbox`, replies parsed with
  :func:`modules.home_gpu_batch_lane.parse_reply`, the job kind read from the
  matching inbox file, one record per job id - the first reply wins, like
  :func:`modules.home_gpu_batch_lane.find_answer`);
- the ``home_gpu_jobs`` table (:func:`load_usage_from_db`, ``answered`` rows).

:func:`generate_report` turns the records into a deterministic report dict,
:func:`render_report` renders it as Markdown, :func:`log_report` logs one
structured line and :func:`append_report_log` appends the report as one JSON
line to the savings log (``NEXUS_HOME_GPU_SAVINGS_LOG``, otherwise
``home-gpu-savings.jsonl`` next to the Nexus database). :func:`build_report`
bundles collect + generate + log + append.

Cost arithmetic reuses :func:`modules.run_store.calculate_estimated_cost`, the
same per-million-token convention as the rest of the run store; money values
are rounded to 10 decimals like :mod:`modules.cost_monitor`.
"""

from __future__ import annotations

import json
import logging
import math
import os
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from modules.home_gpu_batch_lane import HOST_HOME_GPU, HOST_VM, parse_reply
from modules.mailbox import core as mailbox_core
from modules.run_store import calculate_estimated_cost

logger = logging.getLogger(__name__)

#: The paid baseline the lane offloads away from: the Azure OpenAI deployment
#: in use (AGENTS.md), list prices as in ``run_store.prices.DEFAULT_MODEL_PRICES``.
BASELINE_PROVIDER = "azure_openai"
BASELINE_MODEL = "gpt-4o"
DEFAULT_INPUT_PRICE_PER_MILLION = 2.50
DEFAULT_OUTPUT_PRICE_PER_MILLION = 10.00
DEFAULT_CURRENCY = "USD"

#: Where :func:`build_report` writes when no path is given.
ENV_SAVINGS_LOG = "NEXUS_HOME_GPU_SAVINGS_LOG"
SAVINGS_LOG_NAME = "home-gpu-savings.jsonl"
_DEFAULT_DB_PATH = "/var/lib/nexus/agent.db"

#: Kind used for outbox replies whose inbox file is missing or unreadable.
UNKNOWN_KIND = "unknown"

_MONEY_DECIMALS = 10


@dataclass(frozen=True)
class LaneUsage:
    """One lane execution: tokens and seconds of one home-gpu or VM answer."""

    kind: str
    host: str  # HOST_HOME_GPU or HOST_VM
    model: str
    prompt_tokens: int
    completion_tokens: int
    seconds: float
    job_id: str = ""
    source: str = ""  # where the record was read from (file name, "db", ...)

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "host": self.host,
            "model": self.model,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "seconds": self.seconds,
            "job_id": self.job_id,
            "source": self.source,
        }

    @classmethod
    def from_dict(cls, data: Any) -> "LaneUsage":
        """Build from a plain dict; raises ``ValueError`` on anything unusable."""
        if not isinstance(data, dict):
            raise ValueError(f"usage record must be a JSON object, got {type(data).__name__}")
        kind = data.get("kind", UNKNOWN_KIND)
        host = data.get("host", HOST_HOME_GPU)
        model = data.get("model", "")
        job_id = data.get("job_id")
        if job_id is None:
            job_id = ""
        source = data.get("source", "")
        for name, value in (("kind", kind), ("host", host), ("model", model),
                            ("job_id", job_id), ("source", source)):
            if not isinstance(value, str):
                raise ValueError(f"usage record {name!r} must be a string, got {value!r}")
        if host not in (HOST_HOME_GPU, HOST_VM):
            raise ValueError(f"usage record 'host' must be {HOST_HOME_GPU!r} or {HOST_VM!r}, got {host!r}")
        try:
            prompt_tokens = int(data["prompt_tokens"])
            completion_tokens = int(data["completion_tokens"])
            seconds = float(data["seconds"])
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"usage record needs numeric prompt_tokens/completion_tokens/seconds: {exc}") from None
        if prompt_tokens < 0 or completion_tokens < 0:
            raise ValueError("usage record tokens must be non-negative")
        if not math.isfinite(seconds) or seconds < 0:
            raise ValueError(f"usage record 'seconds' must be finite and non-negative, got {seconds!r}")
        return cls(
            kind=kind, host=host, model=model,
            prompt_tokens=prompt_tokens, completion_tokens=completion_tokens,
            seconds=seconds, job_id=job_id, source=source,
        )


def default_savings_log_path() -> Path:
    """``NEXUS_HOME_GPU_SAVINGS_LOG``, else ``home-gpu-savings.jsonl`` next to the DB."""
    explicit = (os.environ.get(ENV_SAVINGS_LOG) or "").strip()
    if explicit:
        return Path(explicit)
    db_path = (os.environ.get("AGENT_DB_PATH") or "").strip() or _DEFAULT_DB_PATH
    return Path(db_path).parent / SAVINGS_LOG_NAME


def _utc(now: datetime | None) -> datetime:
    if now is None:
        return datetime.now(timezone.utc)
    return now if now.tzinfo is not None else now.replace(tzinfo=timezone.utc)


def _valid_price(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be a non-negative finite number, got {value!r}")
    return float(value)


def baseline_cost(
    prompt_tokens: int,
    completion_tokens: int,
    *,
    input_price_per_million: float = DEFAULT_INPUT_PRICE_PER_MILLION,
    output_price_per_million: float = DEFAULT_OUTPUT_PRICE_PER_MILLION,
) -> float:
    """The paid-baseline cost of *tokens*, via the run-store cost convention."""
    return calculate_estimated_cost(
        int(prompt_tokens),
        int(completion_tokens),
        _valid_price(input_price_per_million, "input_price_per_million"),
        _valid_price(output_price_per_million, "output_price_per_million"),
    )


# --- usage loaders -------------------------------------------------------------


def load_usage_from_log(path: Path | str) -> list[LaneUsage]:
    """Read a JSONL results log; malformed lines are skipped, never fatal.

    A missing or unreadable file reads as an empty list. Each non-empty line
    must be one JSON object accepted by :meth:`LaneUsage.from_dict`.
    """
    records: list[LaneUsage] = []
    try:
        lines = Path(path).read_bytes().splitlines()
    except OSError:
        return []
    for number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            records.append(LaneUsage.from_dict(json.loads(line.decode("utf-8"))))
        except (ValueError, TypeError) as exc:
            logger.warning("Skipping malformed usage log line %s:%d (%s)", path, number, exc)
    return records


def _inbox_kind(mailbox_dir: Path, job_id: str) -> str:
    """The ``kind`` front-matter field of ``inbox/<job_id>.md``; ``unknown`` else."""
    try:
        meta, _ = mailbox_core.parse_front_matter(
            (mailbox_dir / "inbox" / f"{job_id}.md").read_text(encoding="utf-8")
        )
    except (OSError, UnicodeDecodeError, ValueError):
        return UNKNOWN_KIND
    kind = (meta.get("kind") or "").strip()
    return kind or UNKNOWN_KIND


def load_usage_from_outbox(mailbox_dir: Path | str) -> list[LaneUsage]:
    """One :class:`LaneUsage` per distinct job id answered in the mailbox outbox.

    Scans ``<mailbox_dir>/outbox/*.md`` oldest-name-first (same order as
    :func:`modules.home_gpu_batch_lane.find_answer`); the first valid reply
    per ``reply_to`` job id wins. The kind is taken from the matching inbox
    file when present. Everything runs on the home GPU, so ``host`` is
    ``home-gpu``.
    """
    repo = Path(mailbox_dir)
    outbox = repo / "outbox"
    if not outbox.is_dir():
        return []
    records: list[LaneUsage] = []
    seen: set[str] = set()
    for path in sorted(outbox.iterdir()):
        if path.suffix != ".md" or path.is_symlink() or not path.is_file():
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        answer = parse_reply(text)
        if answer is None or answer.job_id in seen:
            continue
        seen.add(answer.job_id)
        records.append(LaneUsage(
            kind=_inbox_kind(repo, answer.job_id),
            host=HOST_HOME_GPU,
            model=answer.model,
            prompt_tokens=answer.prompt_tokens,
            completion_tokens=answer.completion_tokens,
            seconds=answer.seconds,
            job_id=answer.job_id,
            source=path.name,
        ))
    return records


def load_usage_from_db(db: Any) -> list[LaneUsage]:
    """The ``answered`` rows of ``home_gpu_jobs`` as usage records.

    Rows written before the ``host`` column existed read as ``home-gpu``.
    A missing table reads as an empty list (safe on a read-only connection).
    """
    columns = {row[1] for row in db.execute("PRAGMA table_info(home_gpu_jobs)")}
    if not columns:
        return []
    host_column = "host" if "host" in columns else "NULL"
    order = "submitted_at, job_id" if "submitted_at" in columns else "job_id"
    rows = db.execute(
        f"""
        SELECT job_id, kind, model, prompt_tokens, completion_tokens, seconds, {host_column}
        FROM home_gpu_jobs
        WHERE status = 'answered'
        ORDER BY {order}
        """
    )
    records: list[LaneUsage] = []
    for job_id, kind, model, prompt, completion, seconds, host in rows:
        try:
            records.append(LaneUsage.from_dict({
                "kind": kind or UNKNOWN_KIND,
                "host": host or HOST_HOME_GPU,
                "model": model or "",
                "prompt_tokens": prompt,
                "completion_tokens": completion,
                "seconds": seconds,
                "job_id": job_id or "",
                "source": "db",
            }))
        except ValueError as exc:
            logger.warning("Skipping malformed home_gpu_jobs row %s (%s)", job_id, exc)
    return records


def collect_usage(
    *,
    mailbox_dir: Path | str | None = None,
    log_path: Path | str | None = None,
    db: Any = None,
) -> list[LaneUsage]:
    """First valid record per trimmed job ID wins, in JSONL, mailbox, DB order.

    Keep every anonymous record because identical metrics do not imply a retry.
    """
    records: list[LaneUsage] = []
    if log_path is not None:
        records.extend(load_usage_from_log(log_path))
    if mailbox_dir is not None:
        records.extend(load_usage_from_outbox(mailbox_dir))
    if db is not None:
        records.extend(load_usage_from_db(db))
    unique = []
    seen: set[str] = set()
    for record in records:
        job_id = record.job_id.strip()
        if job_id:
            if job_id in seen:
                continue
            seen.add(job_id)
        unique.append(record)
    return unique


# --- report --------------------------------------------------------------------


def _empty_bucket() -> dict[str, Any]:
    return {"jobs": 0, "tokens": 0, "saved_cost": 0.0}


def generate_report(
    records: Iterable[LaneUsage],
    *,
    now: datetime | None = None,
    input_price_per_million: float = DEFAULT_INPUT_PRICE_PER_MILLION,
    output_price_per_million: float = DEFAULT_OUTPUT_PRICE_PER_MILLION,
    currency: str = DEFAULT_CURRENCY,
) -> dict[str, Any]:
    """The savings report for *records* - pure and deterministic.

    Every lane record avoided the paid baseline (home GPU and the VM local
    model are both free local compute), so ``saved_tokens`` is the lane's
    total token count and ``saved_cost`` is what those tokens would have
    cost at the baseline per-million prices. Breakdowns by host and by kind
    are included; money is rounded to 10 decimals.
    """
    in_price = _valid_price(input_price_per_million, "input_price_per_million")
    out_price = _valid_price(output_price_per_million, "output_price_per_million")
    if not isinstance(currency, str) or not currency.strip():
        raise ValueError(f"currency must be a non-empty string, got {currency!r}")

    jobs = 0
    prompt_tokens = 0
    completion_tokens = 0
    seconds = 0.0
    baseline = 0.0
    hosts: dict[str, dict[str, Any]] = {}
    kinds: dict[str, dict[str, Any]] = {}
    for record in records:
        jobs += 1
        prompt_tokens += record.prompt_tokens
        completion_tokens += record.completion_tokens
        seconds += record.seconds
        cost = baseline_cost(
            record.prompt_tokens, record.completion_tokens,
            input_price_per_million=in_price, output_price_per_million=out_price,
        )
        baseline += cost
        for bucket, key in ((hosts, record.host), (kinds, record.kind or UNKNOWN_KIND)):
            entry = bucket.setdefault(key, _empty_bucket())
            entry["jobs"] += 1
            entry["tokens"] += record.total_tokens
            entry["saved_cost"] = round(entry["saved_cost"] + cost, _MONEY_DECIMALS)

    total_tokens = prompt_tokens + completion_tokens
    lane_cost = 0.0  # local compute on the home GPU / VM carries no per-token price
    return {
        "generated_at": _utc(now).isoformat(),
        "currency": currency,
        "baseline": {
            "provider": BASELINE_PROVIDER,
            "model": BASELINE_MODEL,
            "input_price_per_million_tokens": in_price,
            "output_price_per_million_tokens": out_price,
        },
        "jobs": jobs,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
        "saved_tokens": total_tokens,
        "seconds": round(seconds, 6),
        "baseline_cost": round(baseline, _MONEY_DECIMALS),
        "lane_cost": lane_cost,
        "saved_cost": round(baseline - lane_cost, _MONEY_DECIMALS),
        "hosts": hosts,
        "kinds": kinds,
    }


def render_report(report: dict[str, Any]) -> str:
    """The report dict as a small Markdown document."""
    currency = report.get("currency", DEFAULT_CURRENCY)
    baseline = report.get("baseline", {})
    lines = [
        "# Home-GPU lane savings report",
        "",
        f"- Generated at: {report.get('generated_at', '')}",
        f"- Baseline: {baseline.get('provider', '')}/{baseline.get('model', '')} "
        f"({baseline.get('input_price_per_million_tokens')}/{baseline.get('output_price_per_million_tokens')} "
        f"{currency} per 1M input/output tokens)",
        f"- Jobs: {report.get('jobs', 0)}",
        f"- Tokens: {report.get('total_tokens', 0)} "
        f"({report.get('prompt_tokens', 0)} prompt + {report.get('completion_tokens', 0)} completion)",
        f"- Saved tokens: {report.get('saved_tokens', 0)}",
        f"- Baseline cost: {report.get('baseline_cost', 0.0)} {currency}",
        f"- Lane cost: {report.get('lane_cost', 0.0)} {currency}",
        f"- Saved cost: {report.get('saved_cost', 0.0)} {currency}",
        "",
        "## By host",
        "",
        "| host | jobs | tokens | saved cost |",
        "| --- | ---: | ---: | ---: |",
    ]
    for host in sorted(report.get("hosts", {})):
        entry = report["hosts"][host]
        lines.append(f"| {host} | {entry['jobs']} | {entry['tokens']} | {entry['saved_cost']} {currency} |")
    lines += ["", "## By kind", "", "| kind | jobs | tokens | saved cost |", "| --- | ---: | ---: | ---: |"]
    for kind in sorted(report.get("kinds", {})):
        entry = report["kinds"][kind]
        lines.append(f"| {kind} | {entry['jobs']} | {entry['tokens']} | {entry['saved_cost']} {currency} |")
    return "\n".join(lines) + "\n"


def log_report(report: dict[str, Any], *, log: logging.Logger | None = None) -> None:
    """Log one structured savings line."""
    (log or logger).info(
        "home-gpu lane savings jobs=%d saved_tokens=%d saved_cost=%s %s "
        "baseline=%s/%s generated_at=%s",
        report.get("jobs", 0),
        report.get("saved_tokens", 0),
        report.get("saved_cost", 0.0),
        report.get("currency", DEFAULT_CURRENCY),
        report.get("baseline", {}).get("provider", ""),
        report.get("baseline", {}).get("model", ""),
        report.get("generated_at", ""),
    )


def append_report_log(path: Path | str, report: dict[str, Any]) -> Path:
    """Append *report* as one JSON line to the savings log; returns the path."""
    import fcntl

    payload = (json.dumps(report, sort_keys=True, allow_nan=False) + "\n").encode()
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a+b") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        end = handle.seek(0, os.SEEK_END)
        if end:
            handle.seek(end - 1)
            if handle.read(1) != b"\n":
                # Only scan on recovery. Preserve a complete last snapshot
                # whose newline was lost, discard a torn JSON fragment.
                handle.seek(0)
                line = deque(handle, maxlen=1)[0]
                try:
                    json.loads(line)
                except ValueError:
                    handle.truncate(end - len(line))
                else:
                    handle.write(b"\n")
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    return target


def build_report(
    *,
    mailbox_dir: Path | str | None = None,
    log_path: Path | str | None = None,
    db: Any = None,
    savings_log: Path | str | None = None,
    now: datetime | None = None,
    input_price_per_million: float = DEFAULT_INPUT_PRICE_PER_MILLION,
    output_price_per_million: float = DEFAULT_OUTPUT_PRICE_PER_MILLION,
    currency: str = DEFAULT_CURRENCY,
) -> dict[str, Any]:
    """Collect usage from the given sources, generate, log and optionally append.

    An explicit savings_log always receives one snapshot per call. With no
    sources and no path, append an empty snapshot to default_savings_log_path().
    With explicit sources and no path, only emit the structured application log.
    Snapshots are independent and should never be summed across runs.
    """
    records = collect_usage(mailbox_dir=mailbox_dir, log_path=log_path, db=db)
    report = generate_report(
        records, now=now,
        input_price_per_million=input_price_per_million,
        output_price_per_million=output_price_per_million,
        currency=currency,
    )
    if savings_log is None and mailbox_dir is None and log_path is None and db is None:
        savings_log = default_savings_log_path()
    if savings_log is not None:
        append_report_log(savings_log, report)
    log_report(report)
    return report


__all__ = [
    "BASELINE_MODEL",
    "BASELINE_PROVIDER",
    "DEFAULT_CURRENCY",
    "DEFAULT_INPUT_PRICE_PER_MILLION",
    "DEFAULT_OUTPUT_PRICE_PER_MILLION",
    "ENV_SAVINGS_LOG",
    "SAVINGS_LOG_NAME",
    "UNKNOWN_KIND",
    "LaneUsage",
    "append_report_log",
    "baseline_cost",
    "build_report",
    "collect_usage",
    "default_savings_log_path",
    "generate_report",
    "load_usage_from_db",
    "load_usage_from_log",
    "load_usage_from_outbox",
    "log_report",
    "render_report",
]
