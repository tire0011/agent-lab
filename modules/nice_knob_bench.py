"""NICE knob measurement logic (#986, measuring the #976 knob for #699).

The deferred review follow-up of #984/#986: on the VM, run
``scripts/bench_local_speed.py`` three times each with ``NICE=0`` and
``NICE=-5`` while a pytest file runs concurrently (the VM has 2 vCPUs shared
with the test run), apply the 10 % rule from #699 and post the numbers there.

This module holds the pure decision logic so it is testable without a VM:
parsing one ``bench_local_speed.py`` JSON document into a sample, summarizing
the runs of one NICE setting, applying the 10 % rule and rendering the
Markdown table that is posted on #699. ``scripts/measure_nice_knob.py`` is
the thin orchestrator that runs the tune/bench/pytest commands on the VM.

The 10 % rule (#999 clarification for #699): keep a knob only if
generation speed improves by more than 10 % and nothing else gets worse
(memory for tests, OOM). Generation speed is the mean output tok/s of the
``all`` summary over the runs; "nothing else gets worse" is checked against
prompt tok/s, failed prompts, the minimum available memory after the runs
and the maximum llama-server RSS after the runs. A value that is missing on
either side cannot count as worse and is reported as ``unknown``.
"""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any

RUNS_PER_SETTING = 3
DEFAULT_THRESHOLD = 0.10  # the 10 % rule from #699


def _number(value: Any) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    return None


@dataclass
class RunSample:
    """One ``bench_local_speed.py`` run (its JSON document), flattened."""

    label: str | None
    output_tokens_per_second: float | None   # summary.all
    prompt_tokens_per_second: float | None   # summary.all
    wall_seconds: float | None               # summary.all
    failed: int
    mem_available_after_mib: float | None    # memory.after
    llama_server_rss_after_mib: float | None  # memory.after
    pytest_returncode: int | None = None     # the concurrent pytest file

    @classmethod
    def from_bench_json(cls, doc: dict[str, Any], *, pytest_returncode: int | None = None) -> "RunSample":
        summary = doc.get("summary") or {}
        all_summary = summary.get("all") or {}
        memory = doc.get("memory") or {}
        after = memory.get("after") or {}
        return cls(
            label=doc.get("label"),
            output_tokens_per_second=_number(all_summary.get("output_tokens_per_second")),
            prompt_tokens_per_second=_number(all_summary.get("prompt_tokens_per_second")),
            wall_seconds=_number(all_summary.get("wall_seconds")),
            failed=int(all_summary.get("failed") or 0),
            mem_available_after_mib=_number(after.get("mem_available_mib")),
            llama_server_rss_after_mib=_number(after.get("llama_server_rss_mib")),
            pytest_returncode=pytest_returncode,
        )


@dataclass
class SettingSummary:
    """The runs of one NICE setting, aggregated."""

    nice: int
    runs: list[RunSample]
    output_mean: float | None
    output_values: list[float]
    prompt_mean: float | None
    wall_mean: float | None
    failed_total: int
    mem_available_min: float | None
    rss_max: float | None
    pytest_returncodes: list[int] = field(default_factory=list)

    @classmethod
    def from_samples(cls, nice: int, runs: list[RunSample]) -> "SettingSummary":
        outputs = [r.output_tokens_per_second for r in runs
                   if r.output_tokens_per_second is not None]
        prompts = [r.prompt_tokens_per_second for r in runs
                   if r.prompt_tokens_per_second is not None]
        walls = [r.wall_seconds for r in runs if r.wall_seconds is not None]
        mems = [r.mem_available_after_mib for r in runs
                if r.mem_available_after_mib is not None]
        rss = [r.llama_server_rss_after_mib for r in runs
               if r.llama_server_rss_after_mib is not None]
        return cls(
            nice=nice,
            runs=runs,
            output_mean=statistics.fmean(outputs) if outputs else None,
            output_values=outputs,
            prompt_mean=statistics.fmean(prompts) if prompts else None,
            wall_mean=statistics.fmean(walls) if walls else None,
            failed_total=sum(r.failed for r in runs),
            mem_available_min=min(mems) if mems else None,
            rss_max=max(rss) if rss else None,
            pytest_returncodes=[r.pytest_returncode for r in runs
                                if r.pytest_returncode is not None],
        )


@dataclass
class Verdict:
    """The 10 % rule applied to baseline vs candidate."""

    baseline: SettingSummary
    candidate: SettingSummary
    threshold: float
    gen_improvement: float | None      # relative, e.g. 0.12 = +12 %
    keep: bool
    regressions: list[str] = field(default_factory=list)
    unknown: list[str] = field(default_factory=list)

    @property
    def winner_nice(self) -> int:
        return self.candidate.nice if self.keep else self.baseline.nice


def _compare(name: str, baseline: float | None, candidate: float | None,
             *, worse_when: str) -> tuple[str | None, str | None]:
    """Classify one metric: a regression description, an unknown note, or None."""
    if baseline is None or candidate is None:
        return None, f"{name} unknown (baseline={baseline}, candidate={candidate})"
    if worse_when == "lower" and candidate < baseline:
        return f"{name} got worse: {candidate:.3f} < {baseline:.3f}", None
    if worse_when == "higher" and candidate > baseline:
        return f"{name} got worse: {candidate:.3f} > {baseline:.3f}", None
    return None, None


def ten_percent_rule(baseline: SettingSummary, candidate: SettingSummary,
                     *, threshold: float = DEFAULT_THRESHOLD) -> Verdict:
    """Apply the #699 10 % rule: keep the candidate only if generation speed
    improves by more than ``threshold`` and nothing else gets worse."""
    if baseline.output_mean is None or candidate.output_mean is None or baseline.output_mean <= 0:
        verdict = Verdict(baseline, candidate, threshold, None, False)
        verdict.unknown.append("generation tok/s missing or zero on one side; rule cannot pass")
        return verdict
    if not (math.isfinite(baseline.output_mean) and math.isfinite(candidate.output_mean)):
        # A non-finite mean (nan/inf from the bench) would make
        # Fraction(str(v)) raise ValueError; the rule cannot pass on it.
        verdict = Verdict(baseline, candidate, threshold, None, False)
        verdict.unknown.append("generation tok/s non-finite on one side; rule cannot pass")
        return verdict
    # Compare decimal samples before rounding their means. Binary floats can
    # put an exact 10 % gain on either side of the strict boundary (#999).
    base_rate = statistics.mean(Fraction(str(v)) for v in baseline.output_values)
    candidate_rate = statistics.mean(Fraction(str(v)) for v in candidate.output_values)
    improvement = (candidate_rate - base_rate) / base_rate
    regressions: list[str] = []
    unknown: list[str] = []
    if candidate.failed_total > 0:
        regressions.append(f"{candidate.failed_total} bench prompt(s) failed under NICE={candidate.nice}")
    for name, base, cand, worse_when in (
        ("prompt tok/s", baseline.prompt_mean, candidate.prompt_mean, "lower"),
        ("min MemAvailable after (MiB)", baseline.mem_available_min, candidate.mem_available_min, "lower"),
        ("max llama-server RSS after (MiB)", baseline.rss_max, candidate.rss_max, "higher"),
    ):
        regression, note = _compare(name, base, cand, worse_when=worse_when)
        if regression:
            regressions.append(regression)
        if note:
            unknown.append(note)
    keep = improvement > Fraction(str(threshold)) and not regressions
    return Verdict(baseline, candidate, threshold, float(improvement), keep,
                   regressions=regressions, unknown=unknown)


def _fmt(value: float | None, digits: int = 3) -> str:
    return f"{value:.{digits}f}" if value is not None else "n/a"


def render_markdown_report(verdict: Verdict, *, url: str, runs_per_setting: int,
                           pytest_file: str) -> str:
    """The Markdown table posted on #699, plus the verdict."""
    base, cand = verdict.baseline, verdict.candidate
    lines = [
        f"### NICE knob measurement (#986, for #699) — {runs_per_setting} runs per setting, "
        f"each with `{pytest_file}` running concurrently, against {url}",
        "",
        "| NICE | gen tok/s (runs) | gen tok/s mean | prompt tok/s mean | wall s mean | failed | "
        "min MemAvailable after (MiB) | max llama-server RSS (MiB) | pytest rc |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for s in (base, cand):
        runs = " / ".join(_fmt(v) for v in s.output_values) or "n/a"
        pytest_rc = ",".join(str(rc) for rc in s.pytest_returncodes) or "n/a"
        lines.append(
            f"| {s.nice} | {runs} | {_fmt(s.output_mean)} | {_fmt(s.prompt_mean)} | "
            f"{_fmt(s.wall_mean, 1)} | {s.failed_total} | {_fmt(s.mem_available_min, 0)} | "
            f"{_fmt(s.rss_max, 0)} | {pytest_rc} |")
    improvement = verdict.gen_improvement
    pct = f"{improvement * 100:+.1f} %" if improvement is not None else "n/a"
    lines += [
        "",
        f"Generation speed change NICE={cand.nice} vs NICE={base.nice}: **{pct}** "
        f"(10 % rule threshold: > +{(verdict.threshold * 100):.0f} %).",
    ]
    if verdict.regressions:
        lines.append("")
        lines.append("Regressions (\"nothing else gets worse\"):")
        lines += [f"- {r}" for r in verdict.regressions]
    if verdict.unknown:
        lines.append("")
        lines.append("Unknown (missing on one side, not counted as worse):")
        lines += [f"- {u}" for u in verdict.unknown]
    lines += [
        "",
        f"**Decision: {'keep' if verdict.keep else 'revert to'} NICE={verdict.winner_nice}.**",
    ]
    return "\n".join(lines) + "\n"
