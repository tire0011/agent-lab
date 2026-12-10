"""Pure comparison of two SR-grammar probe arms (#1017, part 1 of #707).

The probe runs the same hunk units twice - once with the SEARCH/REPLACE
grammar off (``NEXUS_LOCAL_SR_GRAMMAR=0``, variant ``sr_off``) and once with
it on (``=1``, variant ``sr_on``) - and stores one ``local_replay_units`` row
per (experiment_id, file, symbol) and arm. :func:`compare` is a pure function
over those rows: it reads no database, runs no model and gives no verdict when
the two arms did not cover exactly the same unit set (the first #707 attempt
was blocked on exactly that: 10 off rows vs 6 on rows).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Iterable, Mapping

VERDICT_ON = "on"
VERDICT_OFF = "off"
VERDICT_INCOMPLETE = "incomplete"

#: #707 rule: the on arm is rejected only when generation got more than this
#: much slower *and* the pass rate did not improve.
MAX_TOKENS_PER_SECOND_DROP = 0.20


def unit_id(row: Mapping[str, Any]) -> str:
    """The stable id of one probed unit: ``experiment_id:file:symbol``."""
    return f"{row.get('experiment_id')}:{row.get('file')}:{row.get('symbol')}"


def _unit_set(rows: Iterable[Mapping[str, Any]]) -> dict[str, Mapping[str, Any]]:
    return {unit_id(row): row for row in rows}


def _mean(values: list[float]) -> float | None:
    return round(sum(values) / len(values), 6) if values else None


def _arm_metrics(rows: list[Mapping[str, Any]]) -> dict[str, float | None]:
    return {
        "format_round_rate": _mean([float(r.get("format_rounds") or 0) for r in rows]),
        "unit_pass_rate": _mean([1.0 if r.get("tests_passed") else 0.0 for r in rows]),
        "generation_tokens_per_second": _mean(
            [float(r["generation_tokens_per_second"]) for r in rows
             if r.get("generation_tokens_per_second") is not None]),
    }


@dataclass(frozen=True)
class Verdict:
    """The pure comparison of one off arm against one on arm.

    ``verdict`` is ``on`` or ``off`` only when both arms cover exactly the
    same unit set and both produced a generation rate; otherwise it is
    ``incomplete`` and ``missing_units`` lists the unit ids one arm lacks.
    """

    verdict: str
    format_round_rate_off: float | None
    format_round_rate_on: float | None
    unit_pass_rate_off: float | None
    unit_pass_rate_on: float | None
    generation_tokens_per_second_off: float | None
    generation_tokens_per_second_on: float | None
    missing_units: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compare(rows_off: Iterable[Mapping[str, Any]],
            rows_on: Iterable[Mapping[str, Any]]) -> Verdict:
    """Compare the off arm rows against the on arm rows (#707 rule).

    Per arm it reports the mean ``format_rounds`` per unit
    (``format_round_rate``), the share of units whose merged tests passed
    (``unit_pass_rate``) and the mean ``generation_tokens_per_second``.
    The verdict is ``off`` when the on arm's tok/s dropped by more than 20 %
    relative to the off arm without a strictly higher pass rate, otherwise
    ``on``. Unless both arms cover exactly the same unit set the verdict is
    ``incomplete`` and ``missing_units`` holds the sorted symmetric
    difference of the two unit id sets.
    """
    off = _unit_set(rows_off)
    on = _unit_set(rows_on)
    missing = sorted(set(off).symmetric_difference(set(on)))
    metrics_off = _arm_metrics(list(off.values()))
    metrics_on = _arm_metrics(list(on.values()))
    verdict = Verdict(
        verdict=VERDICT_INCOMPLETE,
        format_round_rate_off=metrics_off["format_round_rate"],
        format_round_rate_on=metrics_on["format_round_rate"],
        unit_pass_rate_off=metrics_off["unit_pass_rate"],
        unit_pass_rate_on=metrics_on["unit_pass_rate"],
        generation_tokens_per_second_off=metrics_off["generation_tokens_per_second"],
        generation_tokens_per_second_on=metrics_on["generation_tokens_per_second"],
        missing_units=missing,
    )
    if missing:
        return verdict
    tps_off = metrics_off["generation_tokens_per_second"]
    tps_on = metrics_on["generation_tokens_per_second"]
    if not off or tps_off is None or tps_on is None or tps_off <= 0:
        # No comparable measurement: no verdict, same as an unequal unit set.
        return verdict
    drop = (tps_off - tps_on) / tps_off
    pass_off = metrics_off["unit_pass_rate"] or 0.0
    pass_on = metrics_on["unit_pass_rate"] or 0.0
    slower = drop > MAX_TOKENS_PER_SECOND_DROP
    better = pass_on > pass_off
    return Verdict(
        verdict=VERDICT_OFF if slower and not better else VERDICT_ON,
        format_round_rate_off=metrics_off["format_round_rate"],
        format_round_rate_on=metrics_on["format_round_rate"],
        unit_pass_rate_off=metrics_off["unit_pass_rate"],
        unit_pass_rate_on=metrics_on["unit_pass_rate"],
        generation_tokens_per_second_off=tps_off,
        generation_tokens_per_second_on=tps_on,
        missing_units=[],
    )
