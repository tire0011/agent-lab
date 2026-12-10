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

from dataclasses import asdict, dataclass, field, replace
from math import isclose, isfinite
from statistics import mean
from typing import Any, Iterable, Mapping

VERDICT_ON = "on"
VERDICT_OFF = "off"
VERDICT_INCOMPLETE = "incomplete"

#: #707 rule: the on arm is rejected only when generation got more than this
#: much slower *and* the pass rate did not improve.
MAX_TOKENS_PER_SECOND_DROP = 0.20


UnitKey = tuple[str, str, str]


def unit_id(row: Mapping[str, Any]) -> str:
    """Render a unit key for reports."""
    return ":".join(str(row[field]) for field in ("experiment_id", "file", "symbol"))


def _index(rows: Iterable[Mapping[str, Any]]) -> tuple[dict[UnitKey, str], dict[UnitKey, dict[str, Any]]]:
    expected = {}
    scored = {}
    for raw_row in rows:
        row = dict(raw_row)
        key = (row["experiment_id"], row["file"], row["symbol"])
        expected[key] = unit_id(row)
        if row.get("status", "scored") == "scored":
            scored[key] = row
    return expected, scored


def _arm_metrics(rows: Iterable[Mapping[str, Any]]) -> tuple[float | None, float | None, float | None]:
    rows = list(rows)
    if not rows:
        return None, None, None
    rates = [float(row["generation_tokens_per_second"]) for row in rows
             if row.get("generation_tokens_per_second") is not None]
    rates = [rate for rate in rates if isfinite(rate) and rate > 0]
    return (
        mean(float(row.get("format_rounds") or 0) for row in rows),
        mean(bool(row.get("tests_passed")) for row in rows),
        mean(rates) if rates else None,
    )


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
    ``incomplete`` and ``missing_units`` lists each observed unit missing a score in either arm.
    """
    expected_off, off = _index(rows_off)
    expected_on, on = _index(rows_on)
    expected = expected_off | expected_on
    missing = expected.keys() - (off.keys() & on.keys())
    format_off, pass_off, tps_off = _arm_metrics(off.values())
    format_on, pass_on, tps_on = _arm_metrics(on.values())
    verdict = Verdict(
        VERDICT_INCOMPLETE, format_off, format_on, pass_off, pass_on, tps_off, tps_on,
        sorted(expected[key] for key in missing),
    )
    if missing or tps_off is None or tps_on is None:
        return verdict
    cutoff = tps_off * (1 - MAX_TOKENS_PER_SECOND_DROP)
    slower = tps_on < cutoff and not isclose(tps_on, cutoff, rel_tol=1e-15)
    better = pass_on > pass_off
    return replace(verdict, verdict=VERDICT_OFF if slower and not better else VERDICT_ON)
