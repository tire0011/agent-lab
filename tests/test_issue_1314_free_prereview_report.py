"""#1314 (#1284 part 2): scripts/report_1284_free_prereview.py - temp DB, no network.

Pins the summary-table parse, the #1170 verdict wiring, the Nano cost estimate,
the private-text redaction and the exit codes."""
from __future__ import annotations
import contextlib, importlib.util, io, json, sqlite3, sys, tempfile, unittest
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
_spec = importlib.util.spec_from_file_location(
    "report_1284_free_prereview", ROOT / "scripts" / "report_1284_free_prereview.py")
report_mod = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(report_mod)
from modules import prereview_replay as prereview  # noqa: E402

MODEL = "codestral"
SUMMARY = prereview.summary_markdown({MODEL: {"n": 30, "scored": 30, "unscored": 0,
                                              "recall": 0.12, "false_alarm_share": 0.9,
                                              "median_latency_s": 2.0}})

def db_with(*, record=None, diff_bytes=None):
    path = Path(tempfile.mkdtemp()) / "agent.db"
    with sqlite3.connect(path) as conn:
        conn.execute("CREATE TABLE service_settings (key TEXT PRIMARY KEY, value TEXT NOT NULL, updated_at TEXT NOT NULL)")
        if record is not None:
            conn.execute("INSERT INTO service_settings VALUES ('prereview_probe_last', ?, 'now')", (json.dumps(record),))
        conn.execute("CREATE TABLE experiments (id TEXT PRIMARY KEY, diff_text TEXT)")
        for case_id, size in (diff_bytes or {}).items():
            conn.execute("INSERT INTO experiments VALUES (?, ?)", (case_id, "x" * size))
    return str(path)

def record(status="done", summary=SUMMARY, case_ids=("a", "b"), blocked=1):
    return {"case_ids": list(case_ids),
            "cases": [{"experiment_id": c, "blocked": i < blocked} for i, c in enumerate(case_ids)],
            "models": {MODEL: {"status": status, "errors": 0}},
            "finished_at": "2026-12-31T14:14:23+00:00", "summary_markdown": summary}

@contextlib.contextmanager
def captured():
    # yields a zero-arg reader for (stdout_text, stderr_text)
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        yield lambda: (out.getvalue(), err.getvalue())

class ReportTest(unittest.TestCase):
    def test_round_trip_dash_and_foreign_rows(self):
        summary = {MODEL: {"n": 30, "scored": 30, "unscored": 0, "recall": 0.121,
                           "false_alarm_share": 0.933, "median_latency_s": 0.858}}
        self.assertEqual(report_mod.parse_summary_markdown(prereview.summary_markdown(summary)), summary)
        empty = {"m": {"n": 1, "scored": 0, "unscored": 1, "recall": None,
                       "false_alarm_share": None, "median_latency_s": None}}
        self.assertEqual(report_mod.parse_summary_markdown(
            "text\n" + prereview.summary_markdown(empty) + "\n| m | x | y | z | w | v |\n"), empty)
        self.assertEqual(report_mod.parse_summary_markdown("no table here"), {})
        self.assertEqual(report_mod.parse_summary_markdown(""), {})

    def test_nano_prices_and_zero_diff(self):
        cost = report_mod.nano_cost(9034)
        self.assertEqual(cost["input_tokens"], 2258.5)
        self.assertAlmostEqual(cost["input_usd"], 2258.5 / 1e6 * 0.105)
        self.assertEqual(cost["output_tokens"], 1024)
        self.assertAlmostEqual(cost["output_usd"], 1024 / 1e6 * 0.30)
        self.assertAlmostEqual(cost["total_usd"], cost["input_usd"] + cost["output_usd"])
        self.assertEqual(report_mod.nano_cost(0)["input_tokens"], 0)

    def test_decision_costs_case_mix_and_unavailable(self):
        rep = report_mod.build_report(record(), {"a": 8000, "b": 4000})
        self.assertEqual(rep["case_ids"], ["a", "b"])
        self.assertEqual((rep["blocked"], rep["clean"]), (1, 1))
        self.assertEqual(rep["probe"]["models"][MODEL]["errors"], 0)
        self.assertEqual(rep["decision"]["overall"], "no_free_model")
        self.assertEqual(rep["decision"]["models"][MODEL]["verdict"], "fail")
        self.assertEqual(rep["nano_cost_per_review"]["priced_cases"], 2)
        self.assertEqual(rep["nano_cost_per_review"]["mean"]["diff_bytes"], 6000)
        self.assertEqual(rep["nano_cost_per_review"]["largest"]["diff_bytes"], 8000)
        rec = record(status="provider_unavailable: MISTRAL_API_KEY missing")
        rec["summary_markdown"] = ""
        self.assertEqual(report_mod.build_report(rec, {})["decision"]["models"][MODEL],
                         {"verdict": "unavailable", "reason": "provider_unavailable: MISTRAL_API_KEY missing"})

    def test_render_never_carries_private_case_text(self):
        rec = record(summary=SUMMARY)
        rec["cases"][0]["reason"], rec["cases"][0]["answer"] = "PRIVATE_REASON", "PRIVATE_ANSWER"
        rendered = report_mod.render_markdown(report_mod.build_report(rec, {}))
        self.assertNotIn("PRIVATE_", rendered)
        self.assertIn(f"| {MODEL} |", rendered)

    def test_markdown_output_over_a_temp_db(self):
        with captured() as read:
            self.assertEqual(report_mod.main(
                ["--db", db_with(record=record(), diff_bytes={"a": 8000, "b": 4000})]), 0)
        out, err = read()
        self.assertIn("Overall: no_free_model", out)
        self.assertIn("Mistral 5 Nano cost per review", out)
        self.assertIn("case ids: a b", out)
        self.assertEqual(err, "")

    def test_error_and_incomplete_exits(self):
        with captured() as read:
            self.assertEqual(report_mod.main(["--db", ""]), 1)
        self.assertIn("no database", read()[1])
        for rec, marker in ((None, "no 'prereview_probe_last' record"),
                            (record(status="partial"), "partial")):
            with captured() as read:
                self.assertEqual(report_mod.main(["--db", db_with(record=rec)]), 2)
            out, err = read()
            self.assertIn(marker, err)
            self.assertEqual(out, "")

if __name__ == "__main__":
    unittest.main()
