"""#1316: pure prereview_decision / decision_markdown (#1314 part 1, #1170 rule).

Fixtures only: hand-built dicts in the shape ``summarize()`` returns.
"""

from __future__ import annotations

import unittest

from modules import prereview_replay as prereview


def group(scored=20, recall=0.5, false_alarm_share=0.2, median_latency_s=30.0):
    return {"n": scored, "scored": scored, "unscored": 0, "recall": recall,
            "false_alarm_share": false_alarm_share, "median_latency_s": median_latency_s}


def verdicts(summary, **kwargs):
    return prereview.prereview_decision(summary, **kwargs)["models"]


class PrereviewDecisionTest(unittest.TestCase):
    def test_exact_boundary_values(self):
        models = verdicts({
            "at-limits": group(recall=0.50, false_alarm_share=0.20, median_latency_s=59.9),
            "latency-60": group(median_latency_s=60.0),
            "recall-below": group(recall=0.499),
            "false-alarm-above": group(false_alarm_share=0.201),
        })
        self.assertEqual(models["at-limits"]["verdict"], "pass")
        for model in ("latency-60", "recall-below", "false-alarm-above"):
            self.assertEqual(models[model]["verdict"], "fail", model)
        self.assertEqual(models["latency-60"]["missed"], ["median_latency_s 60.0 >= 60.0"])

    def test_missed_limits_report_unrounded_values(self):
        summary = {"m": group(recall=0.4999, false_alarm_share=0.2001, median_latency_s=60.01)}
        decision = prereview.prereview_decision(summary)
        missed = ["recall 0.4999 < 0.5", "false_alarm_share 0.2001 > 0.2",
                  "median_latency_s 60.01 >= 60.0"]
        self.assertEqual(decision["models"]["m"]["missed"], missed)
        self.assertIn(f"- m: fail ({'; '.join(missed)})",
                      prereview.decision_markdown(summary, decision))

    def test_missing_metric_is_insufficient(self):
        for metric in ("recall", "false_alarm_share", "median_latency_s"):
            for value in (None, float("nan")):
                verdict = verdicts({"m": group(**{metric: value})})["m"]
                self.assertEqual(verdict, {"verdict": "insufficient",
                                           "reason": f"{metric} is {value}"})

    def test_too_few_scored_rows_is_insufficient(self):
        summary = {"m": group(scored=19)}
        self.assertEqual(verdicts(summary)["m"]["verdict"], "insufficient")
        self.assertEqual(verdicts(summary, min_scored=19)["m"]["verdict"], "pass")

    def test_one_pass_one_fail_gives_use_free_model(self):
        decision = prereview.prereview_decision({"good": group(), "bad": group(recall=0.1)})
        self.assertEqual(decision["overall"], "use_free_model")

    def test_all_fail_gives_no_free_model(self):
        summary = {"a": group(recall=0.1), "b": group(false_alarm_share=0.9)}
        decision = prereview.prereview_decision(summary)
        self.assertEqual(decision["overall"], "no_free_model")

    def test_all_unavailable_gives_not_decided(self):
        decision = prereview.prereview_decision(
            {"m1": group()}, unavailable={"m1": "OOM", "m2": "timeout"})
        self.assertEqual(decision["overall"], "not_decided")
        # Unavailable wins even over existing summary rows.
        self.assertEqual(decision["models"]["m1"],
                         {"verdict": "unavailable", "reason": "OOM"})

    def test_fail_and_unavailable_gives_not_decided(self):
        decision = prereview.prereview_decision(
            {"bad": group(recall=0.1)}, unavailable={"m2": "timeout"})
        self.assertEqual(decision["overall"], "not_decided")


class DecisionMarkdownTest(unittest.TestCase):
    def test_markdown_names_every_model_once(self):
        summary = {"good": group(), "bad": group(recall=0.1)}
        decision = prereview.prereview_decision(summary, unavailable={"gone": "timed\nout"})
        markdown = prereview.decision_markdown(summary, decision)
        self.assertTrue(markdown.startswith(prereview.summary_markdown(summary)))
        for model in ("good", "bad", "gone"):
            lines = [line for line in markdown.splitlines()
                     if line.startswith(f"- {model}:")]
            self.assertEqual(len(lines), 1, model)
        self.assertIn("- good: pass", markdown)
        self.assertIn("- gone: unavailable (timed out)", markdown)
        self.assertIn("Overall: use_free_model", markdown)
        # Running both steps again changes neither the inputs nor the result.
        self.assertEqual(summary, {"good": group(), "bad": group(recall=0.1)})
        again = prereview.prereview_decision(summary, unavailable={"gone": "timed\nout"})
        self.assertEqual(prereview.decision_markdown(summary, again), markdown)
