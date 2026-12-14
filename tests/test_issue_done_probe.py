import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from modules.issue_done_probe import DoneProbe, probe
from modules.nexus_planner import planning_prompt
from tests.test_nexus_initiative import InitiativeFixture


class ProbeTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root / "scripts").mkdir()

    def test_857(self):
        body = 'Add `--via home-gpu`, `--collect` and the "host" column to `scripts/local_model_bakeoff.py`.'
        script = self.root / "scripts/local_model_bakeoff.py"
        source = """parser.add_argument('--via', choices=['home-gpu'])
row = {'host': 'home-gpu'}
# parser.add_argument('--collect')
"""
        script.write_text(source)
        result = probe(body, str(self.root))
        self.assertEqual(result.missing, ["--collect"])
        self.assertEqual(result.verdict, "partial")
        script.write_text(source + "parser.add_argument('-c', '--collect')")
        self.assertEqual(probe(body, str(self.root)).verdict, "likely_done")

    def test_1017(self):
        body = ("Add `--arm` to `scripts/hunk_replay.py` and implement "
                "`modules.sr_grammar_probe.compare` in `modules/sr_grammar_probe.py` with `--resume`.")
        result = probe(body, str(Path(__file__).resolve().parents[1]))
        self.assertIn("--arm", result.found)
        self.assertIn("--resume", result.missing)
        self.assertIn("modules/sr_grammar_probe.py", result.missing)
        self.assertNotEqual(result.verdict, "likely_done")

    def test_definitions_and_threshold(self):
        (self.root / "scripts/x.py").write_text("class Job: pass\nLIMIT = 2\nasync def submit_job(): pass")
        body = "`scripts/x.py` `scripts.x.Job` `LIMIT` `submit_job` `scripts.y.Job`"
        result = probe(body, str(self.root))
        self.assertEqual(result.missing, ["scripts.y.Job"])
        self.assertEqual(result.ratio, 0.8)
        self.assertEqual(result.verdict, "likely_done")

    def test_vague_and_duplicate_anchors(self):
        (self.root / "scripts/x.py").write_text("class Job: pass")
        for body in ("Improve things", "`scripts/x.py` `Job` `Job`"):
            self.assertNotEqual(probe(body, str(self.root)).verdict, "likely_done")


class CandidateTests(unittest.TestCase):
    def setUp(self):
        self.fx = InitiativeFixture()
        self.addCleanup(self.fx._tmp_dir.cleanup)
        self.issue = dict(number=857, title="Bakeoff", body="approved text")
        self.comment = Mock()
        self.planner = Mock()
        self.planner.choose.return_value = None
        self.service = self.fx.service(issue_lister=lambda: [self.issue],
                                       issue_commenter=self.comment, planner=self.planner)
        self.addCleanup(self.service.close)

    @patch("modules.issue_done_probe.probe", return_value=DoneProbe(
        ["scripts/x.py", "--via", "--collect"], [], 1.0, "likely_done"))
    def test_skipped_once_per_issue_logged_each_tick(self, fake):
        self.assertEqual(self.service._issue_candidates(record_skips=False), [])
        self.comment.assert_not_called()
        for _ in range(2):
            self.assertEqual(self.service._issue_candidates(), [])
        self.comment.assert_called_once()
        number, body = self.comment.call_args.args
        self.assertEqual(number, 857)
        for text in ("<!-- nexus-done-probe -->", "--collect", "--via", "scripts/x.py", "close"):
            self.assertIn(text, body)
        rows = self.service._conn.execute(
            "SELECT message FROM activity_log WHERE event='issue_done_probe'"
        ).fetchall()
        self.assertEqual([json.loads(r[0]) for r in rows],
                         [dict(issue=857, verdict="likely_done", ratio=1.0)] * 2)

    @patch("modules.issue_done_probe.probe", return_value=DoneProbe(
        ["a", "b", "c"], [], 1.0, "likely_done"))
    def test_remote_marker(self, fake):
        self.issue["comments"] = [{"body": "<!-- nexus-done-probe -->"}]
        self.assertEqual(self.service._issue_candidates(), [])
        self.comment.assert_not_called()

    @patch("modules.issue_done_probe.probe", return_value=DoneProbe(
        ["a", "b", "c"], [], 1.0, "likely_done"))
    def test_retry_after_comment_failure(self, fake):
        self.comment.side_effect = [OSError("offline"), None]
        for _ in range(3):
            self.assertEqual(self.service._issue_candidates(), [])
        self.assertEqual(self.comment.call_count, 2)

    def test_blank_body_logs_probe_without_changing_prompt(self):
        self.issue["body"] = ""
        self.service._planned_issue(self.service._issue_candidates())
        prompt = planning_prompt(self.planner.choose.call_args.args[0])
        self.assertEqual(prompt, planning_prompt([self.issue]))
        row = self.service._conn.execute(
            "SELECT to_status FROM activity_log WHERE event='issue_done_probe'"
        ).fetchone()
        self.assertEqual(row[0], "not_done")

    def test_planner_only(self):
        candidates = self.service._issue_candidates()
        self.service._planned_issue(candidates)
        prompt = planning_prompt(self.planner.choose.call_args.args[0])
        self.assertIn("Done probe: not_done (0% found)\napproved text", prompt)
        self.assertEqual(candidates[0].payload["body"], self.issue["body"])
