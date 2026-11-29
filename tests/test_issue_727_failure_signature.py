"""#871 (part 1 of #727): signature/group_failures tests in modules/failure_triage.py.

Same exception with different numbers, paths or hex ids gives one signature;
different exception types differ; 40 tails sharing one 401 form a single group
of 40; empty or garbage tails yield ``unknown``; the group order is stable
across runs with the same input. Pure functions only - no DB, no model, no
network.
"""

from __future__ import annotations

import unittest

from modules.failure_triage import UNKNOWN_SIGNATURE, group_failures, signature


def tail_of(exc_line: str, file: str = "/home/agent/run/tests/test_x.py", line: int = 42) -> str:
    return f'  File "{file}", line {line}, in test_x\n    assert r.status_code == 200\nE   {exc_line}\n'


class SignatureTest(unittest.TestCase):
    def test_numbers_paths_hex_durations_normalised(self) -> None:
        template = ("AssertionError: assert 401 == 200 for {path} "
                    "(request {hex_id} took {duration}, run {run})")
        cases = [
            ("/home/agent/run/tests/test_x.py", "0xdeadbeef", "1.5s", 1),
            ("/tmp/other/tests/test_y.py", "0x1234abcd", "30s", 2),
            ("C:\\Users\\agent\\run\\test_z.py", "0xabcdef01", "2m30s", 3),
            ("/var/lib/agent/key.pem", "deadbeef1234", "250ms", 4),
        ]
        sigs = {signature(tail_of(template.format(path=p, hex_id=h, duration=d, run=r)))
                for p, h, d, r in cases}
        self.assertEqual(sigs, {"AssertionError: assert <n> == <n> for <path> "
                                    "(request <hex> took <duration>, run <n>)"})

    def test_bare_exception_type(self) -> None:
        self.assertEqual(signature(tail_of("TimeoutError")), "TimeoutError")
        self.assertEqual(signature("TimeoutError"), "TimeoutError")

    def test_pytest_summary_after_traceback(self) -> None:
        tail = tail_of("AssertionError: 401 != 200") + \
            "FAILED tests/test_x.py::test_x - AssertionError: 401 != 200\n"
        self.assertEqual(signature(tail), "AssertionError: <n> != <n>")

    def test_different_exception_types_differ(self) -> None:
        self.assertNotEqual(signature(tail_of("ValueError: bad input")),
                            signature(tail_of("AssertionError: bad input")))
        self.assertNotEqual(signature(tail_of("TimeoutError")),
                            signature(tail_of("AssertionError: bad input")))

    def test_empty_and_garbage_unknown(self) -> None:
        for bad in ("", "  \n\t\n ", "garbage output\n??? !!!\n", "FAILED", "some random text"):
            self.assertEqual(signature(bad), UNKNOWN_SIGNATURE, msg=repr(bad))


class GroupFailuresTest(unittest.TestCase):
    def test_forty_tails_shared_401_one_group(self) -> None:
        tails = {f"tests/test_mod_{i}.py::test_case_{i}": tail_of(
            f"AssertionError: 401 != 200  # run {i} from /home/agent/run_{i}/tests/test_mod_{i}.py",
            file=f"/home/agent/run_{i}/tests/test_mod_{i}.py", line=i + 1) for i in range(40)}
        groups = group_failures(tails)
        self.assertEqual(len(groups), 1)
        self.assertEqual(groups[0]["count"], 40)
        self.assertEqual(groups[0]["signature"], signature(tails["tests/test_mod_0.py::test_case_0"]))
        self.assertEqual(groups[0]["test_ids"], sorted(tails))

    def test_sorted_by_count_then_signature(self) -> None:
        tails = {
            "t1": tail_of("AssertionError: 401 != 200"),
            "t2": tail_of("AssertionError: 403 != 201"),
            "t3": tail_of("ValueError: bad input"),
            "t4": tail_of("ValueError: bad input"),
            "t5": tail_of("TimeoutError"),
        }
        groups = group_failures(tails)
        self.assertEqual([(g["signature"], g["count"]) for g in groups],
                         [("AssertionError: <n> != <n>", 2),
                          ("ValueError: bad input", 2),
                          ("TimeoutError", 1)])
        self.assertEqual(groups[0]["test_ids"], ["t1", "t2"])

    def test_garbage_groups_under_unknown(self) -> None:
        self.assertEqual(group_failures({"t1": "", "t2": "garbage\n!!!"}),
                         [{"signature": UNKNOWN_SIGNATURE, "test_ids": ["t1", "t2"], "count": 2}])

    def test_order_stable_across_runs_and_input_order(self) -> None:
        tails = {"b": tail_of("AssertionError: 401 != 200"),
                 "a": tail_of("AssertionError: 500 != 200"),
                 "c": tail_of("TimeoutError"),
                 "d": ""}
        self.assertEqual(group_failures(tails), group_failures(dict(tails)))
        self.assertEqual(group_failures(tails),
                         group_failures(dict(reversed(list(tails.items())))))


if __name__ == "__main__":
    unittest.main()
