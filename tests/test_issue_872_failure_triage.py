"""#872 (part 2 of #727): triage() tests - rule first, local model second.

The rule path labels a >= 10-test group whose test files all miss the change
``host_blocker`` with zero model calls (the fake client asserts that). Every
other group goes to the (fake) local llama-server: a valid JSON-schema answer
is parsed; malformed JSON, an off-schema answer, a timeout, an unreachable
model and a local_too_slow rate budget each yield ``unclear``. Credentials in
the sample tails are redacted before the prompt is built. No wiring into
verification - nothing here is imported by the verification path.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from modules.failure_triage import (
    HOST_BLOCKER_MIN_TESTS,
    LABELS,
    LABEL_EXPERIMENT_FAULT,
    LABEL_HOST_BLOCKER,
    LABEL_UNCLEAR,
    MAX_LABEL_TOKENS,
    TRIAGE_RESPONSE_FORMAT,
    group_failures,
    triage,
)


class FakeClient:
    """Scripted local-model stand-in; records every call's prompt and options."""

    model = "triage-fake"
    timeout = 60.0

    def __init__(self, response: str = "", error: BaseException | None = None):
        self._response = response
        self._error = error
        self.calls: list[dict] = []

    async def complete(self, prompt, system="", temperature=0.0, max_tokens=1024,
                       response_format=None, **kwargs):
        self.calls.append({
            "prompt": prompt,
            "system": system,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "response_format": response_format,
        })
        if self._error is not None:
            raise self._error
        return self._response


def tail(marker: str, exc: str = "AssertionError: 401 != 200") -> str:
    """A pytest tail whose signature ignores the marker line but keeps it in the text."""
    return f"# {marker}\n  File \"/home/agent/run/tests/test_x.py\", line 3, in test_x\nE   {exc}\n"


def write_repo(root: Path, files: dict[str, str]) -> None:
    for rel, content in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")


def plain_tests(count: int, prefix: str = "tests/test_t") -> dict[str, str]:
    return {f"{prefix}{i}.py": "import pytest\n\n\ndef test_ok():\n    assert True\n"
            for i in range(count)}


def make_groups(tails: dict[str, str]) -> list[dict]:
    groups = group_failures(tails)
    for group in groups:
        group["tails"] = {test_id: tails[test_id] for test_id in group["test_ids"]}
    return groups


def touching_tails(count: int, changed_module_file: str = "modules/changed.py") -> dict[str, str]:
    """*count* tests where the first one imports the changed module."""
    return {f"tests/test_t{i}.py::test_ok": tail(f"m{i}") for i in range(count)}


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """Run triage with cwd = a throwaway repository root."""
    monkeypatch.chdir(tmp_path)
    return tmp_path


def test_empty_groups_return_empty(repo):
    assert triage([], ["modules/changed.py"], client=FakeClient()) == []


def test_host_blocker_rule_path_makes_zero_model_calls(repo):
    write_repo(repo, plain_tests(HOST_BLOCKER_MIN_TESTS + 1))
    tails = {f"tests/test_t{i}.py::test_ok": tail(f"m{i}")
             for i in range(HOST_BLOCKER_MIN_TESTS + 1)}
    client = FakeClient('{"label": "experiment_fault", "why": "must not be used"}')

    results = triage(make_groups(tails), ["modules/changed.py"], client=client)

    assert len(results) == 1
    assert results[0]["label"] == LABEL_HOST_BLOCKER
    assert "rule" in results[0]["why"]
    assert results[0]["signature"] == "AssertionError: <n> != <n>"
    assert client.calls == []


def test_imports_are_resolved_from_the_experiment_worktree(repo):
    files = plain_tests(HOST_BLOCKER_MIN_TESTS)
    write_repo(repo, files)
    worktree = repo / "worktree"
    write_repo(worktree, {**files, "tests/test_t0.py": "from modules import changed\n"})
    groups = make_groups(touching_tails(HOST_BLOCKER_MIN_TESTS))
    client = FakeClient('{"label": "experiment_fault", "why": "imports the changed module"}')

    result = triage(groups, ["modules/changed.py"], client=client, worktree_path=worktree)

    assert [row["label"] for row in result] == [LABEL_EXPERIMENT_FAULT]
    assert len(client.calls) == 1


def test_nine_tests_still_go_to_the_model(repo):
    write_repo(repo, plain_tests(HOST_BLOCKER_MIN_TESTS - 1))
    tails = {f"tests/test_t{i}.py::test_ok": tail(f"m{i}")
             for i in range(HOST_BLOCKER_MIN_TESTS - 1)}
    client = FakeClient('{"label": "experiment_fault", "why": "small group"}')

    results = triage(make_groups(tails), ["modules/changed.py"], client=client)

    assert [r["label"] for r in results] == [LABEL_EXPERIMENT_FAULT]
    assert len(client.calls) == 1


def test_test_importing_changed_module_goes_to_the_model(repo):
    files = plain_tests(HOST_BLOCKER_MIN_TESTS + 1)
    files["tests/test_t0.py"] = "from modules import changed\n"
    write_repo(repo, files)
    tails = {f"tests/test_t{i}.py::test_ok": tail(f"m{i}")
             for i in range(HOST_BLOCKER_MIN_TESTS + 1)}
    client = FakeClient('{"label": "experiment_fault", "why": "touches the change"}')

    results = triage(make_groups(tails), ["modules/changed.py"], client=client)

    assert len(client.calls) == 1
    assert results[0]["label"] == LABEL_EXPERIMENT_FAULT


def test_changed_test_file_itself_goes_to_the_model(repo):
    write_repo(repo, plain_tests(HOST_BLOCKER_MIN_TESTS + 1))
    tails = {f"tests/test_t{i}.py::test_ok": tail(f"m{i}")
             for i in range(HOST_BLOCKER_MIN_TESTS + 1)}
    client = FakeClient('{"label": "experiment_fault", "why": "the test file changed"}')

    results = triage(make_groups(tails), ["tests/test_t0.py", "modules/other.py"], client=client)

    assert len(client.calls) == 1
    assert results[0]["label"] == LABEL_EXPERIMENT_FAULT


def test_missing_test_file_counts_as_touching(repo):
    write_repo(repo, plain_tests(HOST_BLOCKER_MIN_TESTS))
    tails = {f"tests/test_t{i}.py::test_ok": tail(f"m{i}") for i in range(HOST_BLOCKER_MIN_TESTS)}
    tails["tests/test_missing.py::test_ok"] = tail("gone")
    client = FakeClient('{"label": "unclear", "why": "cannot read the test file"}')

    results = triage(make_groups(tails), ["modules/changed.py"], client=client)

    assert len(client.calls) == 1
    assert results[0]["label"] == LABEL_UNCLEAR


def test_relative_import_is_resolved_against_the_test_package(repo):
    files = plain_tests(HOST_BLOCKER_MIN_TESTS)
    files["tests/helpers.py"] = "THING = 1\n"
    files["tests/sub/test_rel.py"] = "from ..helpers import THING\n"
    write_repo(repo, files)
    # 10 untouched tests form one group; the relatively-importing test another.
    tails = {f"tests/test_t{i}.py::test_ok": tail(f"m{i}") for i in range(HOST_BLOCKER_MIN_TESTS)}
    tails["tests/sub/test_rel.py::test_ok"] = tail("rel", exc="ValueError: bad input")
    client = FakeClient('{"label": "experiment_fault", "why": "relative import hits tests.helpers"}')

    results = triage(make_groups(tails), ["tests/helpers.py"], client=client)

    # Largest group first: the untouched 10 are host_blocker by rule, the
    # relative-importing one is labelled by the model - one call in total.
    assert [r["label"] for r in results] == [LABEL_HOST_BLOCKER, LABEL_EXPERIMENT_FAULT]
    assert len(client.calls) == 1
    assert "rel" in client.calls[0]["prompt"]  # the model saw the touching group's tail


def test_relative_import_of_an_untouched_module_stays_host_blocker(repo):
    files = plain_tests(HOST_BLOCKER_MIN_TESTS - 1)
    files["tests/sub/test_other.py"] = "from ..other import thing\n"
    write_repo(repo, files)
    tails = {f"tests/test_t{i}.py::test_ok": tail(f"m{i}")
             for i in range(HOST_BLOCKER_MIN_TESTS - 1)}
    tails["tests/sub/test_other.py::test_ok"] = tail("other")
    client = FakeClient('{"label": "experiment_fault", "why": "must not be used"}')

    results = triage(make_groups(tails), ["tests/helpers.py"], client=client)

    assert [r["label"] for r in results] == [LABEL_HOST_BLOCKER]
    assert client.calls == []


def test_valid_answer_is_parsed_and_prompt_carries_the_inputs(repo):
    files = plain_tests(1)
    files["tests/test_t0.py"] = "import modules.changed\n"
    write_repo(repo, files)
    tails = {f"tests/test_t{i}.py::test_ok": tail(f"TAIL_{chr(65 + i)}")
             for i in range(3)}
    client = FakeClient(json.dumps({"label": "experiment_fault", "why": "the diff broke it"}))

    results = triage(make_groups(tails), ["modules/changed.py"], client=client)

    assert results[0]["label"] == LABEL_EXPERIMENT_FAULT
    assert results[0]["why"] == "the diff broke it"
    assert len(client.calls) == 1
    call = client.calls[0]
    prompt = call["prompt"]
    assert "AssertionError: <n> != <n>" in prompt
    assert "modules/changed.py" in prompt
    # Exactly two sample tails: TAIL_A and TAIL_B, not TAIL_C.
    assert "TAIL_A" in prompt and "TAIL_B" in prompt and "TAIL_C" not in prompt
    assert call["max_tokens"] <= MAX_LABEL_TOKENS
    assert call["temperature"] == 0.0
    schema = call["response_format"]["json_schema"]["schema"]
    assert schema["properties"]["label"]["enum"] == list(LABELS)
    assert call["response_format"]["type"] == "json_schema"


def test_response_format_is_the_nexus_json_schema_shape():
    assert TRIAGE_RESPONSE_FORMAT["type"] == "json_schema"
    schema = TRIAGE_RESPONSE_FORMAT["json_schema"]["schema"]
    assert schema["properties"]["label"]["enum"] == list(LABELS)
    assert schema["required"] == ["label", "why"]
    assert schema["additionalProperties"] is False


@pytest.mark.parametrize("response", [
    "sorry, I cannot answer {{{",                      # malformed JSON
    "not even json",                                   # no JSON object
    '{"label": "maybe", "why": "x"}',                  # label off the enum
    '{"label": "unclear"}',                            # missing why
    '{"label": "unclear", "why": ""}',                 # empty why
    '{"label": "unclear", "why": "ok", "extra": 1}',   # additionalProperties: false
    '[{"label": "unclear", "why": "x"}]',              # not an object at the top
])
def test_malformed_or_off_schema_answers_give_unclear(repo, response):
    write_repo(repo, plain_tests(1))
    tails = {"tests/test_t0.py::test_ok": tail("m0")}
    client = FakeClient(response)

    results = triage(make_groups(tails), ["modules/changed.py"], client=client)

    assert len(client.calls) == 1
    assert results[0]["label"] == LABEL_UNCLEAR


def test_timeout_gives_unclear(repo):
    write_repo(repo, plain_tests(1))
    tails = {"tests/test_t0.py::test_ok": tail("m0")}
    client = FakeClient(error=asyncio.TimeoutError())

    results = triage(make_groups(tails), ["modules/changed.py"], client=client)

    assert results[0]["label"] == LABEL_UNCLEAR
    assert "TimeoutError" in results[0]["why"]


def test_unavailable_model_gives_unclear(repo):
    write_repo(repo, plain_tests(1))
    tails = {"tests/test_t0.py::test_ok": tail("m0")}
    client = FakeClient(error=ConnectionError("connection refused"))

    results = triage(make_groups(tails), ["modules/changed.py"], client=client)

    assert results[0]["label"] == LABEL_UNCLEAR
    assert "ConnectionError" in results[0]["why"]


def test_default_client_unreachable_gives_unclear(repo, monkeypatch):
    """client=None builds the real LlamaCppClient; conftest points it at a dead URL."""
    write_repo(repo, plain_tests(1))
    tails = {"tests/test_t0.py::test_ok": tail("m0")}

    results = triage(make_groups(tails), ["modules/changed.py"], client=None)

    assert results[0]["label"] == LABEL_UNCLEAR


def test_local_too_slow_gives_unclear_without_a_model_call(repo, monkeypatch, tmp_path):
    rates = tmp_path / "rates.json"
    rates.write_text(json.dumps({"models": {"triage-fake": {
        "prompt_tokens_per_second": [0.2],
        "generation_tokens_per_second": [0.1],
    }}}), encoding="utf-8")
    monkeypatch.setenv("LOCAL_MODEL_RATES_PATH", str(rates))
    write_repo(repo, plain_tests(1))
    tails = {"tests/test_t0.py::test_ok": tail("m0")}
    client = FakeClient('{"label": "experiment_fault", "why": "must not be used"}')

    results = triage(make_groups(tails), ["modules/changed.py"], client=client)

    assert results[0]["label"] == LABEL_UNCLEAR
    assert "local_too_slow" in results[0]["why"]
    assert client.calls == []


def test_fast_measured_rates_still_cap_output_at_120(repo, monkeypatch, tmp_path):
    rates = tmp_path / "rates.json"
    rates.write_text(json.dumps({"models": {"triage-fake": {
        "prompt_tokens_per_second": [500.0],
        "generation_tokens_per_second": [500.0],
    }}}), encoding="utf-8")
    monkeypatch.setenv("LOCAL_MODEL_RATES_PATH", str(rates))
    write_repo(repo, plain_tests(1))
    tails = {"tests/test_t0.py::test_ok": tail("m0")}
    client = FakeClient('{"label": "host_blocker", "why": "fine"}')

    results = triage(make_groups(tails), ["modules/changed.py"], client=client)

    assert results[0]["label"] == LABEL_HOST_BLOCKER
    assert client.calls[0]["max_tokens"] == MAX_LABEL_TOKENS == 120


def test_credentials_in_tails_are_redacted_before_the_prompt_is_built(repo):
    sk_key = "sk-" + "aB1cD2eF3g4H5"          # sk-[A-Za-z0-9]{10,}
    gh_token = "ghp_" + "Zz9Yy8Xx7Ww6" * 2     # ghp_[A-Za-z0-9]{16,}
    bearer = "Bearer eyJhbGciOiJIUzI1NiJ9.sig"
    assignment = "password=hunter2hunter2"
    secret_tail = tail("secret", exc=(
        f"RuntimeError: call failed with {sk_key} {gh_token} {bearer} {assignment}"))
    write_repo(repo, plain_tests(1))
    files = plain_tests(1)
    files["tests/test_t0.py"] = "import modules.changed\n"
    write_repo(repo, files)
    tails = {"tests/test_t0.py::test_ok": secret_tail}
    client = FakeClient('{"label": "unclear", "why": "redacted"}')

    results = triage(make_groups(tails), ["modules/changed.py"], client=client)

    assert results[0]["label"] == LABEL_UNCLEAR
    prompt = client.calls[0]["prompt"]
    for secret in (sk_key, gh_token, "eyJhbGciOiJIUzI1NiJ9.sig", "hunter2hunter2"):
        assert secret not in prompt, secret
    assert "[REDACTED]" in prompt
    assert secret_tail not in prompt


def test_results_keep_group_order_across_rule_and_model_paths(repo):
    files = plain_tests(HOST_BLOCKER_MIN_TESTS)
    files["tests/test_hot.py"] = "import modules.changed\n"
    write_repo(repo, files)
    tails = {f"tests/test_t{i}.py::test_ok": tail(f"m{i}")
             for i in range(HOST_BLOCKER_MIN_TESTS)}
    tails["tests/test_hot.py::test_ok"] = tail("hot", exc="ValueError: bad input")
    client = FakeClient('{"label": "experiment_fault", "why": "one hot test"}')

    results = triage(make_groups(tails), ["modules/changed.py"], client=client)

    assert [r["label"] for r in results] == [LABEL_HOST_BLOCKER, LABEL_EXPERIMENT_FAULT]
    assert [r["signature"] for r in results] == [
        "AssertionError: <n> != <n>", "ValueError: bad input"]
    assert len(client.calls) == 1
