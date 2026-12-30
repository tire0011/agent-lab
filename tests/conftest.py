"""Shared test setup.

This file runs before any test module is imported, which is the only point at
which these can still take effect: both settings are read into module-level
constants and bound as default arguments at import time.
"""

from __future__ import annotations

import os
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import pytest


# Capture these before any test can replace them.  Besides being the clocks
# exposed by ``real_clock``, their identities make the no-drift path a genuine
# no-op (important for tests which patch clocks themselves).
_REAL_CLOCK = SimpleNamespace(
    monotonic=time.monotonic,
    perf_counter=time.perf_counter,
    time=time.time,
)


@pytest.fixture
def real_clock():
    """Return the process clocks and opt this test out of clock drift."""

    return _REAL_CLOCK


@pytest.fixture(autouse=True)
def _clock_drift(request, monkeypatch):
    """Advance each wall-clock read by the configured amount per call."""

    configured_ms = os.environ.get("NEXUS_TEST_CLOCK_DRIFT_MS")
    usefixtures = request.node.get_closest_marker("usefixtures")
    named_fixtures = set(usefixtures.args) if usefixtures is not None else set()
    # pytest does not add ``usefixtures`` marker arguments to fixturenames for
    # unittest.TestCase methods.  Honor the marker explicitly so those tests
    # can use the same real-clock opt-out as fixture-native pytest tests.
    if (configured_ms is None or "real_clock" in request.fixturenames
            or "real_clock" in named_fixtures):
        yield
        return

    drift_seconds = float(configured_ms) / 1000.0

    def make_drifting_clock(original):
        calls = 0

        def drifting_clock():
            nonlocal calls
            calls += 1
            return original() + calls * drift_seconds

        return drifting_clock

    for name in ("monotonic", "perf_counter", "time"):
        original = getattr(_REAL_CLOCK, name)
        monkeypatch.setattr(time, name, make_drifting_clock(original))

    yield

# Keep the suite out of the production log directory. `DEFAULT_LOG_DIR` is a
# relative path, so without this a test run writes into
# /agent/state/experiment-logs alongside real history - which is how test
# controller turns were first mistaken for production data while measuring
# escalation rates for #158.
# Nexus' own runtime switches from the service environment (e.g.
# AGENT_CODING_PROVIDERS=codex,claude, NEXUS_REVERIFY_PARKED=0) must not change
# test results: the timing check runs the suite with that environment, and the
# provider-rotation tests failed on the VM only (2026-11-20). Tests that need a
# switch set it themselves. NEXUS_TEST_* stays: the timing check passes its
# drift setting that way.
for _name in [n for n in os.environ if n.startswith(("NEXUS_", "AGENT_CODING_"))
              and not n.startswith("NEXUS_TEST_")]:
    del os.environ[_name]

_LOG_DIR = tempfile.mkdtemp(prefix="nexus-test-logs-")
# Assigned, not setdefault: the timing check runs the suite with the service
# environment, whose AGENT_LOG_DIR is the real log directory - the public logs
# API tests then counted 305 production entries instead of their 5.
os.environ["AGENT_LOG_DIR"] = _LOG_DIR

# api.py reads this at module level, and several service defaults resolve the
# database path at import time. Without it a suite run can touch the real
# state database.
#
# The value is not arbitrary. Every API test module sends `x-api-key:
# test-key`, and .github/workflows/tests.yml exports `AGENT_API_KEY: test-key`
# - so in CI this setdefault never fires and the suite is green. Anywhere the
# variable is unset, which is every developer machine and the VM, this line
# won the race with a *different* key and ~90 authenticated tests answered 401
# instead of 200. A suite that passes only under the one environment that
# happens to override it is not passing.
#
# Assigned, not setdefault: the timing check runs the suite with the service
# environment, which carries the real key, and then every authenticated test
# answered 401 again. Tests must never use the real key anyway.
#
# The same environment also carries the real provider credentials (Azure,
# Gemini, Mistral, Claude, GitHub). With Azure configured, the controller
# sends its turns to the real Azure API (#337), so orchestrator tests made
# paid calls and failed on the VM only. Drop the provider credentials; a test
# that needs one sets it itself.
_PROVIDER_CREDENTIALS = (
    "AZURE_OPENAI_API_KEY", "AZURE_OPENAI_ENDPOINT", "AZURE_OPENAI_DEPLOYMENT",
    "AZURE_OPENAI_API_VERSION", "OPENAI_API_KEY", "ANTHROPIC_API_KEY",
    "CLAUDE_CODE_OAUTH_TOKEN", "GEMINI_API_KEY", "MISTRAL_API_KEY",
    "GITHUB_TOKEN", "GH_TOKEN", "AGENT_GITHUB_WEBHOOK_SECRET",
)
for _name in _PROVIDER_CREDENTIALS:
    os.environ.pop(_name, None)
os.environ["AGENT_API_KEY"] = "test-key"

# The services default to AGENT_DB_PATH or /var/lib/nexus/agent.db. The coding
# agent runs this suite inside an experiment worktree on the VM, where a
# lifespan test then marked the running experiment "interrupted by service
# restart" (#309). Assigned, not setdefault: the production value is set there.
os.environ["AGENT_DB_PATH"] = str(Path(_LOG_DIR) / "agent.db")

# Test databases live in temporary directories and are deleted with them, so
# there is nothing for an fsync to protect and the suite pays for it on every
# commit. On the VM that is the dominant cost of a run: 500 commits take 5.01s
# there against 0.37s on a dev box, while pure CPU is only 1.6x slower and
# process spawning 2.8x. WAL + synchronous=NORMAL takes the same 500 commits
# from 0.463s to 0.007s.
#
# Production is untouched: modules/run_store/schema.py only relaxes durability
# when this variable says so, and nothing outside the test suite sets it.
os.environ.setdefault("NEXUS_DB_DURABILITY", "relaxed")

# Mailbox configuration is required at import time by api.py. Point it at an
# isolated canonical-layout checkout so tests can never fall back to /agent.
# Assigned, not setdefault: the service environment exports the real mailbox
# checkout, and a test must never read or write the real mailbox.
os.environ["AGENT_MAILBOX_REPO_PATH"] = str(Path(_LOG_DIR) / "mailbox-repo")

# The suite must never reach a real model provider. It could: the controller
# escalates to `codex_readonly` when a prompt exceeds the local budget, and on
# the VM the codex binary exists - so a test whose injected client was supposed
# to answer instead spent a real ~6s Codex call, returned a different answer,
# and failed. Worse, whether that happened depended on how much memory the host
# had free, so results varied between runs (#158).
#
# Assigned, not setdefault: the isolation must not depend on the variable
# happening to be unset. The service currently relies on the module default
# rather than setting it, but any shell or future deployment that does set it
# would otherwise hand the suite a working binary again. A test that needs a
# codex path sets it through monkeypatch, which applies after this file runs.
os.environ["AGENT_CODEX_BIN"] = str(Path(_LOG_DIR) / "no-codex-binary-in-tests")

# Same isolation for the second coding agent: the claude CLI is installed on
# the VM too, and a task whose provider was drawn at random would otherwise
# spend a real Claude call. With both binaries unreachable, the provider draw
# finds nothing installed and falls back to codex, which keeps the suite
# deterministic as well.
os.environ["AGENT_CLAUDE_BIN"] = str(Path(_LOG_DIR) / "no-claude-binary-in-tests")
# Same for the Mistral Vibe CLI: a test must never start the real `vibe`.
os.environ["AGENT_VIBE_BIN"] = str(Path(_LOG_DIR) / "no-vibe-binary-in-tests")

# Same isolation for the local model server: llama-server runs on the VM, so
# an accidentally default-constructed client can otherwise make a real request
# and wait for its 300-second timeout. Assigned, not setdefault, because the
# production URL is present in the VM environment. Tests that need a model URL
# set it through monkeypatch after this file runs.
_UNREACHABLE_LOCAL_MODEL_URL = "http://127.0.0.1:9"
os.environ["LOCAL_MODEL_URL"] = _UNREACHABLE_LOCAL_MODEL_URL
os.environ["LLAMA_CPP_BASE_URL"] = _UNREACHABLE_LOCAL_MODEL_URL
os.environ["LLAMA_API_URL"] = _UNREACHABLE_LOCAL_MODEL_URL

# Measured local-model throughput (#642) sizes the local worker's prompts. A
# suite run must neither read the VM's real measurements (results would then
# depend on the host) nor write fake ones into them. Assigned, not setdefault.
os.environ["LOCAL_MODEL_RATES_PATH"] = str(Path(_LOG_DIR) / "local-model-rates.json")

# Streaming (#667) is on by default in production. The suite's many client
# tests mock ``httpx.AsyncClient.post`` (the non-stream wire protocol), so the
# suite runs non-streamed unless a test opts in (``stream=True`` or
# monkeypatch); tests/test_issue_667_llama_streaming.py checks the default.
os.environ["LOCAL_MODEL_STREAM"] = "0"

# The slow-machine check (#689) is on by default in production verification.
# Many suite tests drive ``_verify`` against throwaway repositories, where a
# second, real pytest run would be slow and - with no pytest-collectable test -
# fail closed to needs_review. Tests of the check itself opt in explicitly.
# Assigned, not setdefault: a shell that exports it must not change results.
os.environ["NEXUS_TIMING_CHECK"] = "0"
# Its local repair (#711) would call the real llama-server; its tests opt in.
os.environ["NEXUS_TIMING_LOCAL_REPAIR"] = "0"
# The targeted verification subset (#989 part 2) is on by default in
# production verification. Suite tests drive ``_verify`` against throwaway
# repositories whose new test files hold no unittest-collectable test, so a
# subset run collects zero tests - exit 0 on Python <= 3.11, but exit 5
# (no tests ran) on 3.12+. Run the full suite here; the wiring tests opt in.
# Assigned, not setdefault: a shell that exports it must not change results.
os.environ["NEXUS_TARGETED_VERIFICATION"] = "0"

# The tick's host check (modules/host_health) would look at - and on low disk
# clean - this machine's own temp dir. Tests of the check call it directly.
os.environ["NEXUS_HEALTH_CHECK"] = "0"
# Nor would any test run the real weekly CLI updates (modules/cli_updates).
os.environ["NEXUS_CLI_UPDATE"] = "0"
# Nor the weekly open review, which would start a real coding agent (modules/weekly_review).
os.environ["NEXUS_WEEKLY_REVIEW"] = "0"
# Nor prune this machine's real experiment or Vibe logs (modules/log_retention).
os.environ["NEXUS_LOG_RETENTION"] = "0"
# Nor the outlook, which would start a real web-searching agent (modules/outlook).
os.environ["NEXUS_OUTLOOK"] = "0"
# Nor the automatic speed-admission probe (#1168), which would start a real
# isolated llama-server on this machine's downloaded GGUFs (/opt/local-models
# exists on the VM and holds real models). Its tests opt in through
# monkeypatch/patch.dict after this file runs.
os.environ["NEXUS_SPEED_PROBE_AUTO"] = "0"
# Nor the function-fill probe (#1344); its tests opt in through monkeypatch.
os.environ["NEXUS_FUNCTION_FILL_PROBE"] = "0"
# Nor the prereview probe (#1313); its tests opt in through monkeypatch.
os.environ["NEXUS_PREREVIEW_PROBE_AUTO"] = "0"
