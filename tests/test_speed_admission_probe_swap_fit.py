"""Issue #1174: swap-fit evidence on the ``skipped_memory`` path.

When a GGUF does not fit in MemAvailable the probe records
``skipped_memory`` without starting anything. As long as the live
llama-server is loaded, no candidate of 7B or more can ever be measured, so
the row now also carries read-only evidence whether the model would fit if
it *replaced* the live model: ``live_server_rss_bytes`` scans a (fake) /proc
tree for the process whose ``exe`` symlink resolves to a ``llama-server``
executable (the kernel-recorded identity - argv[0] in the cmdline is
spoofable via ``exec -a`` and must not supply a false RSS, #1176 review)
**and** whose cmdline carries ``--port 8080`` (both are required - the port
alone could belong to an unrelated application, whose RSS would give a false
swap verdict) and reads its VmRSS, parsed as raw bytes so an undecodable
status file yields an unknown RSS instead of aborting the run. The scan
continues past a matching process whose status is unreadable or has no
usable VmRSS line, so another matching llama-server on the same port can
still supply the RSS (#1176 review). ``probe_model`` writes
``live_rss_bytes``, ``mem_if_swapped_bytes`` and ``fits_if_swapped``
into the details. The Markdown table gains a ``fits if swapped`` column
(yes/no/unknown) and the ``--comment`` output names every yes candidate as
"measurable only with a swap; owner run needed".

These tests use fake proc trees in tmp_path; no real server is started, no
signal is sent and the launcher must never be called on this path (#987).
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "speed_admission_probe", ROOT / "scripts" / "speed_admission_probe.py")
assert SPEC and SPEC.loader
probe = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(probe)

# The call settings, as in tests/test_speed_admission_probe.py.
DRAFT = {"timeout": 810.0, "max_output_tokens": 1024}
REPLAY = {"timeout": 900.0, "max_output_tokens": 4096}

# A live llama-server cmdline bound to the production port 8080.
LLAMA_CMDLINE_8080 = (b"llama-server\x00--model\x00/opt/local-models/live.gguf\x00"
                      b"--host\x00127.0.0.1\x00--port\x008080\x00--threads\x004\x00")

# The exe symlink target of the live server. A dangling symlink is fine:
# readlink only reads the link, and the fake tree contains no real binaries.
LLAMA_EXE = "/usr/local/bin/llama-server"


def _add_process(proc_root: Path, pid: int, cmdline: bytes,
                 status: str | bytes | None, exe: str | None = None) -> Path:
    """One fake ``/proc/<pid>``; ``status=None`` makes status a directory.

    A directory cannot be read as a text file (IsADirectoryError, an OSError)
    even for root, which is how the unreadable-status case is faked. Bytes
    status allows undecodable content (the invalid-UTF-8 case). ``exe`` is
    the target of the ``/proc/<pid>/exe`` symlink (dangling is fine);
    ``exe=None`` leaves the symlink absent, which is how an unreadable exe
    is faked - identity then cannot be confirmed and the process is skipped.
    """
    entry = proc_root / str(pid)
    entry.mkdir(parents=True)
    (entry / "cmdline").write_bytes(cmdline)
    if exe is not None:
        (entry / "exe").symlink_to(exe)
    if status is None:
        (entry / "status").mkdir()
    elif isinstance(status, bytes):
        (entry / "status").write_bytes(status)
    else:
        (entry / "status").write_text(status, encoding="utf-8")
    return entry


def _status_with_rss(rss_kb: int) -> str:
    return f"Name:\tllama-server\nVmRSS:\t {rss_kb} kB\n"


def _meminfo(path: Path, available_kb: int) -> Path:
    path.write_text(f"MemTotal: 16000000 kB\nMemAvailable: {available_kb} kB\n",
                    encoding="utf-8")
    return path


def _no_bench(*args, **kwargs):
    raise AssertionError("the bench must never run on the skipped_memory path")


class _RecordingLauncher:
    """Records every call; the skipped_memory path must never launch."""

    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def __call__(self, argv, *, url):
        self.calls.append(list(argv))
        raise AssertionError("the launcher must never be called on the skipped_memory path")


def _probe(model_path: Path, meminfo_path: Path, proc_root: Path,
           launcher: _RecordingLauncher) -> dict:
    return probe.probe_model(
        model_path, ctx=4096, threads=4, server_bin="llama-server",
        launcher=launcher, bench_fn=_no_bench, port_picker=lambda: 8123,
        seed=42, bench_timeout=30.0, meminfo_path=meminfo_path,
        draft=DRAFT, replay=REPLAY, proc_root=proc_root)


def test_live_server_rss_bytes_reads_vm_rss_of_the_live_port_process(tmp_path):
    proc_root = tmp_path / "proc"
    proc_root.mkdir()
    # An unrelated application is never the live server, whatever port its
    # cmdline carries: its RSS must not supply a swap verdict (#1174 review).
    _add_process(proc_root, 100, b"some-other-app\x00--port\x009090\x00",
                 _status_with_rss(5), exe="/usr/bin/some-other-app")
    _add_process(proc_root, 4242, LLAMA_CMDLINE_8080, _status_with_rss(3000000),
                 exe=LLAMA_EXE)
    assert probe.live_server_rss_bytes(proc_root) == 3000000 * 1024
    # Even when asked for that port explicitly, the unrelated app is ignored.
    assert probe.live_server_rss_bytes(proc_root, port=9090) is None


def test_unrelated_process_on_the_live_port_preceding_the_real_server_is_ignored(tmp_path):
    """#1174 review: port match alone must not select an unrelated app."""
    proc_root = tmp_path / "proc"
    proc_root.mkdir()
    # Lower pid, same --port 8080, but not a llama-server executable.
    _add_process(proc_root, 100, b"some-other-app\x00--port\x008080\x00",
                 _status_with_rss(5), exe="/usr/bin/some-other-app")
    _add_process(proc_root, 4242, LLAMA_CMDLINE_8080, _status_with_rss(3000000),
                 exe=LLAMA_EXE)
    assert probe.live_server_rss_bytes(proc_root) == 3000000 * 1024


def test_unrelated_process_on_the_live_port_alone_is_not_the_live_server(tmp_path):
    proc_root = tmp_path / "proc"
    proc_root.mkdir()
    _add_process(proc_root, 100, b"some-other-app\x00--port\x008080\x00",
                 _status_with_rss(5), exe="/usr/bin/some-other-app")
    assert probe.live_server_rss_bytes(proc_root) is None
    # The probe records an unknown swap fit and launches nothing.
    meminfo = _meminfo(tmp_path / "meminfo", 1000000)
    model = tmp_path / "candidate.gguf"
    model.write_bytes(b"x" * 100)
    launcher = _RecordingLauncher()
    row = _probe(model, meminfo, proc_root, launcher)
    assert row["status"] == "skipped_memory"
    assert row["details"]["live_rss_bytes"] is None
    assert row["details"]["mem_if_swapped_bytes"] is None
    assert row["details"]["fits_if_swapped"] is None
    assert launcher.calls == []


def test_live_server_rss_bytes_matches_a_full_path_exe_symlink(tmp_path):
    """The exe symlink target carries directories; the basename identifies."""
    proc_root = tmp_path / "proc"
    proc_root.mkdir()
    _add_process(proc_root, 4242,
                 b"/usr/local/bin/llama-server\x00--model\x00/live.gguf\x00"
                 b"--port\x008080\x00",
                 _status_with_rss(2000), exe=LLAMA_EXE)
    assert probe.live_server_rss_bytes(proc_root) == 2000 * 1024


def test_spoofed_argv0_does_not_supply_a_false_rss(tmp_path):
    """#1176 review: argv[0] is spoofable; the exe symlink is the identity."""
    proc_root = tmp_path / "proc"
    proc_root.mkdir()
    # `exec -a llama-server some-other-app --port 8080`: argv[0] claims to be
    # llama-server, but the kernel-recorded exe is the other binary.
    _add_process(proc_root, 100, b"llama-server\x00--port\x008080\x00",
                 _status_with_rss(5), exe="/usr/bin/some-other-app")
    assert probe.live_server_rss_bytes(proc_root) is None
    # The probe records an unknown swap fit and launches nothing.
    meminfo = _meminfo(tmp_path / "meminfo", 1000000)
    model = tmp_path / "candidate.gguf"
    model.write_bytes(b"x" * 100)
    launcher = _RecordingLauncher()
    row = _probe(model, meminfo, proc_root, launcher)
    assert row["status"] == "skipped_memory"
    assert row["details"]["live_rss_bytes"] is None
    assert row["details"]["mem_if_swapped_bytes"] is None
    assert row["details"]["fits_if_swapped"] is None
    assert launcher.calls == []


def test_spoofed_argv0_preceding_the_real_server_is_ignored(tmp_path):
    """A forged argv[0] on a lower pid must not win over the real server."""
    proc_root = tmp_path / "proc"
    proc_root.mkdir()
    _add_process(proc_root, 100, b"llama-server\x00--port\x008080\x00",
                 _status_with_rss(5), exe="/usr/bin/some-other-app")
    _add_process(proc_root, 4242, LLAMA_CMDLINE_8080, _status_with_rss(3000000),
                 exe=LLAMA_EXE)
    assert probe.live_server_rss_bytes(proc_root) == 3000000 * 1024


def test_exe_symlink_identifies_the_server_whatever_argv0_claims(tmp_path):
    """The kernel-recorded exe wins: a renamed argv[0] must not hide the server."""
    proc_root = tmp_path / "proc"
    proc_root.mkdir()
    _add_process(proc_root, 4242,
                 b"renamed-argv0\x00--model\x00/live.gguf\x00--port\x008080\x00",
                 _status_with_rss(2000), exe=LLAMA_EXE)
    assert probe.live_server_rss_bytes(proc_root) == 2000 * 1024


def test_exe_symlink_with_a_deleted_suffix_still_matches(tmp_path):
    """A binary replaced while running shows a ' (deleted)' exe target."""
    proc_root = tmp_path / "proc"
    proc_root.mkdir()
    _add_process(proc_root, 4242, LLAMA_CMDLINE_8080, _status_with_rss(2000),
                 exe="/usr/local/bin/llama-server (deleted)")
    assert probe.live_server_rss_bytes(proc_root) == 2000 * 1024


def test_unreadable_exe_symlink_fails_safe_to_no_match(tmp_path):
    """A matching cmdline without a readable exe symlink supplies no RSS."""
    proc_root = tmp_path / "proc"
    proc_root.mkdir()
    # No exe symlink at all: the identity cannot be confirmed.
    _add_process(proc_root, 100, LLAMA_CMDLINE_8080, _status_with_rss(5))
    # An exe entry that is not a symlink: readlink fails on a directory.
    entry = _add_process(proc_root, 101, LLAMA_CMDLINE_8080, _status_with_rss(5))
    (entry / "exe").mkdir()
    assert probe.live_server_rss_bytes(proc_root) is None


def test_empty_cmdline_is_not_a_match(tmp_path):
    proc_root = tmp_path / "proc"
    proc_root.mkdir()
    # Even with a matching exe symlink, no port argument means no match.
    _add_process(proc_root, 100, b"", _status_with_rss(5), exe=LLAMA_EXE)
    assert probe.live_server_rss_bytes(proc_root) is None


def test_process_that_exits_mid_scan_is_skipped(tmp_path):
    """A pid whose cmdline vanished (or is not a directory) must not stop the scan."""
    proc_root = tmp_path / "proc"
    proc_root.mkdir()
    (proc_root / "100").mkdir()  # no cmdline file: exited between iterdir and read
    (proc_root / "101").write_text("not a directory", encoding="utf-8")
    _add_process(proc_root, 4242, LLAMA_CMDLINE_8080, _status_with_rss(3000000),
                 exe=LLAMA_EXE)
    assert probe.live_server_rss_bytes(proc_root) == 3000000 * 1024


def test_undecodable_status_still_reads_an_intact_vm_rss_line(tmp_path):
    """#1174 review: invalid UTF-8 must not raise UnicodeDecodeError."""
    proc_root = tmp_path / "proc"
    proc_root.mkdir()
    _add_process(proc_root, 4242, LLAMA_CMDLINE_8080,
                 b"Name:\tllama-server\nVmRSS:\t 3000000 kB\n"
                 b"\xff\xfe undecodable \x80 bytes\n", exe=LLAMA_EXE)
    assert probe.live_server_rss_bytes(proc_root) == 3000000 * 1024


def test_undecodable_status_with_a_corrupt_vm_rss_line_yields_unknown(tmp_path):
    """Undecodable bytes inside the VmRSS line itself: unknown, never a crash."""
    proc_root = tmp_path / "proc"
    proc_root.mkdir()
    _add_process(proc_root, 4242, LLAMA_CMDLINE_8080,
                 b"Name:\tllama-server\nVmRSS:\t 30\xff0000 kB\n", exe=LLAMA_EXE)
    assert probe.live_server_rss_bytes(proc_root) is None
    meminfo = _meminfo(tmp_path / "meminfo", 1000000)
    model = tmp_path / "candidate.gguf"
    model.write_bytes(b"x" * 100)
    launcher = _RecordingLauncher()
    row = _probe(model, meminfo, proc_root, launcher)
    # The skipped row is preserved with unknown swap details; nothing launched.
    assert row["status"] == "skipped_memory"
    assert row["details"]["live_rss_bytes"] is None
    assert row["details"]["fits_if_swapped"] is None
    assert launcher.calls == []


def test_malformed_vm_rss_line_yields_unknown_rss(tmp_path):
    proc_root = tmp_path / "proc"
    proc_root.mkdir()
    _add_process(proc_root, 4242, LLAMA_CMDLINE_8080,
                 "Name:\tllama-server\nVmRSS:\tabc kB\n", exe=LLAMA_EXE)
    assert probe.live_server_rss_bytes(proc_root) is None


def test_unreadable_status_of_the_first_match_continues_the_scan(tmp_path):
    """#1176 review: an unreadable status must not end the scan for another
    matching llama-server on the same port."""
    proc_root = tmp_path / "proc"
    proc_root.mkdir()
    # Lower pid matches (exe + port) but its status file cannot be read.
    _add_process(proc_root, 100, LLAMA_CMDLINE_8080, None, exe=LLAMA_EXE)
    _add_process(proc_root, 4242, LLAMA_CMDLINE_8080, _status_with_rss(3000000),
                 exe=LLAMA_EXE)
    assert probe.live_server_rss_bytes(proc_root) == 3000000 * 1024


def test_unusable_vm_rss_of_the_first_match_continues_the_scan(tmp_path):
    """A matching process without a usable VmRSS line supplies no RSS; the
    scan continues instead of failing the whole lookup (#1176 review)."""
    proc_root = tmp_path / "proc"
    proc_root.mkdir()
    _add_process(proc_root, 100, LLAMA_CMDLINE_8080,
                 "Name:\tllama-server\nVmRSS:\tabc kB\n", exe=LLAMA_EXE)
    _add_process(proc_root, 4242, LLAMA_CMDLINE_8080, _status_with_rss(3000000),
                 exe=LLAMA_EXE)
    assert probe.live_server_rss_bytes(proc_root) == 3000000 * 1024


def test_live_server_rss_bytes_matches_the_port_eq_form(tmp_path):
    proc_root = tmp_path / "proc"
    proc_root.mkdir()
    _add_process(proc_root, 4242, b"llama-server\x00--port=8080\x00",
                 _status_with_rss(2000), exe=LLAMA_EXE)
    assert probe.live_server_rss_bytes(proc_root) == 2000 * 1024


def test_too_large_now_but_fits_after_swap(tmp_path):
    """Skipped today, measurable once it replaces the live model (#1174)."""
    proc_root = tmp_path / "proc"
    proc_root.mkdir()
    _add_process(proc_root, 4242, LLAMA_CMDLINE_8080, _status_with_rss(3000000),
                 exe=LLAMA_EXE)
    meminfo = _meminfo(tmp_path / "meminfo", 1000000)  # ~0.95 GiB available
    model = tmp_path / "candidate.gguf"
    model.write_bytes(b"x" * 100)

    launcher = _RecordingLauncher()
    row = _probe(model, meminfo, proc_root, launcher)

    assert row["status"] == "skipped_memory"
    details = row["details"]
    available = 1000000 * 1024
    rss = 3000000 * 1024
    assert details["mem_available_bytes"] == available
    assert details["live_rss_bytes"] == rss
    assert details["mem_if_swapped_bytes"] == available + rss
    # 100 bytes + 1 GiB headroom does not fit in MemAvailable alone ...
    assert details["required_bytes"] == 100 + probe.MEM_HEADROOM_BYTES
    assert available < details["required_bytes"]
    # ... but fits once the live server's RSS is counted as freed.
    assert details["required_bytes"] <= details["mem_if_swapped_bytes"]
    assert details["fits_if_swapped"] is True
    # The status stays skipped_memory and nothing was ever launched.
    assert launcher.calls == []
    assert "measurable only with a swap; owner run needed" in row["error"]


def test_larger_than_available_plus_rss_does_not_fit_even_after_swap(tmp_path):
    proc_root = tmp_path / "proc"
    proc_root.mkdir()
    _add_process(proc_root, 4242, LLAMA_CMDLINE_8080, _status_with_rss(1000),
                 exe=LLAMA_EXE)
    meminfo = _meminfo(tmp_path / "meminfo", 1000000)
    model = tmp_path / "big.gguf"
    model.write_bytes(b"x" * 100)

    launcher = _RecordingLauncher()
    row = _probe(model, meminfo, proc_root, launcher)

    assert row["status"] == "skipped_memory"
    details = row["details"]
    assert details["live_rss_bytes"] == 1000 * 1024
    assert details["mem_if_swapped_bytes"] == 1000000 * 1024 + 1000 * 1024
    assert details["required_bytes"] > details["mem_if_swapped_bytes"]
    assert details["fits_if_swapped"] is False
    assert launcher.calls == []


@pytest.mark.parametrize("case", ["no-process", "unreadable-status"])
def test_unknown_live_rss_means_unknown_swap_fit_and_no_launch(tmp_path, case):
    meminfo = _meminfo(tmp_path / "meminfo", 1000000)
    model = tmp_path / "candidate.gguf"
    model.write_bytes(b"x" * 100)

    proc_root = tmp_path / f"proc-{case}"
    proc_root.mkdir()
    if case == "no-process":
        # Only processes that are not the live server.
        _add_process(proc_root, 100, b"some-other-app\x00--port\x009090\x00",
                     _status_with_rss(5), exe="/usr/bin/some-other-app")
    else:
        # A matching cmdline and exe whose status file cannot be read.
        _add_process(proc_root, 4242, LLAMA_CMDLINE_8080, None, exe=LLAMA_EXE)

    assert probe.live_server_rss_bytes(proc_root) is None
    launcher = _RecordingLauncher()
    row = _probe(model, meminfo, proc_root, launcher)
    assert row["status"] == "skipped_memory"
    details = row["details"]
    assert details["live_rss_bytes"] is None
    assert details["mem_if_swapped_bytes"] is None
    assert details["fits_if_swapped"] is None
    assert launcher.calls == []


def test_process_on_a_different_port_is_ignored(tmp_path):
    proc_root = tmp_path / "proc"
    proc_root.mkdir()
    _add_process(proc_root, 4242,
                 b"llama-server\x00--model\x00/other.gguf\x00--port\x009090\x00",
                 _status_with_rss(3000000), exe=LLAMA_EXE)
    assert probe.live_server_rss_bytes(proc_root) is None
    assert probe.live_server_rss_bytes(proc_root, port=9090) == 3000000 * 1024

    meminfo = _meminfo(tmp_path / "meminfo", 1000000)
    model = tmp_path / "candidate.gguf"
    model.write_bytes(b"x" * 100)
    launcher = _RecordingLauncher()
    row = _probe(model, meminfo, proc_root, launcher)
    assert row["status"] == "skipped_memory"
    assert row["details"]["live_rss_bytes"] is None
    assert row["details"]["fits_if_swapped"] is None
    assert launcher.calls == []


def test_markdown_table_shows_the_fits_if_swapped_column():
    rows = [
        {"model": "yes.gguf", "status": "skipped_memory",
         "details_json": json.dumps({"model_file_bytes": 100, "fits_if_swapped": True})},
        {"model": "no.gguf", "status": "skipped_memory",
         "details_json": json.dumps({"model_file_bytes": 100, "fits_if_swapped": False})},
        {"model": "unknown.gguf", "status": "skipped_memory",
         "details_json": json.dumps({"model_file_bytes": 100, "fits_if_swapped": None})},
        {"model": "measured.gguf", "status": "speed_only", "details_json": "{}"},
    ]
    table = probe.format_markdown(rows)
    lines = table.splitlines()
    assert "fits if swapped" in lines[0]
    cells = {}
    for line in lines[2:]:
        parts = [part.strip() for part in line.split("|")]
        cells[parts[1]] = parts
    # Columns: model | size | prompt | output | draft | replay | swap | status
    assert cells["yes.gguf"][7] == "yes"
    assert cells["no.gguf"][7] == "no"
    assert cells["unknown.gguf"][7] == "unknown"
    assert cells["measured.gguf"][7] == "unknown"
    assert cells["yes.gguf"][8] == "skipped_memory"


def test_run_probe_stores_the_swap_fit_details(tmp_path):
    """End to end: run_probe passes proc_root through and persists the row."""
    from modules.local_model_bakeoff import list_bakeoffs
    from modules.run_store import init_db

    proc_root = tmp_path / "proc"
    proc_root.mkdir()
    _add_process(proc_root, 4242, LLAMA_CMDLINE_8080, _status_with_rss(3000000),
                 exe=LLAMA_EXE)
    meminfo = _meminfo(tmp_path / "meminfo", 1000000)
    conf = tmp_path / "llama.env"
    conf.write_text("CTX=4096\nTHREADS=4\n", encoding="utf-8")
    model = tmp_path / "candidate.gguf"
    model.write_bytes(b"x" * 100)
    db = str(tmp_path / "agent.db")
    init_db(db).close()

    launcher = _RecordingLauncher()
    rows = probe.run_probe(
        [model], db_path=db, conf_path=conf, meminfo_path=meminfo,
        proc_root=proc_root, server_bin="llama-server", launcher=launcher,
        bench_fn=_no_bench, port_picker=lambda: 8123, draft=DRAFT, replay=REPLAY,
        run_id="swap-run", created_at="2026-01-01T00:00:00+00:00")

    assert [row["status"] for row in rows] == ["skipped_memory"]
    assert launcher.calls == []
    stored = list_bakeoffs(10, db_path=db)
    assert len(stored) == 1
    details = stored[0]["details"]
    assert details["live_rss_bytes"] == 3000000 * 1024
    assert details["mem_if_swapped_bytes"] == 1000000 * 1024 + 3000000 * 1024
    assert details["fits_if_swapped"] is True
    table = probe.format_markdown(rows)
    assert "fits if swapped" in table.splitlines()[0]
    assert "| yes |" in table


def _run_probe_kwargs(tmp_path: Path, proc_root: Path, meminfo: Path,
                      launcher: _RecordingLauncher, run_id: str) -> dict:
    from modules.run_store import init_db

    conf = tmp_path / "llama.env"
    conf.write_text("CTX=4096\nTHREADS=4\n", encoding="utf-8")
    db = str(tmp_path / "agent.db")
    init_db(db).close()
    return dict(db_path=db, conf_path=conf, meminfo_path=meminfo,
                proc_root=proc_root, server_bin="llama-server", launcher=launcher,
                bench_fn=_no_bench, port_picker=lambda: 8123, draft=DRAFT,
                replay=REPLAY, run_id=run_id, created_at="2026-01-01T00:00:00+00:00")


def test_undecodable_status_does_not_abort_the_run_or_suppress_later_probes(tmp_path):
    """#1174 review: invalid UTF-8 previously aborted run_probe with error rows."""
    from modules.local_model_bakeoff import list_bakeoffs

    proc_root = tmp_path / "proc"
    proc_root.mkdir()
    _add_process(proc_root, 4242, LLAMA_CMDLINE_8080,
                 b"Name:\tllama-server\nVmRSS:\t 3000000 kB\n\xff\xfe bad \x80\n",
                 exe=LLAMA_EXE)
    meminfo = _meminfo(tmp_path / "meminfo", 1000000)
    models = []
    for name in ("a.gguf", "b.gguf"):
        model = tmp_path / name
        model.write_bytes(b"x" * 100)
        models.append(model)
    launcher = _RecordingLauncher()
    kwargs = _run_probe_kwargs(tmp_path, proc_root, meminfo, launcher, "utf8-run")

    rows = probe.run_probe(models, **kwargs)

    # Both models were probed: no error row, no abort, nothing launched.
    assert [row["status"] for row in rows] == ["skipped_memory", "skipped_memory"]
    assert launcher.calls == []
    for row in rows:
        details = probe._row_details(row)
        assert details["live_rss_bytes"] == 3000000 * 1024
        assert details["fits_if_swapped"] is True
    stored = list_bakeoffs(10, db_path=kwargs["db_path"])
    assert [row["status"] for row in stored] == ["skipped_memory", "skipped_memory"]


def test_crashing_rss_read_keeps_the_skipped_row_and_the_run_goes_on(tmp_path, monkeypatch):
    """The swap-fit read is auxiliary: a crash means unknown, never an abort."""
    def _boom(*args, **kwargs):
        raise RuntimeError("unexpected proc failure")

    monkeypatch.setattr(probe, "live_server_rss_bytes", _boom)
    proc_root = tmp_path / "proc"
    proc_root.mkdir()
    meminfo = _meminfo(tmp_path / "meminfo", 1000000)
    models = []
    for name in ("a.gguf", "b.gguf"):
        model = tmp_path / name
        model.write_bytes(b"x" * 100)
        models.append(model)
    launcher = _RecordingLauncher()
    kwargs = _run_probe_kwargs(tmp_path, proc_root, meminfo, launcher, "crash-run")

    rows = probe.run_probe(models, **kwargs)

    assert [row["status"] for row in rows] == ["skipped_memory", "skipped_memory"]
    assert launcher.calls == []
    for row in rows:
        details = probe._row_details(row)
        assert details["live_rss_bytes"] is None
        assert details["mem_if_swapped_bytes"] is None
        assert details["fits_if_swapped"] is None


def test_interrupt_during_the_rss_read_propagates_without_launching(tmp_path, monkeypatch):
    """An interrupt is not swallowed by the auxiliary-read guard."""
    def _interrupt(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(probe, "live_server_rss_bytes", _interrupt)
    meminfo = _meminfo(tmp_path / "meminfo", 1000000)
    model = tmp_path / "candidate.gguf"
    model.write_bytes(b"x" * 100)
    launcher = _RecordingLauncher()
    with pytest.raises(KeyboardInterrupt):
        _probe(model, meminfo, tmp_path / "proc", launcher)
    assert launcher.calls == []


def test_running_twice_writes_the_same_swap_verdict_twice_without_launching(tmp_path):
    """The swap-fit read is pure: a rerun changes nothing and starts nothing."""
    from modules.local_model_bakeoff import list_bakeoffs

    proc_root = tmp_path / "proc"
    proc_root.mkdir()
    _add_process(proc_root, 4242, LLAMA_CMDLINE_8080, _status_with_rss(3000000),
                 exe=LLAMA_EXE)
    meminfo = _meminfo(tmp_path / "meminfo", 1000000)
    model = tmp_path / "candidate.gguf"
    model.write_bytes(b"x" * 100)
    launcher = _RecordingLauncher()

    first = probe.run_probe([model], **_run_probe_kwargs(
        tmp_path, proc_root, meminfo, launcher, "run-1"))
    second = probe.run_probe([model], **_run_probe_kwargs(
        tmp_path, proc_root, meminfo, launcher, "run-2"))

    assert launcher.calls == []
    for rows in (first, second):
        assert [row["status"] for row in rows] == ["skipped_memory"]
        details = probe._row_details(rows[0])
        assert details["live_rss_bytes"] == 3000000 * 1024
        assert details["fits_if_swapped"] is True
    assert probe._row_details(first[0]) == probe._row_details(second[0])
    stored = list_bakeoffs(10, db_path=str(tmp_path / "agent.db"))
    assert len(stored) == 2
    assert {row["run_id"] for row in stored} == {"run-1", "run-2"}


def test_swap_fit_note_names_only_the_yes_candidates():
    rows = [
        {"model": "a.gguf", "details_json": json.dumps({"fits_if_swapped": True})},
        {"model": "b.gguf", "details_json": json.dumps({"fits_if_swapped": False})},
        {"model": "c.gguf", "details_json": json.dumps({"fits_if_swapped": None})},
        {"model": "d.gguf", "details_json": None},
    ]
    note = probe.swap_fit_note(rows)
    assert "measurable only with a swap; owner run needed" in note
    assert "a.gguf" in note
    assert "b.gguf" not in note
    assert "c.gguf" not in note
    assert "d.gguf" not in note
    # No yes candidate: no addendum at all.
    assert probe.swap_fit_note(rows[1:]) == ""


def test_main_comment_includes_the_swap_fit_note(tmp_path, monkeypatch):
    rows = [
        {"model": "a.gguf", "status": "skipped_memory",
         "details_json": json.dumps({"fits_if_swapped": True})},
    ]
    monkeypatch.setattr(probe, "run_probe", lambda *args, **kwargs: rows)
    posted: dict = {}
    monkeypatch.setattr(probe, "post_comment",
                        lambda number, body, **kwargs: posted.update(number=number,
                                                                     body=body))
    model_dir = tmp_path / "models"
    model_dir.mkdir()
    (model_dir / "a.gguf").write_bytes(b"a")

    rc = probe.main(["--model-dir", str(model_dir),
                     "--db-path", str(tmp_path / "agent.db"),
                     "--comment", "1174"])

    assert rc == 0
    assert posted["number"] == 1174
    assert "fits if swapped" in posted["body"]
    assert "measurable only with a swap; owner run needed" in posted["body"]
    assert "a.gguf" in posted["body"]
