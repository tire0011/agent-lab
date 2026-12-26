from __future__ import annotations

import json
import logging
import os
import re
import sqlite3
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from modules.git_worktree_health import fetch_with_heal
from modules.redaction import redact_credentials
from modules.run_store import DEFAULT_DB_PATH, _connect
from modules.work_directives import WorkDirectives, parse_work_directives

logger = logging.getLogger(__name__)

_DEFAULT_API_BASE = "https://api.github.com"
_DEFAULT_TARGET_BRANCH = "main"
# Per-worktree ref: the commit a coding agent started on.
WORKTREE_START_REF = "refs/worktree/nexus-start"
_MAX_ISSUE_BODY_CHARS = 16_000
_DEFAULT_CI_WORKFLOW = "tests.yml"
_DEFAULT_CI_START_TIMEOUT_SECONDS = 90.0
_DEFAULT_CI_COMPLETION_TIMEOUT_SECONDS = 1500.0
_DEFAULT_CI_POLL_INTERVAL_SECONDS = 10.0
NEED_TITLE_PREFIX = "Nexus needs: "
NEED_ISSUES_PER_DAY = 3
_MAX_COMMIT_TITLE_CHARS = 72
_MAX_CI_FAILURE_DETAIL_CHARS = 8000
_MAX_CI_FAILURE_TAIL_LINES = 80
_MAX_CI_FAILED_TEST_LINES = 30
_MAX_CI_FAILURE_LINE_CHARS = 200
_CI_FAILED_CONCLUSIONS = ("failure", "timed_out")
_CI_JOB_LOG_PATH_RE = re.compile(r"/actions/jobs/\d+/logs$")
# Every line of a job log starts with its own timestamp. Dropping it keeps the
# detail readable and keeps two identical failures from fingerprinting apart.
_CI_LOG_PREFIX_RE = re.compile(r"^\ufeff?(?:\d{4}-\d{2}-\d{2}T[\d:.]+Z ?)?")
_CI_LOG_COLOR_RE = re.compile(r"\x1b\[[0-9;]*m")
# CI runs pytest (scripts/run_tests_ci.py), the local fallback runs unittest.
# Each form is anchored to the shape of a test id, so that a line such as pip's
# "ERROR: Could not find a version" or a log record is not taken for a test.
_CI_FAILED_TEST_RE = re.compile(
    r"^(?:"
    r"(?:FAIL|ERROR): (?P<unittest>\S+(?: \([\w.]+\))?)"
    r"|(?:FAILED|ERROR) (?P<pytest>\S+\.py(?:::.+?)?)(?: - .*)?"
    r"|_+ ERROR (?:collecting|at \w+ of) (?P<section>\S+) _+"
    r")$"
)

# The opening sentence of every lifecycle-readiness refusal. Exported so a
# consumer that has only a *persisted* refusal text - written before the
# blocker was recorded in a machine-readable column (#171) - can still
# recognize it as this one condition instead of guessing at keywords. It
# survives redaction (it names no secret and no path), unlike the
# "Configure GITHUB_TOKEN/..." sentence that follows it.
LIFECYCLE_READINESS_MESSAGE = (
    "GitHub lifecycle is required for Nexus implementation work."
)

# Issue #43: the meaningful lifecycle points reported on the tracking Issue.
# Each is posted at most once per experiment, so polling, restarts and
# repeated finishes of an unchanged state never add a second comment.
_PROGRESS_MESSAGES = {
    "started": "started: analyzing the requested change.",
    "implementing": "implementing on its experiment branch.",
    "verifying": "verifying the change (tests and quality gate).",
    "verification_passed": "verification passed.",
    "needs_review": "requires review.",
    "completed": "completed.",
    "failed": "failed.",
}
_MAX_PROGRESS_DETAIL_CHARS = 500


def _utcnow_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _slug(text: str, *, max_len: int = 48) -> str:
    value = re.sub(r"[^a-z0-9]+", "-", (text or "").lower()).strip("-")
    value = value[:max_len].rstrip("-")
    return value or "work"


def _normalise_title(text: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9]+", " ", (text or "").lower()).split())


def _issue_commit_title(issue_title: str, issue_number: int, *, max_len: int = _MAX_COMMIT_TITLE_CHARS) -> str:
    """Return ``<issue title> (#N)`` without a ``WIP:`` prefix, at most ``max_len`` chars (#423).

    The planner reads main's ``git log`` to see which issues already landed;
    a squash title naming only the experiment id cannot be linked back.
    """
    suffix = f" (#{issue_number})"
    title = " ".join((issue_title or "").split())
    while re.match(r"(?i)^wip:\s*", title):
        title = re.sub(r"(?i)^wip:\s*", "", title, count=1)
    title = title or f"Issue {issue_number}"
    room = max(max_len - len(suffix), 1)
    if len(title) > room:
        title = title[:room].rstrip()
    return title + suffix


def _failing_test_line(line: str) -> str | None:
    match = _CI_FAILED_TEST_RE.match(line.strip())
    if match is None:
        return None
    return match.group("unittest") or match.group("pytest") or match.group("section")


def failing_test_names(text: str | None, *, limit: int | None = None) -> list[str]:
    """The distinct failing tests named in CI output, in the order they appear."""
    names: list[str] = []
    for line in (text or "").splitlines():
        name = _failing_test_line(line)
        if name and name not in names:
            names.append(name)
    return names[:limit]


def _ci_failure_detail_text(job: str, step: str | None, log: str) -> str:
    """Job, step, failing tests and log tail, redacted and within the cap.

    Redaction runs over the whole log first: a cut made earlier could split a
    secret into a piece the patterns no longer recognize.
    """
    lines = [
        _CI_LOG_COLOR_RE.sub("", _CI_LOG_PREFIX_RE.sub("", line))
        for line in redact_credentials(log).splitlines()
    ]
    head = [f"Failed job: {redact_credentials(job)[:_MAX_CI_FAILURE_LINE_CHARS]}"]
    if step:
        head.append(f"Failed step: {redact_credentials(step)[:_MAX_CI_FAILURE_LINE_CHARS]}")
    failed = list(dict.fromkeys(line.strip() for line in lines if _failing_test_line(line)))
    if failed:
        head.append("Failing tests:")
        head.extend(
            line[:_MAX_CI_FAILURE_LINE_CHARS] for line in failed[:_MAX_CI_FAILED_TEST_LINES]
        )
    head.append("Log tail:\n")
    prefix = "\n".join(head)

    # What follows the failed step's closing error is post-job cleanup.
    errors = [index for index, line in enumerate(lines) if line.startswith("##[error]")]
    if errors:
        lines = lines[: errors[-1] + 1]
    tail = "\n".join(lines[-_MAX_CI_FAILURE_TAIL_LINES:])
    room = _MAX_CI_FAILURE_DETAIL_CHARS - len(prefix)
    return prefix + tail[-room:]


def _experiment_trailer(experiment_id: str | None) -> str:
    return f"Nexus-Experiment: {experiment_id}" if experiment_id else ""


def _infer_repository(repo_root: str) -> str | None:
    try:
        proc = subprocess.run(
            ["git", "remote", "get-url", "origin"],
            cwd=repo_root,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    remote = proc.stdout.strip()
    patterns = (
        r"github\.com[:/](?P<repo>[^/\s]+/[^/\s]+?)(?:\.git)?$",
        r"api\.github\.com/repos/(?P<repo>[^/\s]+/[^/\s]+)$",
    )
    for pattern in patterns:
        match = re.search(pattern, remote)
        if match:
            return match.group("repo").removesuffix(".git")
    return None


@dataclass(slots=True)
class GitHubWorkRef:
    issue_number: int
    issue_title: str
    branch_name: str
    source_type: str | None = None
    source_id: str | None = None
    experiment_id: str | None = None
    pr_number: int | None = None
    checkpoint_sha: str | None = None


@dataclass(frozen=True, slots=True)
class GitHubCIVerification:
    status: str
    commit_sha: str
    conclusion: str | None = None
    run_id: int | None = None
    url: str | None = None
    reason: str | None = None
    failure_detail: str | None = None


class _CrossHostRedirectDropsToken(urllib.request.HTTPRedirectHandler):
    """Keep the token on GitHub: a job log redirects to third-party storage."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        redirected = super().redirect_request(req, fp, code, msg, headers, newurl)
        if (
            redirected is not None
            and urllib.parse.urlsplit(newurl).hostname
            != urllib.parse.urlsplit(req.full_url).hostname
        ):
            redirected.remove_header("Authorization")
        return redirected


_GITHUB_OPENER = urllib.request.build_opener(_CrossHostRedirectDropsToken)


class GitHubWorkTrackingError(RuntimeError):
    pass


def unknown_branch_drift(reason: str = "unknown") -> dict[str, Any]:
    """Stable, non-throwing shape for drift that could not be established."""
    return {
        "status": "unknown",
        "commits_behind": "unknown",
        "files_changed_on_branch": "unknown",
        "files_changed_on_main_since_base": "unknown",
        "overlap_files": "unknown",
        "reason": reason,
    }


class MergeForbiddenError(GitHubWorkTrackingError):
    """The originating task forbids this merge; the pull request stays open."""


Transport = Callable[[str, str, dict[str, Any] | None], Any]


class GitHubWorkTrackingService:
    """Durable GitHub lifecycle identity for Nexus implementation work."""

    def __init__(
        self,
        *,
        db_path: str = DEFAULT_DB_PATH,
        repo_root: str = "/agent",
        repository: str | None = None,
        token: str | None = None,
        api_base: str = _DEFAULT_API_BASE,
        target_branch: str = _DEFAULT_TARGET_BRANCH,
        transport: Transport | None = None,
    ) -> None:
        self.db_path = db_path
        self.repo_root = str(Path(repo_root))
        self.repository = (
            repository
            or os.environ.get("GITHUB_REPOSITORY")
            or _infer_repository(self.repo_root)
        )
        self.token = token or os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
        self.api_base = api_base.rstrip("/")
        self.target_branch = target_branch
        self._transport = transport
        # 2026-12-10: one connection was shared by the adoption threads without
        # a lock; concurrent CI-evidence lookups failed with "bad parameter or
        # other API misuse" (flaky CI on main, #966/#731 tests). Each thread now
        # gets its own connection to the same database; ":memory:" keeps one.
        self._db_path = db_path
        # A thread's connection lives in thread-local storage only, so it is
        # released (and closed) when its thread ends.
        self._local = threading.local()
        self._shared: sqlite3.Connection | None = None
        if db_path == ":memory:":
            self._shared = self._open_connection()
        self._ensure_schema()

    @property
    def configured(self) -> bool:
        return bool(self.repository and (self.token or self._transport))

    def readiness_error(self) -> str | None:
        missing: list[str] = []
        if not self.repository:
            missing.append("GITHUB_REPOSITORY")
        if not (self.token or self._transport):
            missing.append("GITHUB_TOKEN/GH_TOKEN")
        if not missing:
            return None
        return (
            f"{LIFECYCLE_READINESS_MESSAGE} "
            f"Configure {', '.join(missing)} before starting or resuming implementation."
        )

    def require_lifecycle_ready(self) -> None:
        message = self.readiness_error()
        if message:
            raise GitHubWorkTrackingError(message)

    def get_issue(self, issue_number: int) -> dict[str, Any]:
        """Fetch one Issue without mutating GitHub or exposing credentials."""
        if isinstance(issue_number, bool) or not isinstance(issue_number, int) or issue_number < 1:
            raise ValueError("issue_number must be a positive integer")
        self.require_lifecycle_ready()
        issue = self._request(
            "GET",
            f"/repos/{self.repository}/issues/{issue_number}",
        )
        if not isinstance(issue, dict):
            raise GitHubWorkTrackingError("GitHub returned an invalid Issue response")
        if "pull_request" in issue:
            raise GitHubWorkTrackingError(
                f"GitHub #{issue_number} is a pull request, not an Issue"
            )

        body = str(issue.get("body") or "")
        labels = issue.get("labels") if isinstance(issue.get("labels"), list) else []
        assignees = issue.get("assignees") if isinstance(issue.get("assignees"), list) else []
        user = issue.get("user") if isinstance(issue.get("user"), dict) else {}
        return {
            "number": int(issue.get("number") or issue_number),
            "title": str(issue.get("title") or ""),
            "body": body[:_MAX_ISSUE_BODY_CHARS],
            "body_truncated": len(body) > _MAX_ISSUE_BODY_CHARS,
            "state": str(issue.get("state") or ""),
            "url": str(issue.get("html_url") or issue.get("url") or ""),
            "author": str(user.get("login") or ""),
            "labels": [
                str(label.get("name") if isinstance(label, dict) else label)
                for label in labels[:20]
            ],
            "assignees": [
                str(assignee.get("login") if isinstance(assignee, dict) else assignee)
                for assignee in assignees[:20]
            ],
            "created_at": str(issue.get("created_at") or ""),
            "updated_at": str(issue.get("updated_at") or ""),
        }

    def _open_connection(self) -> sqlite3.Connection:
        conn = _connect(self._db_path)
        conn.row_factory = sqlite3.Row
        return conn

    @property
    def _conn(self) -> sqlite3.Connection:
        if self._shared is not None:
            return self._shared
        conn = getattr(self._local, "conn", None)
        if conn is None:
            conn = self._open_connection()
            self._local.conn = conn
        return conn

    @_conn.setter
    def _conn(self, conn: sqlite3.Connection) -> None:
        # Tests swap in their own connection; it then serves every thread.
        self._shared = conn

    def close(self) -> None:
        for conn in (self._shared, getattr(self._local, "conn", None)):
            if conn is not None:
                try:
                    conn.close()
                except sqlite3.Error:
                    pass
        self._local.conn = None

    def _ensure_schema(self) -> None:
        with self._conn:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS github_work_links (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    source_type TEXT,
                    source_id TEXT,
                    experiment_id TEXT UNIQUE,
                    issue_number INTEGER NOT NULL,
                    issue_title TEXT NOT NULL,
                    branch_name TEXT NOT NULL,
                    pr_number INTEGER,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            self._conn.execute(
                """
                CREATE UNIQUE INDEX IF NOT EXISTS idx_github_work_source
                ON github_work_links(source_type, source_id)
                WHERE source_id IS NOT NULL
                """
            )
            self._conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_github_work_issue
                ON github_work_links(issue_number)
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS github_experiment_links (
                    experiment_id TEXT PRIMARY KEY,
                    issue_number INTEGER NOT NULL,
                    issue_title TEXT NOT NULL,
                    branch_name TEXT NOT NULL,
                    pr_number INTEGER,
                    checkpoint_sha TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            columns = {
                str(row["name"])
                for row in self._conn.execute("PRAGMA table_info(github_experiment_links)")
            }
            if "checkpoint_sha" not in columns:
                self._conn.execute(
                    "ALTER TABLE github_experiment_links ADD COLUMN checkpoint_sha TEXT"
                )
            # Durable record of authoritative CI verdicts (Issue #138).
            # Once Nexus has accepted a completed GitHub Actions conclusion
            # for an exact commit, that is a lifecycle fact. Re-deriving it
            # needs live credentials, so a restart into a context without a
            # token made already-accepted evidence disappear and blocked
            # the #136 retry. Keyed by commit SHA because that is what the
            # evidence is *about*; a verdict is never reused for any other
            # commit. No token or secret is stored here.
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS github_ci_verifications (
                    commit_sha TEXT PRIMARY KEY,
                    experiment_id TEXT,
                    status TEXT NOT NULL,
                    conclusion TEXT,
                    run_id INTEGER,
                    url TEXT,
                    workflow TEXT,
                    provider TEXT NOT NULL DEFAULT 'github_actions',
                    base_sha TEXT,
                    observed_at TEXT NOT NULL
                )
                """
            )
            self._conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_github_ci_verifications_experiment
                ON github_ci_verifications(experiment_id, observed_at)
                """
            )
            ci_columns = {
                str(row["name"])
                for row in self._conn.execute("PRAGMA table_info(github_ci_verifications)")
            }
            if "base_sha" not in ci_columns:
                self._conn.execute(
                    "ALTER TABLE github_ci_verifications ADD COLUMN base_sha TEXT"
                )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS github_issue_progress (
                    experiment_id TEXT NOT NULL,
                    state TEXT NOT NULL,
                    issue_number INTEGER NOT NULL,
                    posted_at TEXT NOT NULL,
                    PRIMARY KEY (experiment_id, state)
                )
                """
            )

    def ensure_for_source(
        self,
        source,
        *,
        planner: Callable[[str], dict[str, str] | None] | None = None,
        create_branch: bool = True,
    ) -> GitHubWorkRef:
        """Find or open the Issue (and branch) that tracks *source*.

        *planner* (#655) is consulted only where a new placeholder Issue would
        otherwise be opened: a task that names its Issue (``solve github issue
        #N``) or forbids a new one never reaches it. When it returns a draft
        (``{"title", "body"}``) that Issue is opened instead of the
        ``Mailbox task <id>`` placeholder; ``None`` or an error keeps the
        placeholder. ``create_branch=False`` records the Issue for machine work
        that needs no branch.
        """
        self.require_lifecycle_ready()

        source_type = str(getattr(source, "source_type", "task") or "task")
        source_id_raw = getattr(source, "source_id", None)
        source_id = str(source_id_raw) if source_id_raw is not None else None
        title = (getattr(source, "title", None) or "").strip()
        content = (getattr(source, "content", None) or "").strip()

        # The body is the goal; put it first so its standard ``GitHub Issue
        # #N:`` heading remains the first non-empty line even when the source
        # has a generic title such as "Nexus controller task".
        directives = parse_work_directives(f"{content}\n{title}")

        persisted = self._find_by_source(source_type, source_id) if source_id else None
        if persisted is not None:
            # A link from an earlier run is no licence to re-create a branch
            # that has since been deleted: the task's own constraint decides.
            if create_branch:
                self._require_reusable_branch(persisted.branch_name, directives)
                self._ensure_branch(persisted.branch_name)
            return persisted

        issue: dict[str, Any]
        if source_type in {"issue", "github_issue"} and source_id and source_id.isdigit():
            issue = self._reuse_issue(int(source_id))
        elif directives.issue_number is not None:
            # Issue #184: the task names the Issue to work on, so that Issue
            # *is* the work-tracking record. Opening a second one here is how
            # #181 was created alongside #180.
            if directives.header_issue_number == directives.issue_number:
                logger.info(
                    "reusing GitHub issue #%s from goal header",
                    directives.issue_number,
                )
            issue = self._reuse_requested_issue(directives.issue_number)
        elif directives.forbid_new_issue:
            # Explicitly told not to create one, and no single Issue to reuse:
            # stop and say so instead of silently creating a replacement.
            raise GitHubWorkTrackingError(self._unusable_reuse_message(directives))
        else:
            draft = self._planned_issue(planner, content or title)
            if draft is not None:
                issue_title = self._issue_title(draft["title"], "")
                issue = self._find_exact_open_issue(issue_title) or self._create_planned_issue(
                    issue_title, draft["body"], content, source_type, source_id
                )
            else:
                issue_title = self._issue_title(title, content)
                issue = self._find_exact_open_issue(issue_title) or self._create_issue(issue_title, content)

        issue_number = int(issue["number"])
        issue_title = str(issue.get("title") or f"Issue {issue_number}")
        branch_name = directives.branch_name or f"nexus/{issue_number}-{_slug(issue_title)}"
        # Checked before the link is persisted, so a refused task leaves no
        # record pointing at a branch it was never allowed to create.
        if create_branch:
            self._require_reusable_branch(branch_name, directives)
        ref = GitHubWorkRef(
            issue_number=issue_number,
            issue_title=issue_title,
            branch_name=branch_name,
            source_type=source_type,
            source_id=source_id,
        )
        self._persist_source(ref)
        if create_branch:
            self._ensure_branch(branch_name)
        return ref

    @staticmethod
    def _planned_issue(
        planner: Callable[[str], dict[str, str] | None] | None, task_text: str
    ) -> dict[str, str] | None:
        """The planner's draft, or ``None`` so the placeholder stays (#655)."""
        if planner is None or not task_text:
            return None
        try:
            draft = planner(task_text)
        except Exception:
            logger.warning("task issue planner failed; using the placeholder issue", exc_info=True)
            return None
        if not isinstance(draft, dict):
            return None
        title, body = draft.get("title"), draft.get("body")
        if not isinstance(title, str) or not title.strip() or not isinstance(body, str) or not body.strip():
            return None
        return {"title": title.strip(), "body": body.strip()}

    def _create_planned_issue(
        self,
        title: str,
        body: str,
        content: str,
        source_type: str,
        source_id: str | None,
    ) -> dict[str, Any]:
        origin = f"{source_type} {source_id}" if source_id else source_type
        full_body = (
            f"{body[:24000]}\n\n"
            "---\n"
            f"Planned by Nexus from {origin} before implementation.\n\n"
            "## Nexus task\n\n"
            f"{content[:6000]}"
        )
        return self._request(
            "POST",
            f"/repos/{self.repository}/issues",
            {"title": title, "body": full_body},
        )

    def _require_reusable_branch(self, branch_name: str, directives: WorkDirectives) -> None:
        """Refuse to *create* a branch the task said to reuse or not to add.

        Issue #184: honouring "use branch X" by creating X when it is missing
        is the same silent substitution as opening a duplicate Issue - the
        task ends up on a branch nobody asked for. Branch reuse fails closed.
        """
        if directives.branch_name is None and not directives.forbid_new_branch:
            return
        if self._branch_exists(branch_name):
            return
        if directives.branch_name is not None:
            raise GitHubWorkTrackingError(
                f"task requires reusing branch {branch_name!r}, but it does not "
                f"exist in {self.repository}; push that branch or drop the reuse "
                "instruction"
            )
        raise GitHubWorkTrackingError(
            "task forbids creating a new branch but names none to reuse, and "
            f"{branch_name!r} does not exist; name the existing branch to reuse"
        )

    def _branch_exists(self, branch_name: str) -> bool:
        quoted = urllib.parse.quote(branch_name, safe="")
        try:
            self._request("GET", f"/repos/{self.repository}/git/ref/heads/{quoted}")
        except GitHubWorkTrackingError as exc:
            if "HTTP 404" in str(exc):
                return False
            raise
        return True

    def _reuse_issue(self, issue_number: int) -> dict[str, Any]:
        """Adopt an existing Issue as the work record, reopening it if closed."""
        issue = self._request("GET", f"/repos/{self.repository}/issues/{issue_number}")
        if not isinstance(issue, dict) or not issue.get("number"):
            raise GitHubWorkTrackingError(
                f"GitHub #{issue_number} did not return a usable Issue"
            )
        if "pull_request" in issue:
            raise GitHubWorkTrackingError(
                f"GitHub #{issue_number} is a pull request, not an Issue"
            )
        if str(issue.get("state") or "").lower() == "closed":
            issue = self._request(
                "PATCH",
                f"/repos/{self.repository}/issues/{issue_number}",
                {"state": "open"},
            )
        return issue

    def _reuse_requested_issue(self, issue_number: int) -> dict[str, Any]:
        try:
            return self._reuse_issue(issue_number)
        except GitHubWorkTrackingError as exc:
            raise GitHubWorkTrackingError(
                f"task requires reusing GitHub issue #{issue_number}, but it cannot "
                f"be used: {exc}"
            ) from exc

    @staticmethod
    def _unusable_reuse_message(directives: WorkDirectives) -> str:
        mentioned = directives.mentioned_issue_numbers
        if len(mentioned) > 1:
            candidates = ", ".join(f"#{number}" for number in mentioned)
            return (
                "task forbids creating a new tracking issue but names more than one "
                f"candidate ({candidates}); name the single issue to reuse"
            )
        return (
            "task forbids creating a new tracking issue but names no issue to reuse; "
            "reference the existing issue (for example 'implement issue #180')"
        )

    def bind_experiment(self, ref: GitHubWorkRef, experiment_id: str) -> GitHubWorkRef:
        if not experiment_id:
            raise ValueError("experiment_id must not be empty")
        bound = GitHubWorkRef(
            issue_number=ref.issue_number,
            issue_title=ref.issue_title,
            branch_name=ref.branch_name,
            source_type=ref.source_type,
            source_id=ref.source_id,
            experiment_id=experiment_id,
            pr_number=ref.pr_number,
            checkpoint_sha=ref.checkpoint_sha,
        )
        if bound.source_id is not None:
            self._persist_source(bound)
        self._persist_experiment(bound)
        return bound

    def for_experiment(self, experiment_id: str) -> GitHubWorkRef | None:
        row = self._conn.execute(
            "SELECT * FROM github_experiment_links WHERE experiment_id = ? LIMIT 1",
            (experiment_id,),
        ).fetchone()
        if row is not None:
            return GitHubWorkRef(
                issue_number=int(row["issue_number"]),
                issue_title=str(row["issue_title"]),
                branch_name=str(row["branch_name"]),
                experiment_id=str(row["experiment_id"]),
                pr_number=int(row["pr_number"]) if row["pr_number"] is not None else None,
                checkpoint_sha=str(row["checkpoint_sha"]) if row["checkpoint_sha"] else None,
            )
        legacy = self._conn.execute(
            "SELECT * FROM github_work_links WHERE experiment_id = ? LIMIT 1",
            (experiment_id,),
        ).fetchone()
        return self._source_row_to_ref(legacy) if legacy is not None else None

    def branch_drift(
        self, experiment_id: str, worktree_path: str | None = None
    ) -> dict[str, Any]:
        """Compare an experiment branch with freshly fetched main.

        This diagnostic deliberately fails closed.  Any failed/timed-out git
        operation makes the whole answer unknown, rather than mixing stale
        refs or incomplete file inventories into an apparently valid result.
        """
        ref = self.for_experiment(experiment_id)
        if ref is None:
            return unknown_branch_drift("experiment branch link is missing")
        branch_ref = f"refs/heads/{ref.branch_name}"
        try:
            self._git(["show-ref", "--verify", "--quiet", branch_ref], cwd=self.repo_root)
            if worktree_path:
                worktree = Path(worktree_path)
                if not worktree.is_dir():
                    return unknown_branch_drift("experiment worktree is missing")
                actual = self._git(
                    ["symbolic-ref", "--quiet", "HEAD"], cwd=str(worktree)
                ).stdout.strip()
                common = self._git(
                    ["rev-parse", "--path-format=absolute", "--git-common-dir"],
                    cwd=str(worktree),
                ).stdout.strip()
                expected_common = self._git(
                    ["rev-parse", "--path-format=absolute", "--git-common-dir"],
                    cwd=self.repo_root,
                ).stdout.strip()
                if actual != branch_ref or Path(common).resolve() != Path(expected_common).resolve():
                    return unknown_branch_drift(
                        "experiment worktree does not belong to the experiment branch"
                    )

            # An explicit destination is essential: restricted fetch refspecs
            # otherwise update FETCH_HEAD but leave origin/main stale (#623).
            self._git_fetch(
                [
                    "fetch", "--no-tags", "origin",
                    f"refs/heads/{self.target_branch}:refs/remotes/origin/{self.target_branch}",
                ],
                cwd=self.repo_root,
            )
            main_ref = f"refs/remotes/origin/{self.target_branch}"
            base = self._git(["merge-base", branch_ref, main_ref], cwd=self.repo_root).stdout.strip()
            behind_text = self._git(
                ["rev-list", "--count", f"{branch_ref}..{main_ref}"], cwd=self.repo_root
            ).stdout.strip()

            def inventory(cwd: str, *revisions: str) -> set[str]:
                output = self._git(
                    ["diff", "--no-renames", "--name-only", "-z", *revisions], cwd=cwd
                ).stdout
                return {path for path in output.split("\0") if path}

            branch_files = inventory(self.repo_root, f"{base}..{branch_ref}")
            if worktree_path:
                branch_files.update(inventory(worktree_path, "HEAD"))
            main_files = inventory(self.repo_root, f"{base}..{main_ref}")
            return {
                "status": "ok",
                "commits_behind": int(behind_text),
                "files_changed_on_branch": sorted(branch_files),
                "files_changed_on_main_since_base": sorted(main_files),
                "overlap_files": sorted(branch_files & main_files),
            }
        except (OSError, ValueError, subprocess.SubprocessError, GitHubWorkTrackingError) as exc:
            return unknown_branch_drift(str(exc)[:300] or "git drift check failed")

    def ensure_for_experiment(self, experiment_id: str) -> GitHubWorkRef:
        self.require_lifecycle_ready()
        ref = self.for_experiment(experiment_id)
        if ref is None:
            raise GitHubWorkTrackingError(
                f"experiment {experiment_id} has no persisted GitHub Issue/branch link"
            )
        self._ensure_branch(ref.branch_name)
        return ref

    def recover_experiment(self, experiment) -> GitHubWorkRef:
        """Bind a legacy experiment without allocating a new worktree."""
        self.require_lifecycle_ready()
        existing = self.for_experiment(str(experiment.id))
        if existing is not None:
            self._ensure_branch(existing.branch_name)
            return existing
        source = type(
            "RecoveredExperimentSource",
            (),
            {
                "source_type": "experiment_recovery",
                "source_id": str(experiment.id),
                "title": f"Recover Nexus experiment {str(experiment.id)[:8]}",
                "content": str(experiment.goal),
            },
        )()
        return self.bind_experiment(self.ensure_for_source(source), str(experiment.id))

    def ensure_pull_request(
        self,
        ref: GitHubWorkRef,
        *,
        title: str,
        body: str,
        draft: bool = False,
    ) -> GitHubWorkRef:
        self.require_lifecycle_ready()
        owner = self.repository.split("/", 1)[0]
        query = urllib.parse.urlencode(
            {
                "state": "open",
                "head": f"{owner}:{ref.branch_name}",
                "base": self.target_branch,
                "per_page": 10,
            }
        )
        pulls = self._request("GET", f"/repos/{self.repository}/pulls?{query}")
        pr = pulls[0] if isinstance(pulls, list) and pulls else None
        if pr is None:
            pr = self._request(
                "POST",
                f"/repos/{self.repository}/pulls",
                {
                    "title": title[:240],
                    "head": ref.branch_name,
                    "base": self.target_branch,
                    "body": body[:64000],
                    "draft": bool(draft),
                },
            )
        ref.pr_number = int(pr["number"])
        if ref.source_id is not None:
            self._persist_source(ref)
        if ref.experiment_id:
            self._persist_experiment(ref)
        return ref

    def _return_to_start(self, worktree_path: str) -> None:
        """Undo a coding agent's ``git reset main``; the files stay as they are.

        A retry starts on the Issue branch. With HEAD moved back, the earlier
        attempt on that branch looks like a foreign change to the same files,
        and the finished work was rejected (#1272, twice on 2026-12-25).
        """
        def git(*args: str) -> subprocess.CompletedProcess[str]:
            return self._git(list(args), cwd=worktree_path, check=False)

        start = git("rev-parse", "--verify", "--quiet", WORKTREE_START_REF).stdout.strip()
        if not start:
            return
        # When main was merged in first, the Issue branch is the first parent; a
        # resumed run (staged on that commit) keeps its HEAD and its index.
        merged = git("rev-parse", "--verify", "--quiet", f"{start}^2").returncode == 0
        branch = f"{start}^1" if merged else start
        if git("merge-base", "--is-ancestor", branch, "HEAD").returncode == 1:
            self._git(["reset", "--quiet", "--mixed", start], cwd=worktree_path)

    def checkpoint_experiment(self, experiment_id: str, worktree_path: str) -> GitHubWorkRef:
        """Publish intended worktree changes without changing its HEAD or index."""
        ref = self.ensure_for_experiment(experiment_id)
        self._return_to_start(worktree_path)
        status = self._git(
            ["status", "--porcelain=v1", "-z", "--untracked-files=all"],
            cwd=worktree_path,
        ).stdout
        changed_paths = self._status_paths(status)
        publishable = [path for path in changed_paths if self._publishable_path(path)]

        remote_sha = self._remote_branch_sha(ref.branch_name)
        worktree_head = self._git(["rev-parse", "HEAD"], cwd=worktree_path).stdout.strip()
        # A resume that merged main (#486) leaves its work committed on top
        # of the Issue branch; that HEAD is what must be published.
        head_ahead = worktree_head != remote_sha and self._git(
            ["merge-base", "--is-ancestor", remote_sha, worktree_head],
            cwd=worktree_path,
            check=False,
        ).returncode == 0
        if not publishable and not head_ahead:
            excluded = sorted(set(changed_paths) - set(publishable))
            detail = f"; excluded runtime paths: {', '.join(excluded[:10])}" if excluded else ""
            raise GitHubWorkTrackingError(
                "implementation produced no publishable source/test/documentation changes" + detail
            )

        checkpoint_base = worktree_head if head_ahead else remote_sha
        if not head_ahead and ref.checkpoint_sha != remote_sha:
            remote_descends_from_worktree = self._git(
                ["merge-base", "--is-ancestor", worktree_head, remote_sha],
                cwd=worktree_path,
                check=False,
            )
            if remote_descends_from_worktree.returncode != 0:
                raise GitHubWorkTrackingError(
                    "Issue branch no longer descends from the experiment worktree; manual reconciliation required"
                )

            upstream_paths = set(
                self._git(
                    ["diff", "--name-only", f"{worktree_head}..{remote_sha}"],
                    cwd=worktree_path,
                ).stdout.splitlines()
            )
            overlap = sorted(upstream_paths.intersection(publishable))
            if overlap:
                raise GitHubWorkTrackingError(
                    "Issue branch changed the same files as the worktree: " + ", ".join(overlap[:20])
                )

        with tempfile.TemporaryDirectory(prefix="nexus-checkpoint-index-") as temp_dir:
            env = dict(os.environ)
            env["GIT_INDEX_FILE"] = str(Path(temp_dir) / "index")
            self._git(["read-tree", checkpoint_base], cwd=worktree_path, env=env)
            if publishable:
                self._git(["add", "-A", "--", *publishable], cwd=worktree_path, env=env)
            tree_sha = self._git(["write-tree"], cwd=worktree_path, env=env).stdout.strip()
        base_tree = self._git(
            ["rev-parse", f"{checkpoint_base}^{{tree}}"], cwd=worktree_path
        ).stdout.strip()
        checkpoint_sha = checkpoint_base
        if tree_sha != base_tree:
            if ref.issue_number:
                checkpoint_message = (
                    f"WIP: {_issue_commit_title(ref.issue_title, ref.issue_number)}\n\n"
                    f"{_experiment_trailer(experiment_id)}"
                )
            else:
                checkpoint_message = f"WIP: Nexus experiment {experiment_id[:8]}"
            checkpoint_sha = self._git(
                [
                    "commit-tree",
                    tree_sha,
                    "-p",
                    checkpoint_base,
                    "-m",
                    checkpoint_message,
                ],
                cwd=worktree_path,
            ).stdout.strip()
        if checkpoint_sha != remote_sha:
            self._git(
                ["push", "origin", f"{checkpoint_sha}:refs/heads/{ref.branch_name}"],
                cwd=worktree_path,
            )
        ref.checkpoint_sha = checkpoint_sha
        self._persist_experiment(ref)
        ref = self.ensure_pull_request(
            ref,
            title=f"WIP: {ref.issue_title}",
            body=(
                f"Tracks #{ref.issue_number}\n\n"
                f"Nexus experiment: `{experiment_id}`\n\n"
                "Implementation checkpoint published. Verification is pending.\n\n"
                f"Changed files: {', '.join(publishable[:30])}"
            ),
            draft=True,
        )
        return ref

    def experiment_base_sha(self, experiment_id: str) -> str:
        """Fetch and return the issue branch commit an experiment must continue.

        A later experiment for the same issue must inherit work already
        checkpointed by an earlier experiment.  Fetching by branch also makes
        the returned GitHub SHA available in a fresh deployment checkout's
        object database without creating or moving a local tracking branch.
        """
        ref = self.ensure_for_experiment(experiment_id)
        remote_sha = self._remote_branch_sha(ref.branch_name)
        self._git_fetch(
            ["fetch", "--no-tags", "origin", f"refs/heads/{ref.branch_name}"],
            cwd=self.repo_root,
        )
        self._git(
            ["cat-file", "-e", f"{remote_sha}^{{commit}}"],
            cwd=self.repo_root,
        )
        return remote_sha

    def record_verification(
        self,
        experiment_id: str,
        *,
        status: str,
        command: list[str] | None,
        exit_code: int | None,
        error: str | None,
        output: str | None,
    ) -> None:
        ref = self.ensure_for_experiment(experiment_id)
        if ref.pr_number is None:
            return
        command_text = " ".join(command or []) or "(not run)"
        body = (
            f"Tracks #{ref.issue_number}\n\n"
            f"Nexus experiment: `{experiment_id}`\n\n"
            f"Verification status: `{status}`\n\n"
            f"Command: `{command_text[:1000]}`\n\n"
            f"Exit code: `{exit_code if exit_code is not None else 'none'}`\n\n"
            f"Error: {(error or 'none')[:2000]}\n\n"
            "```text\n"
            f"{(output or '')[-6000:]}\n"
            "```"
        )
        self._request(
            "PATCH",
            f"/repos/{self.repository}/pulls/{ref.pr_number}",
            {"body": body[:64000]},
        )

    # Only a completed run carries a verdict worth keeping; "unavailable"
    # says nothing about the commit and must never be cached, or a
    # temporary outage would masquerade as evidence.
    _AUTHORITATIVE_CI_STATUSES = ("passed", "failed")

    def record_ci_verification(
        self,
        verification: GitHubCIVerification,
        *,
        experiment_id: str | None = None,
        workflow: str = _DEFAULT_CI_WORKFLOW,
        base_sha: str | None = None,
    ) -> bool:
        """Persist an authoritative CI verdict for its exact commit (#138).

        ``base_sha`` is the target-branch commit the verified checkpoint
        was built on. It is stored because a verdict is only authoritative
        for adoption while the integration base is unchanged (#134): the
        same checkpoint cherry-picked onto a moved base produces a tree CI
        never saw. Without it a reader cannot tell the two apart.

        Returns whether anything was stored. The most recent authoritative
        observation for a commit wins: a re-run that flips the conclusion
        overwrites the previous record, which is what makes the precedence
        deterministic without a live lookup at read time.
        """
        commit_sha = (verification.commit_sha or "").strip()
        if not commit_sha or verification.status not in self._AUTHORITATIVE_CI_STATUSES:
            return False
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO github_ci_verifications (
                    commit_sha, experiment_id, status, conclusion, run_id, url,
                    workflow, provider, base_sha, observed_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 'github_actions', ?, ?)
                ON CONFLICT(commit_sha) DO UPDATE SET
                    experiment_id=COALESCE(excluded.experiment_id, github_ci_verifications.experiment_id),
                    status=excluded.status,
                    conclusion=excluded.conclusion,
                    run_id=excluded.run_id,
                    url=excluded.url,
                    workflow=excluded.workflow,
                    provider=excluded.provider,
                    base_sha=excluded.base_sha,
                    observed_at=excluded.observed_at
                """,
                (
                    commit_sha,
                    experiment_id,
                    verification.status,
                    verification.conclusion,
                    verification.run_id,
                    verification.url,
                    workflow,
                    (base_sha or "").strip() or None,
                    _utcnow_iso(),
                ),
            )
        return True

    def recorded_ci_details(self, commit_sha: str) -> dict[str, Any] | None:
        """The stored row for this commit as plain fields, ignoring base validity.

        Separate from :meth:`recorded_ci_for` on purpose: that method
        answers "may this verdict be used", and deliberately returns
        ``None`` both when nothing was ever recorded and when what was
        recorded no longer applies to the current base. Diagnosis needs to
        tell those apart (Issue #141), and needs the row's own base and
        timestamp to say *why*. This never decides anything - callers must
        still go through ``recorded_ci_for`` for the verdict itself.

        The table holds no credentials, so every field here is safe to log.
        """
        sha = (commit_sha or "").strip()
        if not sha:
            return None
        row = self._conn.execute(
            "SELECT * FROM github_ci_verifications WHERE commit_sha = ? LIMIT 1", (sha,)
        ).fetchone()
        if row is None:
            return None
        return {
            "commit_sha": str(row["commit_sha"]),
            "experiment_id": str(row["experiment_id"]) if row["experiment_id"] else None,
            "status": str(row["status"]),
            "conclusion": str(row["conclusion"]) if row["conclusion"] else None,
            "run_id": int(row["run_id"]) if row["run_id"] is not None else None,
            "url": str(row["url"]) if row["url"] else None,
            "workflow": str(row["workflow"]) if row["workflow"] else None,
            "provider": str(row["provider"]),
            "base_sha": str(row["base_sha"]) if row["base_sha"] else None,
            "observed_at": str(row["observed_at"]),
        }

    def recorded_ci_for(
        self, commit_sha: str, *, base_sha: str | None = None
    ) -> GitHubCIVerification | None:
        """The stored verdict for exactly this commit, or ``None``.

        A pure local read: it works after a restart and without any
        GitHub credentials, which is the whole point of the store. The
        exact-match lookup is also what enforces "a success for another
        commit is never reused" - there is simply no row to find.

        ``base_sha`` is the integration base the caller is about to use.
        When given, a verdict is only returned if it was recorded against
        that same base, which carries #134's rule into the durable store:
        a checkpoint verified on top of ``A`` says nothing about the tree
        produced by cherry-picking it onto ``B``. A row with no recorded
        base predates this and cannot be shown to satisfy the rule, so it
        is not reused either - the caller falls back to live verification.
        """
        sha = (commit_sha or "").strip()
        if not sha:
            return None
        row = self._conn.execute(
            "SELECT * FROM github_ci_verifications WHERE commit_sha = ? LIMIT 1", (sha,)
        ).fetchone()
        if row is None:
            return None
        recorded_base = str(row["base_sha"] or "").strip()
        if base_sha is not None and recorded_base != (base_sha or "").strip():
            logger.info(
                "ignoring persisted CI verification for %s: integration base moved "
                "(verified on %s, integrating onto %s)",
                sha,
                recorded_base or "unknown",
                base_sha,
            )
            return None
        return GitHubCIVerification(
            status=str(row["status"]),
            commit_sha=str(row["commit_sha"]),
            conclusion=str(row["conclusion"]) if row["conclusion"] else None,
            run_id=int(row["run_id"]) if row["run_id"] is not None else None,
            url=str(row["url"]) if row["url"] else None,
            reason=(
                f"persisted {row['provider']} verification observed at {row['observed_at']}"
            ),
        )

    def wait_for_ci(
        self,
        experiment_id: str,
        *,
        workflow: str = _DEFAULT_CI_WORKFLOW,
        start_timeout_seconds: float = _DEFAULT_CI_START_TIMEOUT_SECONDS,
        completion_timeout_seconds: float = _DEFAULT_CI_COMPLETION_TIMEOUT_SECONDS,
        poll_interval_seconds: float = _DEFAULT_CI_POLL_INTERVAL_SECONDS,
    ) -> GitHubCIVerification:
        """Return authoritative CI for the exact checkpoint commit SHA.

        Whether GitHub Actions verified this exact SHA is the only
        question this method answers (#210): it does not require the
        checkpoint's direct parent to match the current target branch, and
        it accepts both `push` and `pull_request` runs as authoritative.
        Base/target compatibility is a separate concern for the
        integration/adoption step, not a precondition for recognizing CI
        here.
        """
        try:
            ref = self.ensure_for_experiment(experiment_id)
        except GitHubWorkTrackingError as exc:
            return GitHubCIVerification(
                status="unavailable",
                commit_sha="",
                reason=f"GitHub CI identity unavailable: {str(exc)[:1000]}",
            )

        sha = (ref.checkpoint_sha or "").strip()
        if not sha:
            return GitHubCIVerification(
                status="unavailable",
                commit_sha="",
                reason="experiment checkpoint SHA is missing",
            )

        # The base persisted alongside a CI verdict must be the value
        # adoption will later compare against - the target branch's own
        # head SHA - not the checkpoint commit's direct git parent. A
        # repair checkpoint's parent is the previous checkpoint commit,
        # not `main` (#210); persisting that as `base_sha` would make
        # `recorded_ci_for(checkpoint_sha, base_sha=integration_base)`
        # reject a perfectly reusable verdict after every restart, even
        # when `main` never moved. Recognizing checkpoint CI itself must
        # never depend on this lookup succeeding or matching anything, so
        # a failure here only means the verdict is persisted without a
        # base (and so is not reused from the store later) - it never
        # blocks the live CI check below.
        integration_base = ""
        try:
            target = self._request(
                "GET",
                f"/repos/{self.repository}/git/ref/heads/{urllib.parse.quote(self.target_branch, safe='')}",
            )
            integration_base = str(((target.get("object") or {}).get("sha") or "")).strip()
        except GitHubWorkTrackingError:
            logger.warning(
                "could not resolve current target-branch head while verifying %s; "
                "verdict will be persisted without a base",
                sha,
                exc_info=True,
            )

        return self._poll_ci(
            sha,
            experiment_id=experiment_id,
            integration_base=integration_base,
            workflow=workflow,
            start_timeout_seconds=start_timeout_seconds,
            completion_timeout_seconds=completion_timeout_seconds,
            poll_interval_seconds=poll_interval_seconds,
        )

    def wait_for_commit_ci(
        self,
        sha: str,
        *,
        experiment_id: str,
        workflow: str = _DEFAULT_CI_WORKFLOW,
        start_timeout_seconds: float = _DEFAULT_CI_START_TIMEOUT_SECONDS,
        completion_timeout_seconds: float = _DEFAULT_CI_COMPLETION_TIMEOUT_SECONDS,
        poll_interval_seconds: float = _DEFAULT_CI_POLL_INTERVAL_SECONDS,
    ) -> GitHubCIVerification:
        """CI for one exact commit, such as the integrated tree adoption is about to merge."""
        return self._poll_ci(
            sha,
            experiment_id=experiment_id,
            integration_base="",
            workflow=workflow,
            start_timeout_seconds=start_timeout_seconds,
            completion_timeout_seconds=completion_timeout_seconds,
            poll_interval_seconds=poll_interval_seconds,
        )

    def _poll_ci(
        self,
        sha: str,
        *,
        experiment_id: str,
        integration_base: str,
        workflow: str,
        start_timeout_seconds: float,
        completion_timeout_seconds: float,
        poll_interval_seconds: float,
    ) -> GitHubCIVerification:
        started_deadline = time.monotonic() + max(0.0, start_timeout_seconds)
        completion_deadline: float | None = None
        encoded_workflow = urllib.parse.quote(workflow, safe="")
        query = urllib.parse.urlencode({"head_sha": sha, "per_page": 20})
        path = (
            f"/repos/{self.repository}/actions/workflows/{encoded_workflow}/runs?{query}"
        )

        while True:
            try:
                response = self._request("GET", path)
            except GitHubWorkTrackingError as exc:
                return GitHubCIVerification(
                    status="unavailable",
                    commit_sha=sha,
                    reason=f"GitHub Actions lookup failed: {str(exc)[:1000]}",
                )

            # Authoritative CI for the exact checkpoint SHA is accepted
            # regardless of what triggered the run: a `pull_request` run
            # (the common case once the checkpoint lives on a PR branch,
            # #210) is just as authoritative as a `push` run.
            runs = [
                run
                for run in (response.get("workflow_runs") or [])
                if str(run.get("head_sha") or "") == sha
                and str(run.get("event") or "") in ("push", "pull_request")
            ]
            runs.sort(
                key=lambda run: (int(run.get("run_attempt") or 0), int(run.get("id") or 0)),
                reverse=True,
            )
            run = runs[0] if runs else None
            now = time.monotonic()
            if run is not None:
                if completion_deadline is None:
                    completion_deadline = now + max(0.0, completion_timeout_seconds)
                if str(run.get("status") or "").lower() == "completed":
                    conclusion = str(run.get("conclusion") or "unknown").lower()
                    run_sha = str(run.get("head_sha") or "").strip()
                    failure_detail = None
                    if conclusion == "success":
                        status = "passed"
                        reason = None
                    elif conclusion == "failure":
                        status = "failed"
                        reason = None
                        failure_detail = self._ci_failure_detail(run.get("id"))
                    else:
                        status = "unavailable"
                        reason = f"GitHub Actions completed without authoritative result: {conclusion}"
                    verification = GitHubCIVerification(
                        status=status,
                        commit_sha=run_sha,
                        conclusion=conclusion,
                        run_id=int(run["id"]) if run.get("id") is not None else None,
                        url=str(run.get("html_url") or "") or None,
                        reason=reason,
                        failure_detail=failure_detail,
                    )
                    # Persist here, at the single point that knows the
                    # verdict is authoritative and which commit it is for,
                    # so every caller populates the store - including the
                    # verification path, which is where the evidence in
                    # #138's reproduction was first seen and then lost.
                    # Only a verdict for the SHA we actually asked about is
                    # kept; a run reported for some other commit is not
                    # evidence for this one.
                    if run_sha == sha:
                        try:
                            # `integration_base` is the target branch's own
                            # head SHA at verification time (best-effort;
                            # empty when it could not be resolved). Storing
                            # it - not the checkpoint's git parent - is what
                            # lets a later, credential-less reader decide
                            # whether this verdict still applies to the
                            # base it is about to integrate onto.
                            self.record_ci_verification(
                                verification,
                                experiment_id=experiment_id,
                                workflow=workflow,
                                base_sha=integration_base,
                            )
                        except sqlite3.Error:
                            logger.warning(
                                "could not persist CI verification for %s", sha, exc_info=True
                            )
                    return verification
                if now >= completion_deadline:
                    return GitHubCIVerification(
                        status="unavailable",
                        commit_sha=sha,
                        run_id=int(run["id"]) if run.get("id") is not None else None,
                        url=str(run.get("html_url") or "") or None,
                        reason="matching GitHub Actions run did not complete within the bounded wait",
                    )
            elif now >= started_deadline:
                return GitHubCIVerification(
                    status="unavailable",
                    commit_sha=sha,
                    reason="no matching GitHub Actions run started for the checkpoint SHA",
                )

            time.sleep(max(0.01, poll_interval_seconds))

    def _ci_failure_detail(self, run_id: Any) -> str | None:
        """What failed in a red run, or ``None`` if GitHub would not say.

        Best effort: the verdict is already settled, so nothing that goes wrong
        here, not even a malformed response, may change it.
        """
        try:
            response = self._request(
                "GET", f"/repos/{self.repository}/actions/runs/{int(run_id)}/jobs"
            )
            job = next(
                job for job in response.get("jobs") or []
                if str(job.get("conclusion") or "") in _CI_FAILED_CONCLUSIONS
            )
            step = next(
                (
                    step for step in job.get("steps") or []
                    if str(step.get("conclusion") or "") in _CI_FAILED_CONCLUSIONS
                ),
                {},
            )
            log = self._request(
                "GET", f"/repos/{self.repository}/actions/jobs/{int(job['id'])}/logs"
            )
            if not isinstance(log, str):
                raise GitHubWorkTrackingError("GitHub returned no job log text")
            return _ci_failure_detail_text(
                str(job.get("name") or "unknown"), step.get("name"), log
            )
        except Exception:  # noqa: BLE001 - never let this touch the verdict
            logger.warning("could not read failure detail of CI run %s", run_id, exc_info=True)
            return None

    def publish_final_tree(
        self,
        ref: GitHubWorkRef,
        *,
        integrated_commit_sha: str,
        worktree_path: str,
        experiment_id: str,
        expected_head_sha: str | None = None,
    ) -> str:
        """Append the verified integration tree to the existing checkpoint history."""
        self.require_lifecycle_ready()
        remote_sha = self._remote_branch_sha(ref.branch_name)
        if expected_head_sha is not None and remote_sha != expected_head_sha:
            raise GitHubWorkTrackingError("Issue branch moved during the local review fix")
        final_tree = self._git(
            ["rev-parse", f"{integrated_commit_sha}^{{tree}}"], cwd=worktree_path
        ).stdout.strip()
        remote_tree = self._git(
            ["rev-parse", f"{remote_sha}^{{tree}}"], cwd=worktree_path
        ).stdout.strip()
        final_sha = remote_sha
        if final_tree != remote_tree:
            final_sha = self._git(
                [
                    "commit-tree",
                    final_tree,
                    "-p",
                    remote_sha,
                    "-m",
                    f"Finalize Nexus experiment {experiment_id[:8]}",
                ],
                cwd=worktree_path,
            ).stdout.strip()
            branch_ref = f"refs/heads/{ref.branch_name}"
            # The fix was verified against the reviewed branch head. A lease
            # also detects a concurrent rewind to one of its ancestors.
            lease = [f"--force-with-lease={branch_ref}:{expected_head_sha}"] if expected_head_sha else []
            self._git(
                ["push", *lease, "origin", f"{final_sha}:{branch_ref}"],
                cwd=worktree_path,
            )
        ref.checkpoint_sha = final_sha
        self._persist_experiment(ref)
        return final_sha

    def mark_pull_request_ready(self, ref: GitHubWorkRef) -> None:
        if ref.pr_number is None:
            raise GitHubWorkTrackingError("cannot mark missing pull request ready")
        pull = self._request(
            "GET", f"/repos/{self.repository}/pulls/{ref.pr_number}"
        )
        if not bool(pull.get("draft")):
            return
        node_id = str(pull.get("node_id") or "")
        if not node_id:
            raise GitHubWorkTrackingError("GitHub pull request node id is missing")
        self._request(
            "POST",
            "/graphql",
            {
                "query": (
                    "mutation($id:ID!){markPullRequestReadyForReview(" 
                    "input:{pullRequestId:$id}){pullRequest{number isDraft}}}"
                ),
                "variables": {"id": node_id},
            },
        )

    def merged_commit_sha(self, ref: GitHubWorkRef) -> str | None:
        """The merge commit of *ref*'s pull request, or ``None`` if unmerged.

        GitHub itself is the durable record of whether a merge happened, so
        this is the evidence a restarted adoption uses to tell "the merge
        never ran" apart from "the merge succeeded and the process died
        before it could persist that". Returns ``None`` when there is no
        pull request yet or it is not merged; a lookup failure propagates
        as ``GitHubWorkTrackingError`` rather than being reported as "not
        merged", since guessing here could cause a duplicate merge.
        """
        if ref.pr_number is None:
            return None
        pull = self._request("GET", f"/repos/{self.repository}/pulls/{ref.pr_number}")
        if not bool(pull.get("merged")):
            return None
        return str(pull.get("merge_commit_sha") or "") or None

    def merge_refusal(self, ref: GitHubWorkRef) -> str | None:
        """Why this pull request must stay unmerged, if a task forbids it (#185).

        A retry rebinds the task to a new experiment, so the task is found
        through its source and through the pull request as well. The body is
        read too: a follow-up may have added the instruction after intake.
        """
        try:
            rows = self._conn.execute(
                """SELECT merge_forbidden, merge_constraint_reason, task_body
                   FROM mailbox_task_approvals
                   WHERE experiment_id=? OR (id=? AND ?='task')
                      OR id IN (SELECT source_id FROM github_work_links
                                WHERE source_type='task' AND pr_number=?)
                      OR experiment_id IN (SELECT experiment_id FROM github_work_links WHERE pr_number=?
                                           UNION
                                           SELECT experiment_id FROM github_experiment_links WHERE pr_number=?)""",
                (ref.experiment_id, ref.source_id, ref.source_type, ref.pr_number, ref.pr_number, ref.pr_number),
            ).fetchall()
        except sqlite3.OperationalError as exc:
            # Only a database that never hosted mailbox tasks has no
            # constraint; anything else must stop the merge.
            if "no such table: mailbox_task_approvals" not in str(exc):
                raise
            return None
        for row in rows:
            detail = (
                row["merge_constraint_reason"]
                if row["merge_forbidden"]
                else parse_work_directives(row["task_body"]).merge_constraint_reason
            )
            if row["merge_forbidden"] or detail:
                return f"merge refused: {detail or 'explicit do not merge instruction'}; pull request remains open for review"
        return None

    def refuse_merge(self, ref: GitHubWorkRef) -> str | None:
        """``merge_refusal``, with an active refusal recorded in the audit log."""
        refusal = self.merge_refusal(ref)
        if refusal is None:
            return None
        with self._conn:
            self._conn.execute(
                """INSERT INTO operations_audit
                   (id, timestamp, operation, args_json, success, duration_ms, error_summary)
                   VALUES (?, ?, 'merge_pull_request', ?, 0, 0, ?)""",
                (
                    uuid.uuid4().hex,
                    _utcnow_iso(),
                    json.dumps({"pr_number": ref.pr_number, "experiment_id": ref.experiment_id}),
                    refusal,
                ),
            )
        return refusal

    def _deferred_repair_issue(self) -> int | None:
        """The active gate self-repair issue whose close is deferred (#731), else None.

        While the persisted switch-off state (#851/#852) is active for a repair
        issue and not ``needs_owner``, no merge flow may close that issue: it
        stays open until the part-3 verification on the new main passed (or the
        owner was informed once). Read from the shared run-store connection, so
        every process sees the same durable state. Any read failure defers
        nothing - a broken gate must not block merges.
        """
        try:
            from modules import gate_self_repair

            record = gate_self_repair.read_switch_off_state(self._conn)
        except Exception:  # noqa: BLE001 - an unreadable gate defers nothing
            return None
        if record is None or record.get("needs_owner"):
            return None
        issue = record.get("repair_issue")
        return int(issue) if gate_self_repair.is_valid_repair_issue(issue) else None

    def merge_and_complete(self, ref: GitHubWorkRef, *, expected_head_sha: str | None = None) -> str:
        if ref.pr_number is None:
            raise GitHubWorkTrackingError("cannot merge work without a pull request")

        # #731: the active repair issue must not be closed by this merge - not
        # by the "Closes #N" commit message, not by _close_completed_issue -
        # until the gate verification on the new main passed.
        defer_close = self._deferred_repair_issue() == ref.issue_number

        # A pull request that GitHub already reports as merged must never be
        # merged a second time: after a restart mid-adoption the merge may
        # already have happened, and re-issuing it would either fail the
        # whole adoption or (worse) land the change twice.
        already_merged = self.merged_commit_sha(ref)
        if already_merged is not None:
            self._close_completed_issue(ref)
            return already_merged

        # The one gate in front of the merge call, so that no caller - neither
        # green CI, nor a restart, nor a retry - can get around the task (#185).
        refusal = self.refuse_merge(ref)
        if refusal is not None:
            raise MergeForbiddenError(refusal)

        payload: dict[str, Any] = {"merge_method": "squash"}
        if ref.issue_number:
            # Without an explicit title GitHub reuses a single commit's
            # message, so main would only show the experiment id (#423).
            payload["commit_title"] = _issue_commit_title(ref.issue_title, ref.issue_number)
            payload["commit_message"] = "\n\n".join(
                part
                for part in (
                    None if defer_close else f"Closes #{ref.issue_number}",
                    _experiment_trailer(ref.experiment_id),
                )
                if part
            )
        if expected_head_sha:
            payload["sha"] = expected_head_sha
        result = self._request(
            "PUT",
            f"/repos/{self.repository}/pulls/{ref.pr_number}/merge",
            payload,
        )
        if not bool(result.get("merged")):
            raise GitHubWorkTrackingError(str(result.get("message") or "GitHub did not merge the pull request"))
        self._close_completed_issue(ref)
        return str(result.get("sha") or expected_head_sha or "")

    def comment(self, number: int, body: str) -> None:
        """Comment on an issue or pull request (#396: review results)."""
        self._request("POST", f"/repos/{self.repository}/issues/{number}/comments", {"body": body[:60000]})

    def issue_comment_contains(self, number: int, marker: str) -> bool:
        """Return whether a recent issue comment contains *marker*.

        Result reporters use this to reconcile an ambiguous POST (the server
        may accept it before the client sees an error). Pages are exhausted so
        long-lived issues cannot hide the marker beyond a fixed-size window.
        """
        for page in range(1, 101):
            query = urllib.parse.urlencode({"per_page": 100, "page": page})
            comments = self._request(
                "GET", f"/repos/{self.repository}/issues/{number}/comments?{query}"
            )
            if any(marker in str(comment.get("body") or "") for comment in comments):
                return True
            if len(comments) < 100:
                return False
        raise GitHubWorkTrackingError("issue comment reconciliation exceeded 100 pages")

    def post_progress(self, experiment_id: str, state: str, *, detail: str | None = None) -> bool:
        """Comment one lifecycle state on the experiment's Issue (#43).

        Only experiments linked to an Issue are reported, and each state at
        most once: the claim row is written before the comment and removed
        again if posting fails, so a later attempt may retry. Informational
        only - it never raises into the lifecycle it reports on.
        """
        message = _PROGRESS_MESSAGES.get(state)
        if message is None or not experiment_id or not self.configured:
            return False
        try:
            ref = self.for_experiment(experiment_id)
            if ref is None or not ref.issue_number:
                return False
            with self._conn:
                claimed = self._conn.execute(
                    "INSERT OR IGNORE INTO github_issue_progress "
                    "(experiment_id, state, issue_number, posted_at) VALUES (?, ?, ?, ?)",
                    (experiment_id, state, ref.issue_number, _utcnow_iso()),
                ).rowcount
            if not claimed:
                return False
            lines = [f"Nexus experiment {experiment_id} {message}"]
            lines.append(f"Branch: `{ref.branch_name}`")
            if ref.pr_number:
                lines.append(f"Pull request: #{ref.pr_number}")
            if detail and detail.strip():
                text = " ".join(detail.split())
                if len(text) > _MAX_PROGRESS_DETAIL_CHARS:
                    text = text[: _MAX_PROGRESS_DETAIL_CHARS - 3] + "..."
                lines.append(text)
            try:
                self.comment(ref.issue_number, "\n\n".join(lines))
            except Exception:
                with self._conn:
                    self._conn.execute(
                        "DELETE FROM github_issue_progress WHERE experiment_id = ? AND state = ?",
                        (experiment_id, state),
                    )
                raise
            return True
        except Exception as exc:  # noqa: BLE001 - progress comments are informational
            logger.warning("could not post %s progress for experiment %s: %s", state, experiment_id, exc)
            return False

    def close_issue(self, number: int, *, state_reason: str = "completed") -> None:
        """Close an issue by number (#731: the gate self-repair result close).

        Idempotent: an issue GitHub already closed - e.g. by a merge's
        "Fixes #N" - is success, not an error.
        """
        path = f"/repos/{self.repository}/issues/{number}"
        try:
            self._request("PATCH", path, {"state": "closed", "state_reason": state_reason})
        except GitHubWorkTrackingError:
            # The merge's "Fixes #N" can close the issue first; GitHub then
            # answers 422 "closed by another request". Closed is closed.
            if str((self._request("GET", path) or {}).get("state")) != "closed":
                raise

    def _close_completed_issue(self, ref: GitHubWorkRef) -> None:
        if self._deferred_repair_issue() == ref.issue_number:
            # #731: the active repair issue stays open until the gate
            # verification on the new main passed (the part-3 hook closes it
            # with the result, or leaves it open with a needs_owner comment).
            logger.info(
                "deferring the close of the active repair issue #%s until the "
                "gate check on the new main passed (#731)",
                ref.issue_number,
            )
            return
        self.close_issue(ref.issue_number)

    def _remote_branch_sha(self, branch_name: str) -> str:
        quoted = urllib.parse.quote(branch_name, safe="")
        result = self._request("GET", f"/repos/{self.repository}/git/ref/heads/{quoted}")
        sha = str(((result.get("object") or {}).get("sha") or "")).strip()
        if not sha:
            raise GitHubWorkTrackingError(f"could not resolve Issue branch {branch_name}")
        return sha

    @staticmethod
    def _status_paths(raw: str) -> list[str]:
        parts = raw.split("\0")
        paths: list[str] = []
        index = 0
        while index < len(parts):
            record = parts[index]
            index += 1
            if not record:
                continue
            if len(record) < 4:
                raise GitHubWorkTrackingError("invalid git status record")
            code = record[:2]
            paths.append(record[3:])
            if "R" in code or "C" in code:
                if index < len(parts) and parts[index]:
                    paths.append(parts[index])
                index += 1
        return list(dict.fromkeys(paths))

    @staticmethod
    def _publishable_path(path: str) -> bool:
        normalized = path.replace("\\", "/").lstrip("./")
        blocked = (
            "communication/",
            "state/",
            "logs/",
            ".git/",
            ".venv/",
            "__pycache__/",
        )
        name = Path(normalized).name.lower()
        secret_name = (
            name == ".env"
            or name.startswith(".env.")
            or name.endswith((".pem", ".key", ".p12", ".pfx"))
        )
        return (
            bool(normalized)
            and not normalized.startswith(blocked)
            and not normalized.endswith(".pyc")
            and not secret_name
        )

    @staticmethod
    def _git(
        args: list[str],
        *,
        cwd: str,
        env: dict[str, str] | None = None,
        check: bool = True,
    ) -> subprocess.CompletedProcess[str]:
        proc = subprocess.run(
            ["git", *args],
            cwd=cwd,
            env=env,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=120,
            check=False,
        )
        if check and proc.returncode != 0:
            detail = (proc.stderr or proc.stdout).strip()[:2000]
            raise GitHubWorkTrackingError(f"git {' '.join(args[:2])} failed: {detail}")
        return proc

    def _git_fetch(self, args: list[str], *, cwd: str) -> subprocess.CompletedProcess[str]:
        """Fetch with worktree-admin heal + one retry (#1115).

        A stale ``.git/worktrees/<name>`` entry (left behind by an interrupted
        ``git worktree add``/``remove``) makes every fetch fail with
        ``fatal: bad object worktrees/<name>/HEAD``. When stderr matches that
        pattern, :func:`modules.git_worktree_health.heal` removes the broken
        entries and the fetch is retried once. A fetch that still fails after
        the repair raises :class:`HostBlockerError`, which the initiative does
        not count as an issue attempt.
        """
        def run() -> subprocess.CompletedProcess[str]:
            return self._git(args, cwd=cwd, check=False)

        proc = fetch_with_heal(run, cwd)
        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout).strip()[:2000]
            raise GitHubWorkTrackingError(f"git {' '.join(args[:2])} failed: {detail}")
        return proc

    def _issue_title(self, title: str, content: str) -> str:
        if title:
            return " ".join(title.split())[:240]
        first_line = next((line.strip() for line in content.splitlines() if line.strip()), "Nexus work item")
        return " ".join(first_line.split())[:240]

    def _find_exact_open_issue(self, title: str) -> dict[str, Any] | None:
        query = urllib.parse.urlencode(
            {
                "q": f'repo:{self.repository} is:issue is:open in:title "{title[:120]}"',
                "per_page": 10,
            }
        )
        result = self._request("GET", f"/search/issues?{query}")
        wanted = _normalise_title(title)
        matches = [
            item
            for item in (result.get("items") or [])
            if _normalise_title(str(item.get("title") or "")) == wanted
        ]
        return matches[0] if len(matches) == 1 else None

    def open_need_issue(self, title: str, body: str, *, daily_limit: int = NEED_ISSUES_PER_DAY) -> dict[str, Any]:
        """Ask the owner for something Nexus cannot get itself (#592).

        Opens a ``proposal`` issue titled ``Nexus needs: ...``, so the tick
        does not work on it. An open issue with the same title is reused; at
        most ``daily_limit`` new ones a day.
        """
        title = self._issue_title(title, body)
        if not title.lower().startswith(NEED_TITLE_PREFIX.lower()):
            title = f"{NEED_TITLE_PREFIX}{title}"[:240]
        existing = self._find_exact_open_issue(title)
        if existing:
            return {"number": existing.get("number"), "url": existing.get("html_url"), "reused": True}
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        query = urllib.parse.urlencode(
            {"q": f'repo:{self.repository} is:issue in:title "{NEED_TITLE_PREFIX.strip()}" created:>={today}', "per_page": 1}
        )
        if int(self._request("GET", f"/search/issues?{query}").get("total_count") or 0) >= daily_limit:
            raise GitHubWorkTrackingError(f"daily limit of {daily_limit} need issues reached")
        footer = "\n\n---\nOpened by Nexus because it is blocked. Remove the `proposal` label to let Nexus work on it."
        issue = self._request(
            "POST",
            f"/repos/{self.repository}/issues",
            {"title": title, "body": body[:30000] + footer, "labels": ["proposal"]},
        )
        return {"number": issue.get("number"), "url": issue.get("html_url"), "reused": False}

    def open_issue(self, title: str, body: str) -> dict[str, Any]:
        """Open a plain issue Nexus may work on; an open one with the same title is reused."""
        title = title[:240]
        existing = self._find_exact_open_issue(title)
        if existing:
            return {"number": existing.get("number"), "url": existing.get("html_url"), "reused": True}
        issue = self._request("POST", f"/repos/{self.repository}/issues",
                              {"title": title, "body": body[:30000]})
        return {"number": issue.get("number"), "url": issue.get("html_url"), "reused": False}

    def _create_issue(self, title: str, content: str) -> dict[str, Any]:
        body = (
            "Created automatically by Nexus before implementation so the work is durably traceable in GitHub.\n\n"
            "## Nexus task\n\n"
            f"{content[:30000]}"
        )
        return self._request(
            "POST",
            f"/repos/{self.repository}/issues",
            {"title": title, "body": body},
        )

    def _ensure_branch(self, branch_name: str) -> None:
        quoted = urllib.parse.quote(branch_name, safe="")
        try:
            self._request("GET", f"/repos/{self.repository}/git/ref/heads/{quoted}")
            return
        except GitHubWorkTrackingError as exc:
            if "HTTP 404" not in str(exc):
                raise
        base = self._request(
            "GET",
            f"/repos/{self.repository}/git/ref/heads/{urllib.parse.quote(self.target_branch, safe='')}",
        )
        sha = str(((base.get("object") or {}).get("sha") or "")).strip()
        if not sha:
            raise GitHubWorkTrackingError("could not resolve target branch SHA")
        try:
            self._request(
                "POST",
                f"/repos/{self.repository}/git/refs",
                {"ref": f"refs/heads/{branch_name}", "sha": sha},
            )
        except GitHubWorkTrackingError as exc:
            # The branch exists (a retry, #374, or a lookup that missed it):
            # that is the state this method ensures, not a failure.
            if "HTTP 422" not in str(exc) or "Reference already exists" not in str(exc):
                raise

    def _find_by_source(self, source_type: str, source_id: str) -> GitHubWorkRef | None:
        row = self._conn.execute(
            "SELECT * FROM github_work_links WHERE source_type = ? AND source_id = ? ORDER BY id LIMIT 1",
            (source_type, source_id),
        ).fetchone()
        return self._source_row_to_ref(row) if row is not None else None

    def _persist_source(self, ref: GitHubWorkRef) -> None:
        if ref.source_id is None:
            return
        now = _utcnow_iso()
        row = self._conn.execute(
            "SELECT id FROM github_work_links WHERE source_type = ? AND source_id = ?",
            (ref.source_type, ref.source_id),
        ).fetchone()
        with self._conn:
            if row is None:
                self._conn.execute(
                    """
                    INSERT INTO github_work_links (
                        source_type, source_id, experiment_id, issue_number,
                        issue_title, branch_name, pr_number, created_at, updated_at
                    ) VALUES (?, ?, NULL, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        ref.source_type,
                        ref.source_id,
                        ref.issue_number,
                        ref.issue_title,
                        ref.branch_name,
                        ref.pr_number,
                        now,
                        now,
                    ),
                )
            else:
                self._conn.execute(
                    """
                    UPDATE github_work_links
                    SET issue_number = ?, issue_title = ?, branch_name = ?,
                        pr_number = COALESCE(?, pr_number), updated_at = ?
                    WHERE id = ?
                    """,
                    (
                        ref.issue_number,
                        ref.issue_title,
                        ref.branch_name,
                        ref.pr_number,
                        now,
                        int(row["id"]),
                    ),
                )

    def _persist_experiment(self, ref: GitHubWorkRef) -> None:
        if not ref.experiment_id:
            return
        now = _utcnow_iso()
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO github_experiment_links (
                    experiment_id, issue_number, issue_title, branch_name,
                    pr_number, checkpoint_sha, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(experiment_id) DO UPDATE SET
                    issue_number=excluded.issue_number,
                    issue_title=excluded.issue_title,
                    branch_name=excluded.branch_name,
                    pr_number=COALESCE(excluded.pr_number, github_experiment_links.pr_number),
                    checkpoint_sha=COALESCE(excluded.checkpoint_sha, github_experiment_links.checkpoint_sha),
                    updated_at=excluded.updated_at
                """,
                (
                    ref.experiment_id,
                    ref.issue_number,
                    ref.issue_title,
                    ref.branch_name,
                    ref.pr_number,
                    ref.checkpoint_sha,
                    now,
                    now,
                ),
            )

    @staticmethod
    def _source_row_to_ref(row: sqlite3.Row) -> GitHubWorkRef:
        return GitHubWorkRef(
            issue_number=int(row["issue_number"]),
            issue_title=str(row["issue_title"]),
            branch_name=str(row["branch_name"]),
            source_type=row["source_type"],
            source_id=row["source_id"],
            experiment_id=row["experiment_id"],
            pr_number=int(row["pr_number"]) if row["pr_number"] is not None else None,
        )

    def _request(self, method: str, path: str, payload: dict[str, Any] | None = None) -> Any:
        if self._transport is not None:
            return self._transport(method, path, payload)
        if not self.token:
            raise GitHubWorkTrackingError("GitHub token is not configured")
        url = f"{self.api_base}{path}"
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        request = urllib.request.Request(
            url,
            data=data,
            method=method,
            headers={
                "Accept": "application/vnd.github+json",
                "Authorization": f"Bearer {self.token}",
                "X-GitHub-Api-Version": "2022-11-28",
                "User-Agent": "nexus-agent-lab",
                "Content-Type": "application/json",
            },
        )
        try:
            with _GITHUB_OPENER.open(request, timeout=20) as response:
                body = response.read()
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:1000]
            raise GitHubWorkTrackingError(f"GitHub HTTP {exc.code}: {detail}") from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise GitHubWorkTrackingError(f"GitHub request failed: {exc}") from exc
        # The one endpoint here that answers with plain text, not JSON.
        if _CI_JOB_LOG_PATH_RE.search(path):
            return body.decode("utf-8", errors="replace")
        raw = body.decode("utf-8")
        if not raw:
            return {}
        try:
            return json.loads(raw)
        except json.JSONDecodeError as exc:
            raise GitHubWorkTrackingError("GitHub returned invalid JSON") from exc
