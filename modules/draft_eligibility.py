"""#1346: which open issues the free local model cannot draft.

Pure text check: the draft worktree is agent-lab, so a draft cannot succeed on
an issue in another repository, before its start date, waiting for another open
issue, measurement-only, or split into parts. Unclear text returns ``None`` so
the draft still runs. ``NEXUS_DRAFT_ELIGIBILITY=0`` disables the filter.
"""

import os
import re
from datetime import date

ENV_ENABLED = "NEXUS_DRAFT_ELIGIBILITY"

_NOT_BEFORE_RE = re.compile(r"not (?:start )?before (\d{4})-(\d{2})-(\d{2})", re.I)
_ONLY_AFTER_RE = re.compile(r"only after", re.I)
_ISSUE_REF_RE = re.compile(r"#(\d+)(?:\s+part\s+(\d+))?", re.I)
_PART_REF_RE = re.compile(r"\bpart\s+(\d+)\b", re.I)
_TITLE_PART_RE = re.compile(r"#(\d+)\s+part\s+\d+", re.I)
_PATH_RE = re.compile(r"[\w.-]+/[\w./-]+")


def enabled() -> bool:
    """Whether the filter is on; ``NEXUS_DRAFT_ELIGIBILITY=0`` turns it off."""
    return (os.environ.get(ENV_ENABLED) or "").strip().lower() not in {"0", "false", "off", "no"}


def draft_skip_reason(title, body, today, open_issues, *, issue_number=None) -> str | None:
    """Why the free model cannot draft this issue, or ``None`` (first match wins:
    other_repo, not_before, waits_for, measurement_only, split_parent).
    ``open_issues``: every open issue as ``{"number", "title"}``; ``today``: a
    ``datetime.date``; ``issue_number``: this issue's number, for split_parent.
    """
    title = str(title or "")
    body = str(body or "")
    issues = _open_issues(open_issues)
    # Lazy import: nexus_initiative imports this module (circular otherwise).
    from modules.nexus_initiative import EXTERNAL_ISSUE_MARK, is_eu_step

    if is_eu_step(title, body) or EXTERNAL_ISSUE_MARK in body:
        return "other_repo"
    for match in _NOT_BEFORE_RE.finditer(title + "\n" + body[:600]):
        try:
            when = date(int(match.group(1)), int(match.group(2)), int(match.group(3)))
        except ValueError:
            continue
        if when > today:
            return "not_before"
    if _waits_for(title, body[:600], issues):
        return "waits_for"
    if _measurement_only(body):
        return "measurement_only"
    if issue_number is None and title:
        matches = {i["number"] for i in issues if i["title"] == title}
        if len(matches) == 1:
            issue_number = matches.pop()
    if issue_number is not None and _is_split_parent(issue_number, issues):
        return "split_parent"
    return None


def _open_issues(open_issues):
    out = []
    for entry in open_issues or []:
        try:
            out.append({"number": int(entry.get("number")), "title": str(entry.get("title") or "")})
        except (AttributeError, TypeError, ValueError):
            continue
    return out


def _find_part(titles, parent, part):
    prefix = re.compile(rf"#{parent}\s+part\s+{part}\b", re.I)
    return any(prefix.match(t) for t in titles)


def _waits_for(title, head, issues):
    """The text says 'only after' and names an issue that is still open."""
    match = _ONLY_AFTER_RE.search(head)
    if not match:
        return False
    rest = head[match.end():]
    ends = [i for i in (rest.find(s) for s in (". ", ".\n", "\n")) if i != -1]
    clause = rest[:min(ends) if ends else len(rest)]
    numbers = {i["number"] for i in issues}
    titles = [i["title"] for i in issues]
    for ref in _ISSUE_REF_RE.finditer(clause):
        num, part = int(ref.group(1)), ref.group(2)
        if part is None and num in numbers:
            return True
        # An unresolvable 'part N' does not skip: the wait may be over.
        if part is not None and _find_part(titles, num, int(part)):
            return True
    parent = _TITLE_PART_RE.search(title)
    if parent is None:
        return False
    for ref in _PART_REF_RE.finditer(_ISSUE_REF_RE.sub(" ", clause)):
        if _find_part(titles, int(parent.group(1)), int(ref.group(1))):
            return True
    return False


def _measurement_only(body):
    """No code change and the only deliverable path is under docs/measurements/."""
    low = body.lower()
    if "no code change" not in low and "make no model call" not in low:
        return False
    match = re.search(r"deliverable", body, re.I)
    segment = body[match.end():].strip().split("\n\n")[0] if match else body
    paths = _PATH_RE.findall(segment)
    return bool(paths) and all(p.startswith("docs/measurements/") for p in paths)


def _is_split_parent(issue_number, issues):
    prefix = re.compile(rf"#{issue_number} part\b", re.I)
    return any(i["number"] != issue_number and prefix.match(i["title"])
               for i in issues)
