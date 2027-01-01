"""#1346: pure draft_skip_reason() plus its on/off switch.

Which open issues the free local model cannot draft: another repository,
a not-before date still in the future, a wait on an open issue,
measurement-only, or split into part issues. Unclear text returns None so
the draft still runs. Wired into the tick in modules/nexus_initiative.py.
"""

import os
import re
from datetime import date

ENV_ENABLED = "NEXUS_DRAFT_ELIGIBILITY"


def enabled() -> bool:
    """Whether the #1346 skip filter is on; ``NEXUS_DRAFT_ELIGIBILITY=0`` turns it off."""
    return (os.environ.get(ENV_ENABLED) or "").strip().lower() not in {"0", "false", "off", "no"}

_NOT_BEFORE_RE = re.compile(r"not (?:start )?before (\d{4})-(\d{2})-(\d{2})", re.I)
_ONLY_AFTER_RE = re.compile(r"only after", re.I)
_ISSUE_REF_RE = re.compile(r"#(\d+)(?:\s+part\s+(\d+))?", re.I)
_PART_REF_RE = re.compile(r"\bpart\s+(\d+)\b", re.I)
_TITLE_PART_RE = re.compile(r"#(\d+)\s+part\s+\d+", re.I)
_PATH_RE = re.compile(r"[\w.-]+/[\w./-]+")


def starts_later(title, body, today):
    """Whether the title or the head of the body names a not-before date still ahead."""
    for match in _NOT_BEFORE_RE.finditer(str(title or "") + "\n" + str(body or "")[:600]):
        try:
            when = date(int(match.group(1)), int(match.group(2)), int(match.group(3)))
        except ValueError:
            continue
        if when > today:
            return True
    return False


def draft_skip_reason(title, body, today, open_issues, *, issue_number=None,
                      eu_step=False, external=False):
    """Why the free model cannot draft this issue, or None; first match wins:
    other_repo, not_before, waits_for, measurement_only, split_parent.
    ``open_issues`` maps issue numbers to titles, or is None when the list is
    unknown (then only the rules that need no list can fire). ``issue_number``
    is this issue's own number, needed for split_parent; ``eu_step`` and
    ``external`` are worked out by the caller, so there is no circular import.
    """
    title = str(title or "")
    body = str(body or "")
    if eu_step or external:
        return "other_repo"
    head = body[:600]
    if starts_later(title, body, today):
        return "not_before"
    titles = open_issues or {}
    if _waits_for(title, head, titles):
        return "waits_for"
    if _measurement_only(body):
        return "measurement_only"
    if issue_number is not None and _is_split_parent(issue_number, titles):
        return "split_parent"
    return None


def _find_part(titles, parent, part):
    """An open issue titled '#<parent> part <part> ...'."""
    prefix = re.compile(rf"#{parent}\s+part\s+{part}\b", re.I)
    return any(prefix.match(t) for t in titles.values())


def _waits_for(title, head, titles):
    """The head says 'only after' and names an issue that is still open."""
    match = _ONLY_AFTER_RE.search(head)
    if not match:
        return False
    rest = head[match.end():]
    ends = [i for i in (rest.find(s) for s in (". ", ".\n", "\n")) if i != -1]
    clause = rest[:min(ends) if ends else len(rest)]
    for ref in _ISSUE_REF_RE.finditer(clause):
        num, part = int(ref.group(1)), ref.group(2)
        if part is None and num in titles:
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


def _is_split_parent(issue_number, titles):
    """Another open issue is titled '#<this issue> part ...'."""
    prefix = re.compile(rf"#{issue_number} part\b", re.I)
    return any(num != issue_number and prefix.match(t) for num, t in titles.items())
