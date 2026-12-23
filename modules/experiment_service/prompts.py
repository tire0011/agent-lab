from __future__ import annotations

from modules.review_size_stats import pre_review_max_diff_lines


_NEXUS_IDENTITY_PROMPT = """You are operating as a reasoning and execution worker for Nexus, the persistent agent system. This task originates from Nexus unless explicitly marked as a human instruction. Refer to the acting system as "Nexus", not as "the user". You are not independently Nexus; you are temporarily working on Nexus's behalf."""

def _with_nexus_identity(prompt: str) -> str:
    return f"{_NEXUS_IDENTITY_PROMPT}\n\n{prompt}"


# #1202: the paid worker learns the pre-review diff budget (#1178) before it
# starts, so an oversized diff is cut - or declared unfit with SPLIT_NEEDED -
# before the paid verification, not after it. The placeholder is rendered per
# prompt build, so an env override of the limit applies to the very next run.
_DIFF_BUDGET_PLACEHOLDER = "{diff_budget_rule}"


def _diff_budget_rule() -> str:
    """The #1202 diff-budget rule with the live pre-review limit rendered in.

    Empty when the pre-review size guard is disabled (threshold 0): no budget
    applies then, and "at or under 0 lines" would instruct the opposite.
    """
    limit = pre_review_max_diff_lines()
    if limit <= 0:
        return ""
    return (
        f"The total diff (added+removed, tests included) must stay at or under {limit} "
        "lines. Before you finish, run `git diff --numstat` against the base. If you "
        "are over, cut optional extras (docstrings, extra tests beyond the asked ones, "
        "refactors) instead of handing in a larger diff. If it cannot fit, stop and "
        "write SPLIT_NEEDED: <2-4 part titles> in your final message."
    )

_DIRECT_IMPLEMENTATION_PROMPT_TEMPLATE = """Implement the following task in this repository.

Task: {goal}

Instructions:
1. Investigate the repository to understand the relevant code (read files,
   search, list directories).
2. Plan your implementation based on what you find.
3. Implement the change described in the task. If the task requires
   creating or modifying non-test source files, you MUST do so — adding
   or editing tests alone is not sufficient.
4. Add or update tests so the change is verifiable.
5. Do not commit or push. Leave the working tree with your changes
   unstaged.

{diff_budget_rule}

Allowed boundaries (must not be violated):
- Only modify files inside this working directory.
- Do not install any package or dependency.
- Do not change infrastructure, deployment, or Azure configuration.
- Do not read or output secrets or credentials.
- Do NOT run `git commit`, `git push`, or any merge.
"""


def _build_direct_implementation_prompt(goal: str) -> str:
    """Build the single Codex implementation prompt directly from the task goal."""
    return _with_nexus_identity(
        _DIRECT_IMPLEMENTATION_PROMPT_TEMPLATE
        .replace("{goal}", goal)
        .replace(_DIFF_BUDGET_PLACEHOLDER, _diff_budget_rule())
    )


_REPAIR_IMPLEMENTATION_PROMPT_TEMPLATE = """The previous implementation attempt for this task did not pass verification.
Make a focused corrective change in this same repository working directory.

Task: {goal}

Verification feedback (bounded):
---
{feedback}
---

Instructions:
1. Inspect the current implementation and the failure feedback.
2. Fix the underlying code or test issue; do not undo working changes.
3. Keep the change narrowly scoped to the task.
4. Add or update tests when needed.
5. Do not commit or push. Leave changes unstaged.

{diff_budget_rule}

Do not make infrastructure, deployment, credential, or unrelated changes.
"""


def _build_repair_implementation_prompt(goal: str, feedback: str) -> str:
    return _with_nexus_identity(
        _REPAIR_IMPLEMENTATION_PROMPT_TEMPLATE.format(
            goal=goal, feedback=feedback, diff_budget_rule=_diff_budget_rule()
        )
    )
