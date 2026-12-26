#!/usr/bin/env python3
"""Free local-model solvability judge for hold-up survivors (#1264).

Reads a JSON list of survivors (repo, number, title, body, comments) and asks
the local llama-server (fixed seed, temperature 0, no paid provider) for one
JSON verdict per issue (reproducible, expected_result_stated, scope, verdict,
quote). Body/comments are cut to --body-tokens tokens first (bytes/4, #789).
Verdicts are appended to state/solvability_judge.jsonl; --write-discovery PATH
writes an annotated copy of the input with a local_judge line per entry.
Safety: timeout, refusal or unparseable/contradictory answers record "unclear",
never "solvable" ("solvable" needs reproducible=yes, scope=small).
"""

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_BASE_URL = "http://127.0.0.1:8080/v1"
DEFAULT_MODEL = "qwen2.5-coder-7b-instruct"
DEFAULT_BODY_TOKENS = 1024
SEED = 1264  # fixed seed: the same issue always gets the same prompt
MAX_TOKENS = 256
TRUNCATED_MARKER = "\n...[truncated]"
FALLBACK_VERDICT = {"reproducible": "unclear", "expected_result_stated": False, "scope": "large", "verdict": "unclear", "quote": ""}
PROMPT_TEMPLATE = """You judge whether a GitHub issue is solvable as written by a contributor who picks it up today. "Reproducible" means the issue describes steps or a script that trigger the problem every time. "Expected result stated" means the issue says what should happen instead. "Scope" is "small" when a focused fix suffices, "large" when it needs a rework. Judge only what is written; do not invent details.
Issue: {repo}#{number} {title}
Body:
{body}
Comments:
{comments}
Answer with exactly one JSON object and nothing else:
{{"reproducible": "yes|no|unclear", "expected_result_stated": true|false, "scope": "small|large", "verdict": "solvable|not_solvable|unclear", "quote": "<short quote from the issue supporting the verdict>"}}"""


def estimate_tokens(text: str) -> int:
    """The bytes/4 token estimate, rounded up: ceil(utf-8 bytes / 4) (#789)."""
    return -(-len(text.encode("utf-8")) // 4)


def truncate_to_tokens(text: str, max_tokens: int) -> str:
    """Cut *text* to at most *max_tokens* estimated tokens, marker included."""
    budget = max(0, max_tokens * 4 - len(TRUNCATED_MARKER.encode("utf-8")))
    raw = text.encode("utf-8")
    if len(raw) <= budget:
        return text
    return raw[:budget].decode("utf-8", errors="ignore").rstrip() + TRUNCATED_MARKER


def build_prompt(entry: dict, body_tokens: int = DEFAULT_BODY_TOKENS) -> str:
    """The judge prompt for one survivor, body and comments truncated first."""
    comments = entry.get("comments") or ""
    if isinstance(comments, list):
        comments = "\n\n".join(str(c) for c in comments)
    return PROMPT_TEMPLATE.format(
        repo=entry.get("repo", "?"), number=entry.get("number", "?"), title=entry.get("title") or "",
        body=truncate_to_tokens(str(entry.get("body") or ""), body_tokens),
        comments=truncate_to_tokens(str(comments), body_tokens))


def parse_verdict(text: str) -> dict:
    """Strictly parse one model answer; ValueError when malformed. A "solvable" verdict contradicting the evidence fields (not reproducible or large scope) is downgraded to "unclear", never upgraded."""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = "\n".join(l for l in cleaned.splitlines()
                            if not l.strip().startswith("```")).strip()
    data = json.loads(cleaned)
    if not isinstance(data, dict):
        raise ValueError("verdict is not a JSON object")
    for field, allowed in (("reproducible", ("yes", "no", "unclear")),
                           ("scope", ("small", "large")),
                           ("verdict", ("solvable", "not_solvable", "unclear"))):
        if data.get(field) not in allowed:
            raise ValueError(f"bad {field}: {data.get(field)!r}")
    if not isinstance(data.get("expected_result_stated"), bool):
        raise ValueError("bad expected_result_stated")
    quote = data.get("quote", "")
    if not isinstance(quote, str):
        raise ValueError(f"bad quote: {quote!r}")
    verdict = data["verdict"]
    if verdict == "solvable" and (data["reproducible"] != "yes"
                                  or data["scope"] != "small"):
        verdict = "unclear"
    return {"reproducible": data["reproducible"],
            "expected_result_stated": data["expected_result_stated"],
            "scope": data["scope"], "verdict": verdict, "quote": quote}


def judge_entry(entry: dict, call_model, body_tokens: int = DEFAULT_BODY_TOKENS, clock=time.monotonic) -> dict:
    """Judge one survivor; any failure records "unclear", never "solvable"."""
    started = clock()
    try:
        verdict = parse_verdict(call_model(build_prompt(entry, body_tokens)))
        error = None
    except Exception as exc:  # timeout, refusal, malformed answer
        verdict, error = dict(FALLBACK_VERDICT), f"{type(exc).__name__}: {exc}"[:300]
    record = {"repo": entry.get("repo"), "number": entry.get("number"),
              "title": entry.get("title"), **verdict,
              "seconds": round(clock() - started, 2)}
    if error:
        record["error"] = error
    return record


def judge_entries(entries: list, call_model, body_tokens: int = DEFAULT_BODY_TOKENS) -> list:
    return [judge_entry(e, call_model, body_tokens) for e in entries]


def make_http_call_model(base_url: str, model: str, timeout: float):
    """The real caller: one chat completion against the local llama-server."""
    import httpx  # lazy: importing this module never requires network or httpx

    def call(prompt: str) -> str:
        response = httpx.post(f"{base_url.rstrip('/')}/chat/completions", timeout=timeout,
                              json={"model": model, "messages": [{"role": "user", "content": prompt}],
                                    "temperature": 0.0, "seed": SEED, "max_tokens": MAX_TOKENS, "stream": False})
        response.raise_for_status()
        content = response.json()["choices"][0]["message"]["content"]
        if not content or not content.strip():
            raise ValueError("empty response (refusal?)")
        return content
    return call


def write_discovery(path: Path, entries: list, records: list) -> None:
    """Annotated copy of the input list: each entry gains a local_judge line."""
    annotated = []
    for entry, record in zip(entries, records):
        item = dict(entry)
        item["local_judge"] = (f"Local judge: verdict={record['verdict']}; reproducible={record['reproducible']}; "
                               f"scope={record['scope']}; expected_result_stated={record['expected_result_stated']}; "
                               f"quote={record['quote']!r}")
        annotated.append(item)
    path.write_text(json.dumps(annotated, indent=2) + "\n", encoding="utf-8")


def main(argv=None, call_model=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input", help="JSON list of hold-up survivors")
    parser.add_argument("--output", default=str(ROOT / "state" / "solvability_judge.jsonl"))
    parser.add_argument("--base-url", default=os.getenv("LOCAL_MODEL_URL") or DEFAULT_BASE_URL)
    parser.add_argument("--model", default=os.getenv("LOCAL_MODEL_NAME") or DEFAULT_MODEL)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--body-tokens", type=int, default=DEFAULT_BODY_TOKENS)
    parser.add_argument("--write-discovery", metavar="PATH", help="write an annotated copy of the input list to PATH")
    args = parser.parse_args(argv)
    entries = json.loads(Path(args.input).read_text(encoding="utf-8"))
    if not isinstance(entries, list):
        parser.error("input must be a JSON list of survivor objects")
    if call_model is None:
        call_model = make_http_call_model(args.base_url, args.model, args.timeout)
    records = judge_entries(entries, call_model, args.body_tokens)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("a", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record) + "\n")
    if args.write_discovery:
        write_discovery(Path(args.write_discovery), entries, records)
    counts = {v: sum(1 for r in records if r["verdict"] == v) for v in {r["verdict"] for r in records}}
    seconds = [r["seconds"] for r in records]
    median = f"{statistics.median(seconds):.2f}" if seconds else "-"
    print(f"judged {len(records)} issue(s): {counts}; median seconds per issue: {median}")
    print(f"verdicts appended to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
