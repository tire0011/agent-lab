"""Isolated current-checkout comparison for model-benchmark.sh --qwen-ab."""
import json
import math
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
PAIR = ("baseline-qwen2.5-coder-7b", "qwen3.5-4b")
CASES = {"301-initial", "301-after-briefing", "288-after-briefing", "question"}


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def score(log, status, source, model, speed):
    lines = log.split("live results (json)", 1)[-1].splitlines()
    rows = [json.loads(line) for line in lines if line.startswith("{")]
    require("live results (json)" in log and len(rows) == len(CASES)
            and {r["scenario"] for r in rows} == CASES, "missing or duplicate scenarios")
    for row in rows:
        require(row["source_id"] == source and row["model"] == model
                and row["provider"] == "local" and isinstance(row["verdict"], bool) and row["action"]
                and row["outcome"] == ("passed" if row["verdict"] else "failed"),
                "invalid controller result")
    passed = sum(r["verdict"] for r in rows)
    # pytest exits 1 for an ordinary negative verdict too.
    require(status == int(passed < len(rows)) and " ERROR " not in log, "controller failed")
    summary = speed["summary"]["all"]
    results = speed["results"]
    rate = summary["output_tokens_per_second"]
    require(speed["label"] == source and not summary["failed"] and summary["prompts"] == len(results) == 5
            and len({r["name"] for r in results}) == 5 and not any(r.get("error") for r in results)
            and all(type(v) in (float, int) and math.isfinite(v) and v > 0
                    for v in [rate, *(r["output_tokens_per_second"] for r in results)]),
            "incomplete speed measurements")
    return dict(source_id=source, model=model, pass_rate=passed / len(rows), tokens_per_second=rate)


def measure(directory, name, model, flags):
    source = f"{directory.name}-{name}"
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = str(sock.getsockname()[1])
    url = "http://127.0.0.1:" + port
    db = directory / (name + ".db")
    db.touch()
    env = dict(os.environ, AGENT_DB_PATH=str(db), BENCHMARK_SOURCE_ID=source,
               LOCAL_MODEL_URL=url + "/v1", LLAMA_CPP_BASE_URL=url + "/v1",
               TMPDIR=str(directory), AGENT_LOG_DIR=str(directory))
    command = ["llama-server", "--model", str(model), "--alias", model.name, "--host", "127.0.0.1", "--port", port,
               "--threads", "2", "--ctx-size", "8192", "--parallel", "1", *flags]
    with (directory / (name + ".server")).open("w") as server_log:
        server = subprocess.Popen(command, stdout=server_log, stderr=subprocess.STDOUT, env=env)
        try:
            for _ in range(90):
                require(server.poll() is None, "server exited")
                try:
                    with urllib.request.urlopen(url + "/v1/models", timeout=2) as response:
                        identity = json.load(response)["data"][0]["id"]
                    require(identity == model.name, "wrong model")
                    break
                except OSError:
                    time.sleep(1)
            else:
                raise TimeoutError("server startup")
            def run(*args):
                return subprocess.run([sys.executable, *args], cwd=ROOT, env=env, text=True,
                                      stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=2700)

            speed = run("scripts/bench_local_speed.py", "--url", url, "--max-tokens", "64", "--label", source)
            (directory / (name + ".speed.json")).write_text(speed.stdout)
            require(speed.returncode == 0, "speed probe failed")
            test = run("-m", "pytest", "-p", "no:cacheprovider", "--color=no", "-q",
                       "live_tests/test_model_benchmark_controller.py")
            (directory / (name + ".log")).write_text(test.stdout)
            require(server.poll() is None, "server crashed")
            return score(test.stdout, test.returncode, source, identity, json.loads(speed.stdout))
        finally:
            server.terminate()
            try:
                server.wait(timeout=10)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()


def main(models, candidates):
    out = Path(os.getenv("OUT_DIR", "state/model-benchmark")).resolve()
    out.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix="qwen-ab-1285-", dir=out))
    print("results:", directory, flush=True)
    specs = {name: rest for name, *rest in (line.split("|") for line in candidates.splitlines())}
    results = []
    for name in PAIR:
        _, file, *flags = specs[name]
        if flags:
            flags = flags[0].split()
        result = measure(directory, name, Path(models) / file, flags)
        print(json.dumps(result), flush=True)
        results.append(result)
    baseline, candidate = results
    eligible = (candidate["pass_rate"] >= baseline["pass_rate"]
                and candidate["tokens_per_second"] > baseline["tokens_per_second"])
    pending = directory / "summary.tmp"
    pending.write_text(json.dumps(dict(results=results, eligible=eligible), indent=2))
    pending.replace(directory / "summary.json")
    print("eligible:", eligible)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    try:
        main(*sys.argv[1:])
    except (Exception, KeyboardInterrupt) as exc:
        sys.exit(f"unusable comparison: {exc}")
