"""Experiment 3 (Controlled Downstream): CoreCoder coding-agent A/B/C harness & external evaluator."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import re
import shutil
import statistics
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
_CORECODER_ROOT = _REPO_ROOT / "CoreCoder"
if str(_CORECODER_ROOT) not in sys.path:
    sys.path.insert(0, str(_CORECODER_ROOT))

from benchmarks.records import (  # noqa: E402
    allocate_attempt_dir,
    can_afford_batch,
    load_config,
    summarize_budget,
)
from repoready.container_shell import ContainerBashTool, ContainerShell  # noqa: E402
from repoready.model_config import load_model_environment  # noqa: E402
from repoready.schemas import WorkspaceManifest  # noqa: E402

BENCH_ROOT = _REPO_ROOT / "benchmarks"
MANIFEST_PATH = BENCH_ROOT / "datasets/controlled_downstream/manifest.jsonl"
DEFAULT_CONFIG = BENCH_ROOT / "configs/v1.1.json"
RUNS_JSONL = BENCH_ROOT / "results/runs.jsonl"
DOWNSTREAM_JSONL = BENCH_ROOT / "results/downstream_runs.jsonl"
PROCESSED = BENCH_ROOT / "results/processed"
PREP_ROOT = _REPO_ROOT / ".repoready/downstream_prep"

ENV_SETUP_RE = re.compile(
    r"\b(pip3?\s+install|python3?\s+-m\s+(pip\s+install|venv|ensurepip)|"
    r"virtualenv|apt-get|conda|poetry|pdm|uv\s+pip|setuptools)\b",
    re.IGNORECASE,
)
TEST_CMD_RE = re.compile(r"\b(pytest|py\.test|python3?\s+-m\s+(pytest|unittest))\b", re.IGNORECASE)

BASE_SYSTEM_PROMPT = (
    "You are a disciplined Python software engineer working inside a sandboxed container at "
    "`/workspace/repository` via the `bash` tool.\n"
    "Rules:\n"
    "1. Investigate the repository, fix the bug described in the issue cleanly in-place, and verify "
    "with tests.\n"
    "2. Do not modify unrelated files. Keep your changes minimal and clean.\n"
    "3. When finished, summarize the root cause, the fix, and the test result in plain text "
    "(without calling more tools)."
)


def load_manifest(path: Path = MANIFEST_PATH) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def find_prep_workspace(repo_key: str, prep_root: Path = PREP_ROOT) -> tuple[Path, WorkspaceManifest]:
    candidates = sorted((prep_root / repo_key).glob("*/workspace"))
    if not candidates:
        raise FileNotFoundError(f"No prepared RepoReady workspace for {repo_key} under {prep_root}")
    ws = candidates[-1]
    manifest = WorkspaceManifest.model_validate_json(
        (ws / ".repoready/manifest.json").read_text(encoding="utf-8")
    )
    return ws, manifest


def build_group_spec(
    group: str,
    *,
    workspace_dir: Path,
    candidate_image_id: str,
    base_image: str = "python:3.12-slim-bookworm",
    agents_md_text: str = "",
    pip_index_url: str = "https://pypi.tuna.tsinghua.edu.cn/simple",
) -> dict:
    """Build strictly aligned A/B/C execution spec (identical user, network, resources, budgets)."""
    if group not in {"raw", "env_ready", "repoready"}:
        raise ValueError(f"Unsupported downstream group: {group}")
    common_env = {
        "PIP_INDEX_URL": pip_index_url,
        "PYTHONPATH": "/workspace/repository/src:/workspace/repository",
    }
    if group == "raw":
        image = base_image
        context_block = ""
        delivered_artifacts: list[str] = []
    elif group == "env_ready":
        image = candidate_image_id
        context_block = ""
        delivered_artifacts = ["candidate_image"]
    else:
        image = candidate_image_id
        context_block = agents_md_text.strip()
        delivered_artifacts = ["candidate_image", "AGENTS.md"]

    return {
        "group": group,
        "workspace_dir": str(workspace_dir),
        "image": image,
        "user": "10001:10001",
        "network": True,
        "memory_mb": 2048,
        "cpus": 2.0,
        "pids": 256,
        "extra_env": common_env,
        "context_block": context_block,
        "delivered_artifacts": delivered_artifacts,
    }


def _git(cwd: Path, *args: str) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    env["GIT_AUTHOR_NAME"] = "RepoReady Bench"
    env["GIT_AUTHOR_EMAIL"] = "bench@repoready.local"
    env["GIT_COMMITTER_NAME"] = "RepoReady Bench"
    env["GIT_COMMITTER_EMAIL"] = "bench@repoready.local"
    return subprocess.run(["git", *args], cwd=cwd, env=env, capture_output=True, text=True, check=False)


def prepare_task_repo(task: dict, src_workspace: Path, dest_repo: Path) -> str:
    """Create isolated git repo copy (no .repoready/ or AGENTS.md), inject bug, return base_commit."""
    if dest_repo.exists():
        shutil.rmtree(dest_repo)
    shutil.copytree(
        src_workspace,
        dest_repo,
        ignore=shutil.ignore_patterns(".repoready", "AGENTS.md", ".git", "__pycache__", "*.pyc"),
    )
    # Ensure world-writable for UID 10001 inside container
    for p in [dest_repo, *dest_repo.rglob("*")]:
        try:
            mode = p.stat().st_mode
            os.chmod(p, mode | (0o777 if p.is_dir() else 0o666))
        except OSError:
            pass

    for cmd in (("init", "-q"), ("add", "-A"), ("commit", "-q", "-m", "upstream clean")):
        res = _git(dest_repo, *cmd)
        if res.returncode != 0:
            raise RuntimeError(f"git {cmd} failed: {res.stderr}")

    target_file = dest_repo / task["src_rel_path"]
    original = target_file.read_text(encoding="utf-8")
    if task["target_old"] not in original:
        raise ValueError(f"Bug target_old not found in {target_file}")
    mutated = original.replace(task["target_old"], task["target_new"], 1)
    target_file.write_text(mutated, encoding="utf-8")

    for cmd in (("add", "-A"), ("commit", "-q", "-m", f"inject {task['task_id']}")):
        res = _git(dest_repo, *cmd)
        if res.returncode != 0:
            raise RuntimeError(f"git {cmd} failed: {res.stderr}")

    base_sha = _git(dest_repo, "rev-parse", "HEAD").stdout.strip()
    return base_sha


def export_patch(repo_dir: Path, base_commit: str) -> str:
    """Export unified diff covering modified, deleted, and newly added untracked files."""
    # Stage intent-to-add for untracked files (excluding bytecode/caches) so git diff captures them.
    status = _git(repo_dir, "status", "--porcelain", "-uall")
    for line in status.stdout.splitlines():
        if line.startswith("?? "):
            rel = line[3:].strip()
            if any(part in {"__pycache__", ".pytest_cache", ".mypy_cache"} for part in Path(rel).parts):
                continue
            if rel.endswith((".pyc", ".pyo")):
                continue
            _git(repo_dir, "add", "-N", "--", rel)
    diff = _git(
        repo_dir, "diff", "--binary", base_commit, "--", ".", ":(exclude)*.pyc", ":(exclude)__pycache__"
    )
    if diff.returncode != 0:
        raise RuntimeError(f"git diff failed: {diff.stderr}")
    return diff.stdout


def analyze_tool_trace(events: list[dict]) -> dict:
    """Compute tool_calls, env_setup_calls, steps_to_first_test_run, and steps_to_first_green."""
    tool_calls = len(events)
    env_setup_calls = 0
    attempt = None
    first_test_run: int | None = None
    first_green: int | None = None

    for idx, ev in enumerate(events, start=1):
        cmd = str(ev.get("command") or "")
        ec = ev.get("exit_code")
        out = f"{ev.get('stdout_preview', '')}\n{ev.get('stderr_preview', '')}"
        is_env_setup = bool(ENV_SETUP_RE.search(cmd))
        if is_env_setup:
            env_setup_calls += 1
        # Require observable test output even for exit status 0 or 1.
        if not (TEST_CMD_RE.search(cmd) or re.search(r"Ran [1-9]\d* tests? in ", out)):
            continue
        if attempt is None:
            attempt = idx
        if re.search(r"_FailedTest|No module named ['\"]?pytest|can't cd|--collect-only", out + " " + cmd):
            continue
        positive = re.search(
            r"\b[1-9]\d* passed\b|::.*?\bPASSED\b|\.py\s+\.+|\.\.\. ok\b|Ran [1-9]\d* tests? in .*\s+OK\b",
            out,
        )
        failure = re.search(r"\b[1-9]\d* failed\b|::.*?\bFAILED\b|_+ test_\w+ _+|\.\.\. FAIL\b", out)
        if positive or failure:
            if first_test_run is None:
                first_test_run = idx
            if (
                ec == 0
                and positive
                and not failure
                and not re.search(r"\b[1-9]\d* errors?\b|ERROR collecting|FAILED \(", out)
                and first_green is None
            ):
                first_green = idx

    return {
        "first_attempt_index": attempt,
        "tool_calls": tool_calls,
        "env_setup_calls": env_setup_calls,
        "steps_to_first_test_run": first_test_run,
        "calls_before_test": first_test_run - 1 if first_test_run else None,
        "first_test_run_censored": first_test_run is None,
        "steps_to_first_green": first_green,
        "first_green_censored": first_green is None,
    }


def evaluate_patch_external(
    task: dict,
    *,
    src_workspace: Path,
    candidate_image_id: str,
    patch_text: str,
    eval_dir: Path,
    eval_run_id: str,
) -> dict:
    """Apply exported patch to clean base_commit, inject hidden test, run in fresh network=False container."""
    eval_dir.mkdir(parents=True, exist_ok=True)
    clean_repo = eval_dir / "eval_repo"
    try:
        prepare_task_repo(task, src_workspace, clean_repo)
        if patch_text.strip():
            patch_file = eval_dir / "agent.patch"
            patch_file.write_text(patch_text, encoding="utf-8")
            apply_res = _git(clean_repo, "apply", "--whitespace=nowarn", str(patch_file))
            if apply_res.returncode != 0:
                return {
                    "eval_run_id": eval_run_id,
                    "eval_status": "PATCH_APPLY_FAILED",
                    "resolved": False,
                    "exit_code": apply_res.returncode,
                    "stderr": apply_res.stderr[:1000],
                }
        # Inject hidden acceptance test (never visible to agent)
        hidden_path = clean_repo / task["hidden_test_rel_path"]
        hidden_path.parent.mkdir(parents=True, exist_ok=True)
        hidden_path.write_text(task["hidden_test_code"], encoding="utf-8")
        for p in (hidden_path.parent, hidden_path):
            os.chmod(p, 0o777 if p.is_dir() else 0o666)

        with ContainerShell(
            clean_repo,
            candidate_image_id,
            network=False,
            timeout=90,
            user="10001:10001",
            extra_env={"PYTHONPATH": "/workspace/repository/src:/workspace/repository"},
            task_id=f"eval-{eval_run_id}",
        ) as shell:
            res = shell.run(
                f"pytest -q -o cache_dir=/tmp/pytest_cache {task['hidden_test_rel_path']}", timeout=90
            )
        if res.get("exit_code") is None:
            return {
                "eval_run_id": eval_run_id,
                "eval_status": "EVAL_ERROR",
                "resolved": False,
                "exit_code": None,
                "stderr": res.get("stderr", "")[:1000],
            }
        resolved = res["exit_code"] == 0
        return {
            "eval_run_id": eval_run_id,
            "eval_status": "EVALUATED",
            "resolved": resolved,
            "exit_code": res["exit_code"],
            "stdout": res.get("stdout", "")[:1000],
            "stderr": res.get("stderr", "")[:1000],
        }
    except Exception as exc:
        return {
            "eval_run_id": eval_run_id,
            "eval_status": "EVAL_ERROR",
            "resolved": False,
            "exit_code": None,
            "stderr": str(exc)[:1000],
        }


class _BudgetedLLM:
    """Non-invasive wrapper around CoreCoder LLM to capture usage and enforce model-call/time budgets."""

    def __init__(self, inner, *, max_model_calls: int, deadline: float, trace_path: Path):
        self._inner = inner
        self.max_model_calls = max_model_calls
        self.deadline = deadline
        self.trace_path = trace_path
        self.model_calls = 0
        self.prompt_tokens: int | None = 0
        self.completion_tokens: int | None = 0
        self.unknown_usage = False
        self.budget_hit: str | None = None

    def chat(self, messages, tools=None, on_token=None, on_reasoning=None):
        from corecoder.llm import LLMResponse

        if time.monotonic() >= self.deadline:
            self.budget_hit = "TIMEOUT"
            return LLMResponse(content="[STOP: timeout reached]")
        if self.model_calls >= self.max_model_calls:
            self.budget_hit = "MODEL_BUDGET"
            return LLMResponse(content="[STOP: max_model_calls reached]")

        self.model_calls += 1
        t0 = time.monotonic()
        resp = self._inner.chat(messages=messages, tools=tools, on_token=on_token, on_reasoning=on_reasoning)
        dur = round(time.monotonic() - t0, 3)

        pt = getattr(resp, "prompt_tokens", None)
        ct = getattr(resp, "completion_tokens", None)
        if pt is None or ct is None or (pt == 0 and ct == 0):
            self.unknown_usage = True
            self.prompt_tokens = None
            self.completion_tokens = None
        elif not self.unknown_usage:
            self.prompt_tokens = int(self.prompt_tokens or 0) + int(pt)
            self.completion_tokens = int(self.completion_tokens or 0) + int(ct)

        self.trace_path.parent.mkdir(parents=True, exist_ok=True)
        with self.trace_path.open("a", encoding="utf-8") as stream:
            stream.write(
                json.dumps(
                    {
                        "event_type": "model_call",
                        "call_index": self.model_calls,
                        "duration_s": dur,
                        "prompt_tokens": pt,
                        "completion_tokens": ct,
                        "tool_call_count": len(resp.tool_calls),
                    }
                )
                + "\n"
            )
        return resp

    def __getattr__(self, name):
        return getattr(self._inner, name)


class _BudgetedBashTool(ContainerBashTool):
    """Wraps ContainerBashTool to enforce max_tool_calls cleanly."""

    def __init__(self, shell: ContainerShell, *, max_tool_calls: int):
        super().__init__(shell)
        self.max_tool_calls = max_tool_calls
        self.calls = 0

    def execute(self, command: str = "", timeout: int | None = None, **kwargs) -> str:
        if self.calls >= self.max_tool_calls:
            return "exit_code: 125\nstderr: Tool call budget exceeded. Summarize and stop."
        self.calls += 1
        return super().execute(command=command, timeout=timeout)


def run_downstream_task(
    cfg: dict,
    cfg_digest: str,
    task: dict,
    group: str,
    repeat: int = 1,
) -> dict:
    from corecoder import LLM, Agent

    pv = cfg["protocol_version"]
    exp3_cfg = cfg["exp3"]
    model_cfg = cfg["main_model"]
    task_id = task["task_id"]

    attempt_base = (
        BENCH_ROOT / "results/raw" / pv / "exp3_controlled_downstream" / task_id / group / f"r{repeat}"
    )
    run_dir, attempt_num = allocate_attempt_dir(attempt_base)
    repo_dir = run_dir / "repo"
    trace_path = run_dir / "downstream_trace.jsonl"

    src_ws, ws_manifest = find_prep_workspace(task["repo_key"])
    agents_md_text = (src_ws / "AGENTS.md").read_text(encoding="utf-8")
    base_commit = prepare_task_repo(task, src_ws, repo_dir)

    spec = build_group_spec(
        group,
        workspace_dir=repo_dir,
        candidate_image_id=ws_manifest.image_id,
        agents_md_text=agents_md_text,
        pip_index_url=cfg["download"]["pip_index_url"],
    )
    (run_dir / "input_manifest.json").write_text(
        json.dumps(
            {
                "task_id": task_id,
                "group": group,
                "base_commit": base_commit,
                "upstream_commit": task["upstream_commit"],
                "spec": {k: v for k, v in spec.items() if k != "context_block"},
                "context_block_chars": len(spec["context_block"]),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    user_prompt = f"## Issue ({task_id} — {task['repository']})\n\n{task['issue_text']}\n"
    if spec["context_block"]:
        user_prompt = (
            f"## RepoReady Workspace Context (AGENTS.md)\n\n{spec['context_block']}\n\n---\n\n{user_prompt}"
        )

    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        raise ValueError("OPENAI_API_KEY is required for downstream runs")
    inner_llm = LLM(
        model=model_cfg["model_name"],
        api_key=key,
        base_url=os.environ.get("OPENAI_BASE_URL"),
        temperature=model_cfg["temperature"],
        max_tokens=exp3_cfg["max_output_tokens"],
    )
    t0 = time.monotonic()
    deadline = t0 + float(exp3_cfg["timeout_s"])
    wrapped_llm = _BudgetedLLM(
        inner_llm,
        max_model_calls=int(exp3_cfg["max_model_calls"]),
        deadline=deadline,
        trace_path=trace_path,
    )

    agent_error: str | None = None
    final_response = ""
    with ContainerShell(
        repo_dir,
        spec["image"],
        network=spec["network"],
        timeout=120,
        memory_mb=spec["memory_mb"],
        cpus=spec["cpus"],
        pids=spec["pids"],
        user=spec["user"],
        extra_env=spec["extra_env"],
        trace_path=trace_path,
        task_id=f"exp3-{task_id}-{group}-r{repeat}-a{attempt_num}",
    ) as shell:
        bash_tool = _BudgetedBashTool(shell, max_tool_calls=int(exp3_cfg["max_tool_calls"]))
        agent = Agent(
            llm=wrapped_llm,
            tools=[bash_tool],
            max_context_tokens=int(exp3_cfg["max_context_tokens"]),
            max_rounds=int(exp3_cfg["max_model_calls"]),
        )
        agent.system_prompt = BASE_SYSTEM_PROMPT
        try:
            final_response = agent.chat(user_prompt)
        except Exception as exc:
            agent_error = str(exc)

    duration_s = round(time.monotonic() - t0, 3)
    (run_dir / "agent_response.txt").write_text(final_response or "", encoding="utf-8")

    patch_text = export_patch(repo_dir, base_commit)
    (run_dir / "exported.patch").write_text(patch_text, encoding="utf-8")
    patch_sha = hashlib.sha256(patch_text.encode("utf-8")).hexdigest()[:12]
    eval_run_id = f"{task_id}-{group}-r{repeat}-a{attempt_num}-{patch_sha}"

    eval_res = evaluate_patch_external(
        task,
        src_workspace=src_ws,
        candidate_image_id=ws_manifest.image_id,
        patch_text=patch_text,
        eval_dir=run_dir / "eval",
        eval_run_id=eval_run_id,
    )
    (run_dir / "eval_report.json").write_text(json.dumps(eval_res, indent=2) + "\n", encoding="utf-8")

    # Parse tool trace events
    shell_events = []
    if trace_path.is_file():
        for line in trace_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            ev = json.loads(line)
            if ev.get("event_type") == "container_shell_exec":
                shell_events.append(ev)
    metrics = analyze_tool_trace(shell_events)

    rec = {
        "protocol_version": pv,
        "config_digest": cfg_digest,
        "experiment": "exp3_controlled_downstream",
        "route": "controlled_downstream",
        "task_id": task_id,
        "split": task["split"],
        "repository": task["repository"],
        "upstream_commit": task["upstream_commit"],
        "base_commit": base_commit,
        "group": group,
        "model": model_cfg["model_name"],
        "api_host": model_cfg["api_host"],
        "repeat": repeat,
        "attempt": attempt_num,
        "run_dir": str(run_dir),
        "timestamp": datetime.now(UTC).isoformat(),
        "eval_run_id": eval_run_id,
        "eval_status": eval_res["eval_status"],
        "resolved": bool(eval_res["resolved"]),
        "patch_bytes": len(patch_text.encode("utf-8")),
        "model_calls": wrapped_llm.model_calls,
        "prompt_tokens": wrapped_llm.prompt_tokens,
        "completion_tokens": wrapped_llm.completion_tokens,
        "total_tokens": (
            None
            if (wrapped_llm.prompt_tokens is None or wrapped_llm.completion_tokens is None)
            else wrapped_llm.prompt_tokens + wrapped_llm.completion_tokens
        ),
        "duration_s": duration_s,
        "budget_hit": wrapped_llm.budget_hit,
        "agent_error": agent_error,
        **metrics,
    }
    DOWNSTREAM_JSONL.parent.mkdir(parents=True, exist_ok=True)
    with DOWNSTREAM_JSONL.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return rec


def summarize_downstream(records: list[dict], out_dir: Path = PROCESSED) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    test_recs = [r for r in records if r.get("split") == "test"]
    latest: dict[tuple, dict] = {}
    for r in test_recs:
        k = (r["task_id"], r["group"], r.get("repeat", 1))
        prev = latest.get(k)
        if prev is None or str(r.get("timestamp", "")) >= str(prev.get("timestamp", "")):
            latest[k] = r
    canonical = sorted(latest.values(), key=lambda x: (x["task_id"], x["group"]))

    summary_rows = []
    for grp in ("raw", "env_ready", "repoready"):
        items = [r for r in canonical if r["group"] == grp]
        if not items:
            continue
        n = len(items)
        resolved = sum(1 for x in items if x.get("resolved"))
        eval_errs = sum(1 for x in items if x.get("eval_status") == "EVAL_ERROR")
        toks = [int(x["total_tokens"]) for x in items if x.get("total_tokens") is not None]
        durs = [float(x["duration_s"]) for x in items]
        tcalls = [int(x["tool_calls"]) for x in items]
        ecalls = [int(x["env_setup_calls"]) for x in items]
        ft_vals = [
            int(x["steps_to_first_test_run"]) for x in items if x.get("steps_to_first_test_run") is not None
        ]
        ft_cens = sum(1 for x in items if x.get("first_test_run_censored"))
        fg_vals = [int(x["steps_to_first_green"]) for x in items if x.get("steps_to_first_green") is not None]
        fg_cens = sum(1 for x in items if x.get("first_green_censored"))
        summary_rows.append(
            {
                "group": grp,
                "n": n,
                "resolved": resolved,
                "eval_errors": eval_errs,
                "total_tokens": sum(toks),
                "median_tokens": round(statistics.median(toks), 1) if toks else 0.0,
                "median_duration_s": round(statistics.median(durs), 2) if durs else 0.0,
                "median_tool_calls": round(statistics.median(tcalls), 1) if tcalls else 0.0,
                "total_env_setup_calls": sum(ecalls),
                "median_steps_to_first_test": round(statistics.median(ft_vals), 1) if ft_vals else None,
                "first_test_censored": ft_cens,
                "median_steps_to_first_green": round(statistics.median(fg_vals), 1) if fg_vals else None,
                "first_green_censored": fg_cens,
            }
        )

    if summary_rows:
        with (out_dir / "exp3_summary.csv").open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
            w.writeheader()
            w.writerows(summary_rows)
    if canonical:
        fields = [
            "task_id",
            "repository",
            "group",
            "resolved",
            "eval_status",
            "total_tokens",
            "duration_s",
            "tool_calls",
            "env_setup_calls",
            "steps_to_first_test_run",
            "first_test_run_censored",
            "steps_to_first_green",
            "first_green_censored",
            "model_calls",
            "patch_bytes",
            "eval_run_id",
        ]
        with (out_dir / "exp3_matrix.csv").open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            for r in canonical:
                w.writerow({k: r.get(k) for k in fields})

    return {"summary": summary_rows, "canonical": canonical}


def main() -> None:
    load_model_environment()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--split", choices=["dev", "test"], default="test")
    parser.add_argument(
        "--groups",
        nargs="+",
        choices=["raw", "env_ready", "repoready"],
        default=["raw", "env_ready", "repoready"],
    )
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--rotate-seed", type=int, default=20261212)
    parser.add_argument("--summarize-only", action="store_true")
    args = parser.parse_args()

    if args.summarize_only:
        recs = (
            [
                json.loads(line)
                for line in DOWNSTREAM_JSONL.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            if DOWNSTREAM_JSONL.is_file()
            else []
        )
        res = summarize_downstream(recs)
        print(json.dumps(res["summary"], indent=2))
        return

    cfg, cfg_digest = load_config(args.config)
    tasks = [t for t in load_manifest() if t.get("split") == args.split]
    rng = random.Random(args.rotate_seed)

    for task in tasks:
        order = list(args.groups)
        if len(order) > 1:
            rng.shuffle(order)
        for grp in order:
            # Check combined budget across P0 + P1 before every paid run
            p0_runs = (
                [
                    json.loads(line)
                    for line in RUNS_JSONL.read_text(encoding="utf-8").splitlines()
                    if line.strip()
                ]
                if RUNS_JSONL.is_file()
                else []
            )
            p1_runs = (
                [
                    json.loads(line)
                    for line in DOWNSTREAM_JSONL.read_text(encoding="utf-8").splitlines()
                    if line.strip()
                ]
                if DOWNSTREAM_JSONL.is_file()
                else []
            )
            bcfg = cfg["budget"]
            bsum = summarize_budget(
                p0_runs + p1_runs,
                max_paid_tokens=bcfg["paid_cap_tokens"],
                extra_historical_tokens=int(bcfg.get("extra_historical_tokens", 0)),
                acknowledged_unknown_run_dirs=set(bcfg.get("acknowledged_unknown_run_dirs", [])),
            )
            ok, reason = can_afford_batch(80000, bsum)
            if not ok:
                print(f"[BUDGET STOP] {reason}")
                return
            print(f"[EXP3] {task['task_id']} | {grp} | r{args.repeat}")
            rec = run_downstream_task(cfg, cfg_digest, task, grp, repeat=args.repeat)
            print(
                f"  -> resolved={rec['resolved']} eval={rec['eval_status']} "
                f"tok={rec['total_tokens']} calls={rec['tool_calls']} "
                f"env_setup={rec['env_setup_calls']} first_test={rec['steps_to_first_test_run']} "
                f"dur={rec['duration_s']}s"
            )

    all_p1 = (
        [
            json.loads(line)
            for line in DOWNSTREAM_JSONL.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if DOWNSTREAM_JSONL.is_file()
        else []
    )
    summarize_downstream(all_p1)


if __name__ == "__main__":
    main()
