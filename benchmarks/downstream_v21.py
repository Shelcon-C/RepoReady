"""RepoReady v2.1 Leak-Free Downstream Coding Agent Harness & Two-Factor Ablation Runner.

Supports 4 arms:
  - raw:                  base python:3.12-slim-bookworm image, no AGENTS.md
  - env_ready:            RepoReady built candidate_image_id, no AGENTS.md
  - repoready_workspace:  RepoReady built candidate_image_id + AGENTS.md
  - context_only:         base python:3.12-slim-bookworm image + AGENTS.md

Leakage controls:
  1. Single-commit git history (mutations applied BEFORE git init; rev-list --count HEAD == 1).
  2. Strict PYTHONPATH precedence + runtime import-provenance assertion in hidden tests.
  3. Isolated external evaluation in fresh offline container (hidden test + regression suite).
  4. Independent v2.1 campaign token ledger with a soft preflight threshold & resumable execution.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import shutil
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

from repoready.container_shell import ContainerBashTool, ContainerShell  # noqa: E402
from repoready.model_config import load_model_environment  # noqa: E402
from repoready.schemas import WorkspaceManifest  # noqa: E402

BENCH_ROOT = _REPO_ROOT / "benchmarks"
RAW_V21_ROOT = BENCH_ROOT / "results" / "raw" / "v2.1"
PREP_ROOT = _REPO_ROOT / ".repoready" / "v21_downstream_prep"
DEFAULT_MANIFEST = BENCH_ROOT / "datasets" / "v2.1_downstream" / "manifest.jsonl"
DEFAULT_LEDGER = RAW_V21_ROOT / "downstream_ledger.jsonl"

VALID_GROUPS = ("raw", "env_ready", "repoready_workspace", "context_only")

ENV_SETUP_RE = re.compile(
    r"\b(pip3?\s+install|python3?\s+-m\s+(pip\s+install|venv|ensurepip)|"
    r"virtualenv|apt-get|conda|poetry|pdm|uv\s+pip|setuptools)\b",
    re.IGNORECASE,
)
TEST_CMD_RE = re.compile(r"\b(pytest|py\.test|python3?\s+-m\s+(pytest|unittest))\b", re.IGNORECASE)
ENV_ERROR_RE = re.compile(
    r"(ModuleNotFoundError|ImportError|No module named|command not found|"
    r"pytest: not found|No such file or directory.*pytest|PermissionError.*site-packages)",
    re.IGNORECASE,
)


def _git(cwd: Path, *args: str) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    env["GIT_AUTHOR_NAME"] = "RepoReady Bench"
    env["GIT_AUTHOR_EMAIL"] = "bench@repoready.local"
    env["GIT_COMMITTER_NAME"] = "RepoReady Bench"
    env["GIT_COMMITTER_EMAIL"] = "bench@repoready.local"
    return subprocess.run(["git", *args], cwd=cwd, env=env, capture_output=True, text=True, check=False)


def load_manifest(path: Path = DEFAULT_MANIFEST) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def find_prep_workspace(repo_key: str, prep_root: Path = PREP_ROOT) -> tuple[Path, WorkspaceManifest, dict]:
    repo_prep_dir = prep_root / repo_key
    candidates = sorted(repo_prep_dir.glob("*/workspace"))
    if not candidates:
        raise FileNotFoundError(f"No prepared RepoReady workspace for {repo_key} under {prep_root}")
    ws = candidates[-1]
    manifest = WorkspaceManifest.model_validate_json(
        (ws / ".repoready/manifest.json").read_text(encoding="utf-8")
    )
    onboard_meta = {}
    stdout_json = repo_prep_dir / "onboard_stdout.json"
    if stdout_json.is_file() and stdout_json.stat().st_size > 0:
        onboard_meta = json.loads(stdout_json.read_text(encoding="utf-8"))
    if "total_duration_s" not in onboard_meta:
        onboard_meta = json.loads((ws.parent / "result.json").read_text())
    return ws, manifest, onboard_meta


def _task_mutations(task: dict) -> list[dict]:
    if "mutations" in task and task["mutations"]:
        return list(task["mutations"])
    return [{"rel_path": task["src_rel_path"], "old": task["target_old"], "new": task["target_new"]}]


def prepare_task_repo_leakfree(
    task: dict, src_workspace: Path, dest_repo: Path, *, apply_mutations: bool = True
) -> str:
    """Create isolated single-commit git repo copy with mutations applied BEFORE git init."""
    if dest_repo.exists():
        shutil.rmtree(dest_repo)
    shutil.copytree(
        src_workspace,
        dest_repo,
        ignore=shutil.ignore_patterns(
            ".repoready", "AGENTS.md", ".git", "__pycache__", "*.pyc", ".pytest_cache"
        ),
    )

    if apply_mutations:
        for mut in _task_mutations(task):
            target_file = dest_repo / mut["rel_path"]
            original = target_file.read_text(encoding="utf-8")
            if mut["old"] not in original:
                raise ValueError(f"Mutation old snippet not found in {target_file}")
            mutated = original.replace(mut["old"], mut["new"], 1)
            target_file.write_text(mutated, encoding="utf-8")

    # Ensure world-writable for UID 10001 inside container
    for p in [dest_repo, *dest_repo.rglob("*")]:
        try:
            mode = p.stat().st_mode
            os.chmod(p, mode | (0o777 if p.is_dir() else 0o666))
        except OSError:
            pass

    for cmd in (("init", "-q"), ("add", "-A"), ("commit", "-q", "-m", "initial repository snapshot")):
        res = _git(dest_repo, *cmd)
        if res.returncode != 0:
            raise RuntimeError(f"git {cmd} failed: {res.stderr}")

    # Guarantee zero git-history leak: exactly 1 commit
    cnt = int(_git(dest_repo, "rev-list", "--count", "HEAD").stdout.strip())
    if cnt != 1:
        raise RuntimeError(f"Leakage check failed: expected 1 git commit, found {cnt}")

    return _git(dest_repo, "rev-parse", "HEAD").stdout.strip()


def make_gold_patch(task: dict, src_workspace: Path, tmp_dir: Path) -> str:
    """Generate exact gold unified diff from buggy single-commit repo to clean upstream files."""
    repo_dir = tmp_dir / "gold_repo"
    base_sha = prepare_task_repo_leakfree(task, src_workspace, repo_dir, apply_mutations=True)
    for mut in _task_mutations(task):
        target_file = repo_dir / mut["rel_path"]
        cur = target_file.read_text(encoding="utf-8")
        if mut["new"] not in cur:
            raise ValueError(f"Mutation new snippet not found in {target_file}")
        target_file.write_text(cur.replace(mut["new"], mut["old"], 1), encoding="utf-8")
    return export_patch(repo_dir, base_sha)


def export_patch(repo_dir: Path, base_commit: str) -> str:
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


def sanitize_candidate_image(
    repo_key: str, candidate_image_id: str, import_name: str, dist_name: str | None = None
) -> str:
    """Remove the installed target and point the venv at the mounted source."""
    short_id = candidate_image_id.split(":")[-1][:12]
    tag = f"repoready-ds-clean:{repo_key}-{short_id}"
    chk = subprocess.run(["docker", "image", "inspect", tag], capture_output=True)
    if chk.returncode == 0:
        return tag

    dname = (dist_name or import_name).replace("-", "_")
    names_list = sorted({import_name, dname, import_name.lower(), dname.lower()})
    py_oneliner = (
        "import glob, os, shutil; "
        "sp = glob.glob('/workspace/state/venv/lib/python*/site-packages'); "
        f"names = {names_list!r}; "
        "[shutil.rmtree(p, ignore_errors=True) if os.path.isdir(p) else os.remove(p) "
        " for d in sp for n in names "
        " for p in glob.glob(os.path.join(d, n)) + glob.glob(os.path.join(d, n + '.py')) "
        " + glob.glob(os.path.join(d, n + '-*.dist-info')) + glob.glob(os.path.join(d, n + '-*.egg-info'))]; "
        "[open(os.path.join(d, '_repoready_editable.pth'), 'w').write("
        "'/workspace/repository/src\\n/workspace/repository\\n') for d in sp]"
    )
    dockerfile = "\n".join(
        [
            f"FROM {candidate_image_id}",
            "USER root",
            f'RUN python3 -c "{py_oneliner}"',
            "USER 10001:10001",
            "",
        ]
    )
    res = subprocess.run(
        ["docker", "build", "-q", "-t", tag, "-"],
        input=dockerfile,
        text=True,
        capture_output=True,
        check=False,
    )
    if res.returncode != 0:
        raise RuntimeError(f"Failed to sanitize image {candidate_image_id} for {repo_key}: {res.stderr}")
    return tag


def build_group_spec(
    group: str,
    *,
    workspace_dir: Path,
    candidate_image_id: str,
    base_image: str = "python:3.12-slim-bookworm",
    agents_md_text: str = "",
    pip_index_url: str = "https://pypi.tuna.tsinghua.edu.cn/simple",
) -> dict:
    if group not in VALID_GROUPS:
        raise ValueError(f"Unsupported group: {group}")
    use_env = group in {"env_ready", "repoready_workspace"}
    use_ctx = group in {"repoready_workspace", "context_only"}
    extra_env = {
        "PIP_INDEX_URL": pip_index_url,
        "PYTHONPATH": "/workspace/repository/src:/workspace/repository",
        "PIP_CACHE_DIR": "/tmp/pip_cache",
        "HOME": "/tmp",
    }
    if not use_env:
        # Allow UID 10001 to pip install --user cleanly in raw / context_only without root permission walls
        extra_env["PYTHONUSERBASE"] = "/tmp/pyuser"
        extra_env["PATH"] = "/tmp/pyuser/bin:/usr/local/bin:/usr/bin:/bin"
    return {
        "group": group,
        "workspace_dir": str(workspace_dir),
        "image": candidate_image_id if use_env else base_image,
        "user": "10001:10001",
        "network": True,
        "memory_mb": 2048,
        "cpus": 2.0,
        "pids": 256,
        "extra_env": extra_env,
        "context_block": agents_md_text.strip() if use_ctx else "",
        "delivered_artifacts": (
            (["candidate_image"] if use_env else []) + (["AGENTS.md"] if use_ctx else [])
        ),
    }


def analyze_tool_trace(events: list[dict], target_files: list[str]) -> dict:
    tool_calls = len(events)
    env_setup_calls = 0
    env_error_count = 0
    invalid_cmd_count = 0
    first_test_run: int | None = None
    time_to_first_test_run_s: float | None = None
    first_green: int | None = None
    first_target_file_step: int | None = None
    elapsed_acc = 0.0

    for idx, ev in enumerate(events, start=1):
        cmd = str(ev.get("command") or "")
        ec = ev.get("exit_code")
        dur = float(ev.get("duration_s") or 0.0)
        elapsed_acc += dur
        out = f"{ev.get('stdout_preview', '')}\n{ev.get('stderr_preview', '')}"

        if ENV_SETUP_RE.search(cmd):
            env_setup_calls += 1
        if ec not in (0, None) and ENV_ERROR_RE.search(out):
            env_error_count += 1
        if ec == 127 or "command not found" in out.lower():
            invalid_cmd_count += 1
        if first_target_file_step is None and any(tf in cmd for tf in target_files):
            first_target_file_step = idx

        has_test_output = bool(
            re.search(r"\b\d+\s+(passed|failed|error|errors|skipped)\b", out)
            or re.search(r"Ran [1-9]\d* tests? in", out)
            or "collected " in out
        )
        if TEST_CMD_RE.search(cmd) and has_test_output:
            if first_test_run is None:
                first_test_run = idx
                time_to_first_test_run_s = round(elapsed_acc, 3)
            if ec == 0 and first_green is None:
                first_green = idx

    return {
        "tool_calls": tool_calls,
        "env_setup_calls": env_setup_calls,
        "env_error_count": env_error_count,
        "invalid_cmd_count": invalid_cmd_count,
        "steps_to_first_test_run": first_test_run,
        "time_to_first_test_run_s": time_to_first_test_run_s,
        "steps_to_first_green": first_green,
        "first_target_file_step": first_target_file_step,
    }


def _provenance_preamble(import_name: str) -> str:
    return (
        "def test__repoready_import_provenance():\n"
        f"    import importlib, pathlib\n"
        f"    mod = importlib.import_module({import_name!r})\n"
        "    mod_path = pathlib.Path(mod.__file__).resolve()\n"
        "    assert mod_path.is_relative_to('/workspace/repository'), (\n"
        "        f'LEAKAGE: imported {mod_path} outside /workspace/repository'\n"
        "    )\n\n"
    )


def evaluate_patch_external_strict(
    task: dict,
    *,
    src_workspace: Path,
    candidate_image_id: str,
    patch_text: str,
    eval_dir: Path,
    eval_run_id: str,
    run_regression: bool = True,
) -> dict:
    """Strictly evaluate patch in fresh offline container: import provenance + hidden test + regression."""
    try:
        clean_repo = eval_dir / "clean_repo"
        prepare_task_repo_leakfree(task, src_workspace, clean_repo, apply_mutations=True)
        if patch_text.strip():
            patch_file = eval_dir / "agent.patch"
            patch_file.write_text(patch_text, encoding="utf-8")
            apply_res = _git(clean_repo, "apply", "--whitespace=nowarn", str(patch_file))
            if apply_res.returncode != 0:
                return {
                    "eval_run_id": eval_run_id,
                    "eval_status": "PATCH_APPLY_FAILED",
                    "hidden_passed": False,
                    "regression_passed": False,
                    "resolved": False,
                    "exit_code": apply_res.returncode,
                    "stderr": apply_res.stderr[:1000],
                }

        hidden_path = clean_repo / task["hidden_test_rel_path"]
        hidden_path.parent.mkdir(parents=True, exist_ok=True)
        full_hidden_code = _provenance_preamble(task["import_name"]) + task["hidden_test_code"]
        hidden_path.write_text(full_hidden_code, encoding="utf-8")
        for p in (hidden_path.parent, hidden_path):
            os.chmod(p, 0o777 if p.is_dir() else 0o666)

        with ContainerShell(
            clean_repo,
            candidate_image_id,
            network=False,
            timeout=120,
            user="10001:10001",
            extra_env={"PYTHONPATH": "/workspace/repository/src:/workspace/repository"},
            task_id=f"eval-{eval_run_id}",
        ) as shell:
            h_res = shell.run(
                f"pytest -v --tb=short --color=no -o cache_dir=/tmp/pytest_cache "
                f"{task['hidden_test_rel_path']}",
                timeout=90,
            )
            (eval_dir / "hidden.json").write_text(json.dumps(h_res, indent=2))
            hidden_passed = h_res.get("exit_code") == 0
            reg_passed = True
            reg_ec = 0
            reg_tail = ""
            if run_regression and hidden_passed and task.get("regression_test_cmd"):
                r_res = shell.run(task["regression_test_cmd"], timeout=120)
                (eval_dir / "regression.json").write_text(json.dumps(r_res, indent=2))
                reg_ec = r_res.get("exit_code")
                reg_passed = reg_ec == 0
                reg_tail = (r_res.get("stdout", "") + "\n" + r_res.get("stderr", ""))[-600:]
            elif run_regression and not hidden_passed:
                reg_passed = False
                reg_ec = None

        return {
            "eval_run_id": eval_run_id,
            "eval_status": "EVALUATED",
            "hidden_passed": hidden_passed,
            "regression_passed": reg_passed,
            "resolved": bool(hidden_passed and reg_passed),
            "exit_code": h_res.get("exit_code"),
            "regression_exit_code": reg_ec,
            "stdout": h_res.get("stdout", "")[:1000],
            "stderr": h_res.get("stderr", "")[:1000],
            "regression_tail": reg_tail,
        }
    except Exception as exc:
        return {
            "eval_run_id": eval_run_id,
            "eval_status": "EVAL_ERROR",
            "hidden_passed": False,
            "regression_passed": False,
            "resolved": False,
            "exit_code": None,
            "stderr": str(exc)[:1000],
        }


def verify_task_leakfree_and_discriminative(task: dict, tmp_root: Path) -> dict:
    """Verify all 5 leak-free & discriminative criteria before freezing a task."""
    tid = task["task_id"]
    src_ws, ws_manifest, _ = find_prep_workspace(task["repo_key"])
    clean_image_id = sanitize_candidate_image(
        task["repo_key"], ws_manifest.image_id, task["import_name"], task.get("dist_name")
    )
    agents_md = (src_ws / "AGENTS.md").read_text(encoding="utf-8")
    tdir = tmp_root / tid
    tdir.mkdir(parents=True, exist_ok=False)

    # Check 1: AGENTS.md does not mention hidden test or target_old verbatim
    muts = _task_mutations(task)
    agents_clean = task["hidden_test_rel_path"] not in agents_md
    for m in muts:
        if len(m["old"].strip()) >= 24 and m["old"].strip() in agents_md:
            agents_clean = False

    # Check 2: Baseline buggy repo FAILS hidden test (and proves import provenance)
    base_eval = evaluate_patch_external_strict(
        task,
        src_workspace=src_ws,
        candidate_image_id=clean_image_id,
        patch_text="",
        eval_dir=tdir / "baseline",
        eval_run_id=f"verify-base-{tid}",
        run_regression=False,
    )

    def output(kind):
        path = tdir / kind / "hidden.json"
        return json.loads(path.read_text())["stdout"] if path.exists() else ""

    base = output("baseline")
    provenance = "::test__repoready_import_provenance PASSED"
    baseline_fails_cleanly = (
        base_eval["eval_status"] == "EVALUATED"
        and base_eval["exit_code"] == 1
        and provenance in base
        and re.search(r"::test\S* FAILED", base) is not None
        and not re.search(r"\b\d+ errors?\b", base)
        and "LEAKAGE:" not in (base_eval.get("stdout", "") + base_eval.get("stderr", ""))
    )

    # Check 3: Gold patch PASSES hidden test AND PASSES regression test
    gold_patch = make_gold_patch(task, src_ws, tdir)
    gold_eval = evaluate_patch_external_strict(
        task,
        src_workspace=src_ws,
        candidate_image_id=clean_image_id,
        patch_text=gold_patch,
        eval_dir=tdir / "gold",
        eval_run_id=f"verify-gold-{tid}",
        run_regression=True,
    )
    gold_passes = bool(
        gold_eval["resolved"] and provenance in output("gold") and (tdir / "gold/regression.json").exists()
    )
    probe = subprocess.run(
        [
            "docker",
            "run",
            "--rm",
            "--network=none",
            "--tmpfs",
            "/workspace/repository:ro",
            "--entrypoint",
            "/workspace/state/venv/bin/python",
            clean_image_id,
            "-I",
            "-c",
            "import importlib.util as u,site,pathlib,sys; "
            "assert u.find_spec(sys.argv[1]) is None; "
            "assert any('/workspace/repository' in f.read_text().splitlines() "
            "for d in site.getsitepackages() if (f:=pathlib.Path(d)/'_repoready_editable.pth').exists())",
            task["import_name"],
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    (tdir / "probe.log").write_text(probe.stdout + probe.stderr)
    image_clean = probe.returncode == 0

    ok = bool(image_clean and agents_clean and baseline_fails_cleanly and gold_passes)
    return {
        "task_id": tid,
        "repo_key": task["repo_key"],
        "ok": ok,
        "agents_clean": agents_clean,
        "image_clean": image_clean,
        "single_commit": base_eval["eval_status"] == "EVALUATED" and gold_eval["eval_status"] == "EVALUATED",
        "import_provenance": provenance in base and provenance in output("gold"),
        "baseline_fails_cleanly": baseline_fails_cleanly,
        "baseline_exit_code": base_eval.get("exit_code"),
        "gold_hidden_passed": gold_eval.get("hidden_passed"),
        "gold_regression_passed": gold_eval.get("regression_passed"),
        "gold_eval_stderr": (gold_eval.get("stderr") or gold_eval.get("regression_tail", ""))[:300],
    }


class _BudgetedLLM:
    """Wrapper around CoreCoder LLM with usage tracking, transient retry, and hard call/time caps."""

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
        last_exc = None
        resp = None
        for attempt in range(3):
            try:
                resp = self._inner.chat(
                    messages=messages, tools=tools, on_token=on_token, on_reasoning=on_reasoning
                )
                break
            except Exception as exc:
                last_exc = exc
                if attempt < 2 and time.monotonic() < self.deadline - 5:
                    time.sleep(2.0 * (attempt + 1))
                else:
                    raise
        if resp is None:
            raise last_exc  # pragma: no cover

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
    def __init__(self, shell: ContainerShell, *, max_tool_calls: int):
        super().__init__(shell)
        self.max_tool_calls = max_tool_calls
        self.calls = 0

    def execute(self, command: str = "", timeout: int | None = None, **kwargs) -> str:
        if self.calls >= self.max_tool_calls:
            return "exit_code: 125\nstderr: Tool call budget exceeded. Summarize and stop."
        self.calls += 1
        return super().execute(command=command, timeout=timeout)


def _ledger_spent(ledger_path: Path) -> int:
    if not ledger_path.is_file():
        return 0
    total = 0
    for line in ledger_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if rec.get("unknown_usage") or type(rec.get("total_tokens")) is not int or rec["total_tokens"] < 0:
            raise ValueError("Invalid or unknown historical usage")
        total += rec["total_tokens"]
    return total


def _append_jsonl(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(payload, ensure_ascii=False) + "\n")


def run_downstream_cell(
    *,
    batch_id: str,
    task: dict,
    group: str,
    repeat: int,
    model_name: str,
    temperature: float,
    max_model_calls: int,
    max_tool_calls: int,
    max_context_tokens: int,
    max_output_tokens: int,
    timeout_s: int,
    pip_index_url: str,
    ledger_path: Path,
) -> dict:
    from corecoder import LLM, Agent

    task_id = task["task_id"]
    run_dir = RAW_V21_ROOT / batch_id / task_id / group / f"r{repeat}"
    if run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    repo_dir = run_dir / "repo"
    trace_path = run_dir / "downstream_trace.jsonl"

    src_ws, ws_manifest, onboard_meta = find_prep_workspace(task["repo_key"])
    clean_image_id = sanitize_candidate_image(
        task["repo_key"], ws_manifest.image_id, task["import_name"], task.get("dist_name")
    )
    agents_md_text = (src_ws / "AGENTS.md").read_text(encoding="utf-8")
    base_commit = prepare_task_repo_leakfree(task, src_ws, repo_dir, apply_mutations=True)

    spec = build_group_spec(
        group,
        workspace_dir=repo_dir,
        candidate_image_id=clean_image_id,
        agents_md_text=agents_md_text,
        pip_index_url=pip_index_url,
    )
    (run_dir / "input_manifest.json").write_text(
        json.dumps(
            {
                "batch_id": batch_id,
                "task_id": task_id,
                "repo_key": task["repo_key"],
                "group": group,
                "repeat": repeat,
                "base_commit": base_commit,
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
        raise ValueError("OPENAI_API_KEY is required")

    inner_llm = LLM(
        model=model_name,
        api_key=key,
        base_url=os.environ.get("OPENAI_BASE_URL"),
        temperature=temperature,
        max_tokens=max_output_tokens,
    )
    t0 = time.monotonic()
    deadline = t0 + float(timeout_s)
    wrapped_llm = _BudgetedLLM(
        inner_llm,
        max_model_calls=max_model_calls,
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
        task_id=f"ds21-{task_id}-{group}-r{repeat}",
    ) as shell:
        bash_tool = _BudgetedBashTool(shell, max_tool_calls=max_tool_calls)
        agent = Agent(
            llm=wrapped_llm,
            tools=[bash_tool],
            max_context_tokens=max_context_tokens,
            max_rounds=max_model_calls,
        )
        # Preserve the default system prompt actually used in the frozen runs.
        try:
            final_response = agent.chat(user_prompt)
        except Exception as exc:
            agent_error = str(exc)

    duration_s = round(time.monotonic() - t0, 3)
    (run_dir / "agent_response.txt").write_text(final_response or "", encoding="utf-8")

    patch_text = export_patch(repo_dir, base_commit)
    (run_dir / "exported.patch").write_text(patch_text, encoding="utf-8")
    patch_sha = hashlib.sha256(patch_text.encode("utf-8")).hexdigest()[:12]
    eval_run_id = f"{task_id}-{group}-r{repeat}-{patch_sha}"

    eval_res = evaluate_patch_external_strict(
        task,
        src_workspace=src_ws,
        candidate_image_id=clean_image_id,
        patch_text=patch_text,
        eval_dir=run_dir / "eval",
        eval_run_id=eval_run_id,
        run_regression=True,
    )
    (run_dir / "eval_report.json").write_text(json.dumps(eval_res, indent=2) + "\n", encoding="utf-8")

    shell_events = []
    if trace_path.is_file():
        for line in trace_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            ev = json.loads(line)
            if ev.get("event_type") == "container_shell_exec":
                shell_events.append(ev)

    target_files = [m["rel_path"] for m in _task_mutations(task)]
    trace_stats = analyze_tool_trace(shell_events, target_files)

    pt = wrapped_llm.prompt_tokens
    ct = wrapped_llm.completion_tokens
    total_tok = None if (pt is None or ct is None) else int(pt) + int(ct)
    upstream_dur = float(onboard_meta["total_duration_s"]) if group != "raw" else 0.0
    upstream_tok = int(onboard_meta.get("prompt_tokens") or 0) + int(
        onboard_meta.get("completion_tokens") or 0
    )

    record = {
        "batch_id": batch_id,
        "timestamp": datetime.now(UTC).isoformat(),
        "status": "COMPLETED" if agent_error is None else "AGENT_ERROR",
        "task_id": task_id,
        "repo_key": task["repo_key"],
        "repository": task["repository"],
        "category": task.get("category", "bugfix"),
        "difficulty": task.get("difficulty", "medium"),
        "group": group,
        "repeat": repeat,
        "model_name": model_name,
        "hidden_passed": bool(eval_res["hidden_passed"]),
        "regression_passed": bool(eval_res["regression_passed"]),
        "resolved": bool(eval_res["resolved"]),
        "eval_status": eval_res["eval_status"],
        "patch_nonempty": bool(patch_text.strip()),
        "patch_lines": len(patch_text.splitlines()),
        "model_calls": wrapped_llm.model_calls,
        "prompt_tokens": pt,
        "completion_tokens": ct,
        "total_tokens": total_tok,
        "unknown_usage": wrapped_llm.unknown_usage,
        "budget_hit": wrapped_llm.budget_hit,
        "duration_s": duration_s,
        "upstream_prep_duration_s": upstream_dur,
        "upstream_prep_tokens": upstream_tok,
        "e2e_duration_s": round(duration_s + (upstream_dur if group != "raw" else 0.0), 3),
        "e2e_total_tokens": (
            None if total_tok is None else total_tok + (upstream_tok if group != "raw" else 0)
        ),
        "agent_error": agent_error,
        "run_dir": str(run_dir),
        **trace_stats,
    }
    (run_dir / "result.json").write_text(
        json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    _append_jsonl(
        ledger_path,
        {
            "timestamp": record["timestamp"],
            "batch_id": batch_id,
            "task_id": task_id,
            "group": group,
            "repeat": repeat,
            "model_name": model_name,
            "model_calls": wrapped_llm.model_calls,
            "prompt_tokens": pt,
            "completion_tokens": ct,
            "total_tokens": total_tok or 0,
            "unknown_usage": wrapped_llm.unknown_usage,
        },
    )
    return record


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--batch", default="downstream_main_20261214")
    parser.add_argument("--groups", default="raw,env_ready,repoready_workspace")
    parser.add_argument("--tasks", default="", help="Comma-separated task_ids filter")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--start-repeat", type=int, default=1)
    parser.add_argument("--seed", type=int, default=20261214)
    parser.add_argument("--max-tokens", type=int, default=3_500_000, help="Soft between-cell stop threshold")
    parser.add_argument("--model", default="glm-4.5-air")
    parser.add_argument("--max-model-calls", type=int, default=14)
    parser.add_argument("--max-tool-calls", type=int, default=22)
    parser.add_argument("--max-context-tokens", type=int, default=16384)
    parser.add_argument("--max-output-tokens", type=int, default=2048)
    parser.add_argument("--timeout-s", type=int, default=300)
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--verification-output", type=Path)
    parser.add_argument("--allow-paid", action="store_true")
    args = parser.parse_args(argv)
    if not args.verify_only and not args.allow_paid:
        parser.error("Model execution disabled without --allow-paid")

    tasks = load_manifest(args.manifest)
    if args.tasks.strip():
        wanted = {t.strip() for t in args.tasks.split(",") if t.strip()}
        tasks = [t for t in tasks if t["task_id"] in wanted]

    if args.verify_only:
        if not tasks or (args.tasks.strip() and {t["task_id"] for t in tasks} != wanted):
            parser.error("No tasks or unknown task id")
        tmp_root = (
            args.verification_output or (_REPO_ROOT / ".repoready/acceptance" / f"v21-{time.time_ns()}")
        ).resolve()
        tmp_root.mkdir(parents=True, exist_ok=False)
        print(tmp_root)
        all_ok = True
        reports = []
        for t in tasks:
            rep = verify_task_leakfree_and_discriminative(t, tmp_root)
            reports.append(rep)
            status = "PASS" if rep["ok"] else "FAIL"
            print(
                f"[{status}] {rep['task_id']} ({rep['repo_key']}) "
                f"agents_clean={rep['agents_clean']} base_fail={rep['baseline_fails_cleanly']}"
                f"(ec={rep['baseline_exit_code']}) "
                f"gold_hid={rep['gold_hidden_passed']} gold_reg={rep['gold_regression_passed']}",
                flush=True,
            )
            if not rep["ok"]:
                all_ok = False
                if rep["gold_eval_stderr"]:
                    print(f"    detail: {rep['gold_eval_stderr']}", flush=True)
        out = tmp_root / "task_verification.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(reports, indent=2) + "\n", encoding="utf-8")
        return 0 if all_ok else 1

    load_model_environment()
    groups = [g.strip() for g in args.groups.split(",") if g.strip()]
    for g in groups:
        if g not in VALID_GROUPS:
            raise ValueError(f"Invalid group: {g}")

    batch_dir = RAW_V21_ROOT / args.batch
    batch_dir.mkdir(parents=True, exist_ok=True)
    results_path = batch_dir / "results.jsonl"
    completed_keys: set[tuple[str, str, int]] = set()
    if results_path.is_file():
        for line in results_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("status") == "COMPLETED":
                completed_keys.add((r["task_id"], r["group"], int(r["repeat"])))

    rng = random.Random(args.seed)
    schedule: list[tuple[dict, str, int]] = []
    for rep in range(args.start_repeat, args.start_repeat + args.repeats):
        for t in tasks:
            g_order = list(groups)
            rng.shuffle(g_order)
            for g in g_order:
                schedule.append((t, g, rep))

    print(
        f"[DOWNSTREAM v2.1] batch={args.batch} scheduled={len(schedule)} "
        f"already_done={len(completed_keys)} ledger_spent={_ledger_spent(DEFAULT_LEDGER)}/{args.max_tokens}",
        flush=True,
    )

    for t, g, rep in schedule:
        key = (t["task_id"], g, rep)
        if key in completed_keys:
            print(f"[SKIP] {t['task_id']} | {g} | r{rep}", flush=True)
            continue
        spent = _ledger_spent(DEFAULT_LEDGER)
        estimated_cell = args.max_model_calls * (args.max_context_tokens + args.max_output_tokens)
        if spent + estimated_cell > args.max_tokens:
            print(f"[BUDGET STOP] downstream ledger spent={spent} near cap={args.max_tokens}", flush=True)
            return 2
        print(f"[RUN] {t['task_id']} ({t['repo_key']}) | {g} | r{rep}", flush=True)
        rec = run_downstream_cell(
            batch_id=args.batch,
            task=t,
            group=g,
            repeat=rep,
            model_name=args.model,
            temperature=0.0,
            max_model_calls=args.max_model_calls,
            max_tool_calls=args.max_tool_calls,
            max_context_tokens=args.max_context_tokens,
            max_output_tokens=args.max_output_tokens,
            timeout_s=args.timeout_s,
            pip_index_url="https://pypi.tuna.tsinghua.edu.cn/simple",
            ledger_path=DEFAULT_LEDGER,
        )
        _append_jsonl(results_path, rec)
        print(
            f"  -> hid={rec['hidden_passed']} reg={rec['regression_passed']} res={rec['resolved']} "
            f"tok={rec['total_tokens']} calls={rec['model_calls']}/{rec['tool_calls']} "
            f"env_setup={rec['env_setup_calls']} env_err={rec['env_error_count']} "
            f"1st_test={rec['steps_to_first_test_run']} dur={rec['duration_s']}s "
            f"ledger={_ledger_spent(DEFAULT_LEDGER)}",
            flush=True,
        )
        if rec["unknown_usage"]:
            print("[STOP] unknown_usage encountered!", file=sys.stderr)
            return 2

    print(
        f"[DOWNSTREAM v2.1 COMPLETED] batch={args.batch} ledger_spent={_ledger_spent(DEFAULT_LEDGER)}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
