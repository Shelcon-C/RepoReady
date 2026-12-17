"""Unit tests for Phase 05 OnboardingPipeline, SharedBudget, interrupts, and onboard CLI."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from click.testing import CliRunner

from repoready.cli import main as cli_main
from repoready.environment import VENV_PYTHON, BuildResult
from repoready.pipeline import OnboardingConfig, OnboardingPipeline, SharedBudget, onboard_exit_code
from repoready.schemas import CheckResult, VerificationReport
from repoready.verifier import environment_plan_hash, verification_config_hash

IMG = "sha256:" + "3" * 64


def _make_git_repo(tmp_path: Path, name: str = "demo") -> Path:
    repo = tmp_path / name
    (repo / "pkg").mkdir(parents=True)
    (repo / "tests").mkdir()
    (repo / "pyproject.toml").write_text(
        '[build-system]\nrequires=["setuptools"]\nbuild-backend="setuptools.build_meta"\n'
        '[project]\nname="pkg"\nversion="0.1.0"\nrequires-python=">=3.11"\n',
        encoding="utf-8",
    )
    (repo / "pkg" / "__init__.py").write_text("def f():\n    return 1\n", encoding="utf-8")
    (repo / "tests" / "test_pkg.py").write_text("def test_f():\n    assert True\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "init", "-q"], check=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.email", "t@local"], check=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.name", "t"], check=True)
    subprocess.run(["git", "-C", str(repo), "add", "."], check=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-q", "-m", "init"], check=True)
    return repo


class StubVerifier:
    def __init__(self, readiness: str = "READY"):
        self.readiness = readiness

    def verify(self, profile, plan, build_result, config, *, output_dir):
        report = VerificationReport(
            commit_sha=profile.commit_sha,
            image_id=build_result.image_id,
            environment_plan_hash=environment_plan_hash(plan),
            verification_config_hash=verification_config_hash(config),
            readiness=self.readiness,
            checks=[
                CheckResult(
                    name="test_execution",
                    status="PASSED" if self.readiness == "READY" else "FAILED",
                    command=[VENV_PYTHON, "-I", "-m", "pytest", "--", "tests"],
                    exit_code=0 if self.readiness == "READY" else 1,
                )
            ],
            test_summary={
                "collected": 1,
                "tests": 1,
                "passed": 1 if self.readiness == "READY" else 0,
                "failures": 0 if self.readiness == "READY" else 1,
                "errors": 0,
                "skipped": 0,
                "failed_test_ids": [] if self.readiness == "READY" else ["tests.test_pkg::test_f"],
            },
        )
        (output_dir / "verification_report.json").write_text(report.model_dump_json(), encoding="utf-8")
        return report


def _stub_build_ok(profile, snapshot, plan, output, **kwargs):
    output.mkdir(parents=True, exist_ok=True)
    return BuildResult(
        task_id="b-task-1",
        commit_sha=profile.commit_sha,
        snapshot_digest=plan.snapshot_digest,
        plan_digest=environment_plan_hash(plan),
        status="SUCCESS",
        image_id=IMG,
    )


def test_shared_budget_deducts_cumulatively():
    budget = SharedBudget(max_model_calls=10, max_tool_calls=20)
    budget.charge("ANALYZING", model_calls=3, tool_calls=5, prompt_tokens=100, completion_tokens=50)
    budget.charge(
        "RECOVERING", model_calls=4, tool_calls=6, rebuilds=1, prompt_tokens=200, completion_tokens=80
    )
    assert budget.remaining_model_calls() == 3
    assert budget.remaining_tool_calls() == 9
    assert budget.prompt_tokens == 300
    assert budget.completion_tokens == 130
    assert budget.rebuilds_used == 1


def test_pipeline_ready_partial_failed_and_interrupt(tmp_path):
    repo = _make_git_repo(tmp_path)
    runs = tmp_path / "runs"

    # 1. READY -> DELIVERED
    pipe = OnboardingPipeline(
        build_fn=_stub_build_ok,
        verifier=StubVerifier("READY"),
        workspace_validator=lambda ws, **kw: (True, []),
    )
    res_ready = pipe.run(str(repo), OnboardingConfig(output_root=runs, task_id="t-ready"))
    assert res_ready.task_status == "COMPLETED"
    assert res_ready.readiness == "READY"
    assert res_ready.delivery_status == "DELIVERED"
    assert onboard_exit_code(res_ready) == 0
    assert (runs / "t-ready" / "result.json").is_file()
    assert (runs / "t-ready" / "workspace" / "AGENTS.md").is_file()
    assert (runs / "t-ready" / "trace.jsonl").is_file()

    # 2. PARTIAL -> DELIVERED_UNVERIFIED
    pipe_partial = OnboardingPipeline(
        build_fn=_stub_build_ok,
        verifier=StubVerifier("PARTIAL"),
        workspace_validator=lambda ws, **kw: (True, []),
    )
    res_partial = pipe_partial.run(str(repo), OnboardingConfig(output_root=runs, task_id="t-partial"))
    assert res_partial.readiness == "PARTIAL"
    assert res_partial.delivery_status == "DELIVERED_UNVERIFIED"
    assert onboard_exit_code(res_partial) == 2
    assert (runs / "t-partial" / "workspace" / "AGENTS.md").is_file()

    # 3. FAILED verification -> NOT_DELIVERED (no workspace exported)
    pipe_fail = OnboardingPipeline(
        build_fn=_stub_build_ok,
        verifier=StubVerifier("FAILED"),
        workspace_validator=lambda ws, **kw: (True, []),
    )
    res_fail = pipe_fail.run(str(repo), OnboardingConfig(output_root=runs, task_id="t-fail"))
    assert res_fail.readiness == "FAILED"
    assert res_fail.delivery_status == "NOT_DELIVERED"
    assert onboard_exit_code(res_fail) == 1
    assert not (runs / "t-fail" / "workspace").exists()

    # 4. Ctrl-C Interrupt -> INTERRUPTED (exit code 130)
    def _raise_interrupt(*args, **kwargs):
        raise KeyboardInterrupt()

    pipe_int = OnboardingPipeline(build_fn=_raise_interrupt)
    res_int = pipe_int.run(str(repo), OnboardingConfig(output_root=runs, task_id="t-int"))
    assert res_int.task_status == "INTERRUPTED"
    assert onboard_exit_code(res_int) == 130
    saved = json.loads((runs / "t-int" / "result.json").read_text(encoding="utf-8"))
    assert saved["task_status"] == "INTERRUPTED"


def test_cli_onboard_help():
    runner = CliRunner()
    res = runner.invoke(cli_main, ["onboard", "--help"])
    assert res.exit_code == 0
    assert "DELIVERED=0" in res.output
    assert "--json" in res.output
