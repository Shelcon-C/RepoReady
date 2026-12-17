"""Unit tests for Phase 05 handoff: verified commands, AGENTS.md, workspace export & validation."""

from __future__ import annotations

from pathlib import Path

import pytest

from repoready.environment import VENV_PYTHON, BuildExecutionResult, EnvironmentPlan
from repoready.handoff import (
    build_module_map,
    export_workspace,
    extract_verified_commands,
    generate_agents_md,
    validate_referenced_paths,
    validate_workspace,
)
from repoready.repository import RepositorySnapshot
from repoready.schemas import (
    CandidateCommand,
    CheckResult,
    ModuleInfo,
    RepositoryProfile,
    SourceReference,
    VerificationReport,
)

SHA = "a" * 40
IMG = "sha256:" + "2" * 64


def _fixture(tmp_path: Path, *, with_agents_md: bool = False, readiness: str = "READY"):
    repo = tmp_path / "src_repo"
    (repo / "pkg").mkdir(parents=True)
    (repo / "tests").mkdir()
    (repo / "pyproject.toml").write_text('[project]\nname = "pkg"\nversion = "0.1.0"\n', encoding="utf-8")
    (repo / "pkg" / "__init__.py").write_text("X = 1\n", encoding="utf-8")
    (repo / "tests" / "test_pkg.py").write_text("def test_x():\n    assert True\n", encoding="utf-8")
    (repo / ".env").write_text("SECRET_KEY=topsecret\n", encoding="utf-8")
    files = ["pyproject.toml", "pkg/__init__.py", "tests/test_pkg.py", ".env"]
    if with_agents_md:
        (repo / "AGENTS.md").write_text("# Original Maintainer Instructions\n", encoding="utf-8")
        files.append("AGENTS.md")
    snapshot = RepositorySnapshot(repo, str(repo), None, SHA, "HEAD", tuple(files))
    profile = RepositoryProfile(
        repository_url=None,
        repository_source=str(repo),
        commit_sha=SHA,
        requested_ref="HEAD",
        work_dir=str(repo),
        project_name="pkg",
        python_requires=">=3.11",
        source_directories=["pkg"],
        test_directories=["tests"],
        module_map=[ModuleInfo(path="pkg/__init__.py", module_name="pkg", functions=["run"])],
        command_candidates=[
            CandidateCommand(
                command="pytest -q",
                kind="test",
                source_refs=[SourceReference(path="pyproject.toml", line_start=1, line_end=1)],
            )
        ],
    )
    plan = EnvironmentPlan(
        commit_sha=SHA,
        snapshot_digest="b" * 64,
        python_version="3.12",
        base_image="python:3.12-slim-bookworm",
        import_targets=["pkg"],
        test_directories=["tests"],
    )
    test_check_status = "PASSED" if readiness == "READY" else "FAILED"
    report = VerificationReport(
        commit_sha=SHA,
        image_id=IMG,
        environment_plan_hash="c" * 64,
        verification_config_hash="d" * 64,
        readiness=readiness,
        checks=[
            CheckResult(
                name="test_execution",
                status=test_check_status,
                command=[VENV_PYTHON, "-I", "-m", "pytest", "--junitxml=/tmp/x.xml", "--", "tests"],
                exit_code=0 if readiness == "READY" else 1,
            ),
        ],
        test_summary={
            "collected": 2,
            "tests": 2,
            "passed": 2 if readiness == "READY" else 1,
            "failures": 0 if readiness == "READY" else 1,
            "errors": 0,
            "skipped": 0,
            "failed_test_ids": [] if readiness == "READY" else ["tests.test_pkg::test_bad"],
        },
        limitations=[] if readiness == "READY" else ["1 test failed"],
    )
    return snapshot, profile, plan, report


def test_extract_verified_commands_distinguishes_verified_and_unverified(tmp_path):
    _, profile, plan, report = _fixture(tmp_path)
    cmds = extract_verified_commands(profile, plan, report)
    verified = [c for c in cmds if c.status == "VERIFIED"]
    unverified = [c for c in cmds if c.status == "UNVERIFIED"]
    assert len(verified) == 1
    assert verified[0].environment == "container"
    assert verified[0].evidence == "verification_report.json#checks/test_execution"
    assert all("--junitxml=" not in arg for arg in verified[0].command)
    assert len(unverified) == 1
    assert unverified[0].evidence is None


def test_validate_referenced_paths_drops_nonexistent_paths():
    text = (
        "- Real: `pkg/__init__.py`\n"
        "- Hallucinated: `pkg/ghost_module.py`\n"
        "- Info: `.repoready/manifest.json`\n"
    )
    cleaned, dropped = validate_referenced_paths(text, {"pkg/__init__.py"})
    assert "pkg/__init__.py" in cleaned
    assert "pkg/ghost_module.py" not in cleaned
    assert ".repoready/manifest.json" in cleaned
    assert dropped == ["pkg/ghost_module.py"]


def test_export_workspace_preserves_existing_agents_and_strips_env(tmp_path):
    snapshot, profile, plan, report = _fixture(tmp_path, with_agents_md=True)
    ws = tmp_path / "out_ws"
    manifest = export_workspace(snapshot, profile, plan, report, ws, delivery_status="DELIVERED")
    assert (ws / "AGENTS.md").read_text(encoding="utf-8") == "# Original Maintainer Instructions\n"
    assert (ws / ".repoready" / "AGENT_CONTEXT.md").is_file()
    assert not (ws / ".env").exists()
    assert manifest.devcontainer_validated is False
    assert (ws / ".repoready" / "manifest.json").is_file()

    # Refuses overwriting existing directory
    with pytest.raises(ValueError, match="already exists"):
        export_workspace(snapshot, profile, plan, report, ws, delivery_status="DELIVERED")


def test_partial_agents_md_lists_failed_tests(tmp_path):
    snapshot, profile, plan, report = _fixture(tmp_path, readiness="PARTIAL")
    cmds = extract_verified_commands(profile, plan, report)
    mmap = build_module_map(profile, {"pkg/__init__.py", "tests/test_pkg.py"})
    text, _ = generate_agents_md(profile, plan, report, cmds, mmap, {"pkg/__init__.py", "tests/test_pkg.py"})
    assert "PARTIAL" in text
    assert "tests.test_pkg::test_bad" in text


def test_validate_workspace_detects_missing_file_and_broken_venv(tmp_path):
    snapshot, profile, plan, report = _fixture(tmp_path)
    ws = tmp_path / "ws"
    export_workspace(snapshot, profile, plan, report, ws, delivery_status="DELIVERED")

    class BrokenVenvExecutor:
        cleanup_pending = set()

        def available(self):
            return True

        def register_candidate_image(self, image_id, task_id):
            pass

        def create(self, image_id, *, network=False, readonly=True, workspace_mount=None):
            assert network is False and readonly is True and workspace_mount == ws.resolve()
            self.cleanup_pending.add("c1")
            return "c1"

        def execute(self, cid, command, *, stage, timeout=None):
            return BuildExecutionResult(
                status="FAILED", exit_code=127, stdout="", stderr="No such file", stage=stage
            )

        def remove(self, cid):
            self.cleanup_pending.discard(cid)
            return True

        def close(self):
            pass

    ok, errs = validate_workspace(ws, expected_task_id="t1", executor=BrokenVenvExecutor())
    assert not ok
    assert any("Virtualenv interpreter" in e for e in errs)

    # Tamper a delivered file -> digest mismatch detected before launching Docker
    (ws / "AGENTS.md").write_text("tampered\n", encoding="utf-8")
    ok2, errs2 = validate_workspace(ws, expected_task_id="t1", executor=BrokenVenvExecutor())
    assert not ok2
    assert any("digest mismatch" in e for e in errs2)
