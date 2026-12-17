"""Unit tests for Phase 04 IndependentVerifier, integrity checks, readiness rules, and CLI."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from click.testing import CliRunner

from repoready.cli import main as cli_main
from repoready.environment import VENV_PYTHON, BuildExecutionResult, BuildResult, EnvironmentPlan
from repoready.repository import RepositorySnapshot
from repoready.sandbox import DockerExecutor
from repoready.schemas import (
    RepositoryProfile,
    VerificationConfig,
    VerificationReport,
)
from repoready.verifier import (
    READINESS_EXIT_CODES,
    IndependentVerifier,
    build_verification_config,
    environment_plan_hash,
    parse_junit_xml,
    validate_reusable_report,
    validate_test_command_scope,
    verification_config_hash,
)

SHA = "a" * 40
IMG = "sha256:" + "1" * 64


def _sample_repo(tmp_path: Path):
    repo = tmp_path / "repo"
    (repo / "demo").mkdir(parents=True)
    (repo / "tests").mkdir()
    (repo / "pyproject.toml").write_text(
        '[project]\nname = "demo"\nversion = "0.1.0"\nrequires-python = ">=3.11"\n'
        'dependencies = ["click>=8.1"]\n',
        encoding="utf-8",
    )
    (repo / "demo" / "__init__.py").write_text("VALUE = 1\n", encoding="utf-8")
    (repo / "tests" / "test_demo.py").write_text("def test_ok():\n    assert True\n", encoding="utf-8")
    (repo / "tests" / "conftest.py").write_text("# conftest\n", encoding="utf-8")
    files = ("pyproject.toml", "demo/__init__.py", "tests/test_demo.py", "tests/conftest.py")
    snapshot = RepositorySnapshot(repo, str(repo), None, SHA, "HEAD", files)
    profile = RepositoryProfile(
        repository_url=None,
        repository_source=str(repo),
        commit_sha=SHA,
        requested_ref="HEAD",
        work_dir=str(repo),
        project_name="demo",
        python_requires=">=3.11",
        dependency_files=["pyproject.toml"],
        dependencies=["click>=8.1"],
        test_directories=["tests"],
    )
    plan = EnvironmentPlan(
        commit_sha=SHA,
        snapshot_digest="b" * 64,
        python_version="3.12",
        base_image="python:3.12-slim-bookworm",
        runtime_dependencies=["click>=8.1"],
        test_dependencies=["pytest"],
        import_targets=["demo"],
        test_directories=["tests"],
    )
    build_result = BuildResult(
        task_id="task-001",
        commit_sha=SHA,
        snapshot_digest="b" * 64,
        plan_digest=environment_plan_hash(plan),
        status="SUCCESS",
        image_id=IMG,
    )
    return snapshot, profile, plan, build_result


class FakeVerifierExecutor:
    """In-memory executor double verifying read-only offline container calls."""

    def __init__(self, responses: dict[str, BuildExecutionResult], junit_xml: bytes | None = None):
        self.responses = responses
        self.junit_xml = junit_xml
        self.created_calls = []
        self.registered = []
        self.removed = []
        self.cleanup_pending = set()

    def available(self):
        return True

    def register_candidate_image(self, image_id: str, expected_task_id: str):
        self.registered.append((image_id, expected_task_id))

    def create(self, image_id: str, *, network: bool = False, readonly: bool = False):
        assert network is False, "Verifier must disable network"
        assert readonly is True, "Verifier must use read-only container"
        cid = f"container-{len(self.created_calls) + 1}"
        self.created_calls.append((image_id, network, readonly))
        self.cleanup_pending.add(cid)
        return cid

    def execute(self, container_id: str, command: list[str], *, stage: str, timeout=None, environment=None):
        if stage in self.responses:
            res = self.responses[stage]
            return res.model_copy(update={"command": command, "stage": stage})
        raise AssertionError(f"Unexpected stage: {stage}")

    def read_file_from_container(self, container_id: str, container_path: str):
        assert container_path.startswith("/tmp/")
        return self.junit_xml

    def remove(self, container_id: str):
        self.removed.append(container_id)
        self.cleanup_pending.discard(container_id)
        return True

    def cleanup(self):
        return True


def _ok_responses(
    *,
    py_version: str = "3.12.7",
    py_exe: str = VENV_PYTHON,
    pip_check_status: str = "SUCCESS",
    dep_status: str = "SUCCESS",
    dep_out: str = '{"installed_count": 2, "missing": [], "mismatched": []}',
    imp_status: str = "SUCCESS",
    int_status: str = "SUCCESS",
    int_out: str = '{"checked": 4, "missing": [], "modified": [], "added_tests": []}',
    collect_status: str = "SUCCESS",
    collect_out: str = "tests/test_demo.py::test_ok\n1 test collected in 0.01s\n",
    pytest_status: str = "SUCCESS",
    pytest_code: int = 0,
):
    return {
        "verify_python": BuildExecutionResult(
            status="SUCCESS",
            exit_code=0,
            stdout=json.dumps({"version": py_version, "executable": py_exe}),
            stage="verify_python",
            duration=0.05,
        ),
        "verify_pip_check": BuildExecutionResult(
            status=pip_check_status,
            exit_code=0 if pip_check_status == "SUCCESS" else 1,
            stdout="No broken requirements found.\n" if pip_check_status == "SUCCESS" else "conflict",
            stage="verify_pip_check",
            duration=0.1,
        ),
        "verify_deps": BuildExecutionResult(
            status=dep_status,
            exit_code=0 if dep_status == "SUCCESS" else 1,
            stdout=dep_out,
            stage="verify_deps",
            duration=0.08,
        ),
        "verify_imports": BuildExecutionResult(
            status=imp_status,
            exit_code=0 if imp_status == "SUCCESS" else 1,
            stdout="['demo']",
            stage="verify_imports",
            duration=0.04,
        ),
        "verify_integrity": BuildExecutionResult(
            status=int_status,
            exit_code=0 if int_status == "SUCCESS" else 1,
            stdout=int_out,
            stage="verify_integrity",
            duration=0.03,
        ),
        "verify_collect": BuildExecutionResult(
            status=collect_status,
            exit_code=0 if collect_status == "SUCCESS" else 5,
            stdout=collect_out,
            stage="verify_collect",
            duration=0.1,
        ),
        "verify_pytest": BuildExecutionResult(
            status=pytest_status,
            exit_code=pytest_code,
            stdout="1 passed",
            stage="verify_pytest",
            duration=0.2,
        ),
    }


JUNIT_PASS = (
    b'<?xml version="1.0"?><testsuite name="pytest" tests="1" failures="0" errors="0" skipped="0">'
    b'<testcase classname="tests.test_demo" name="test_ok"/></testsuite>'
)
JUNIT_PARTIAL = (
    b'<?xml version="1.0"?><testsuite name="pytest" tests="2" failures="1" errors="0" skipped="0">'
    b'<testcase classname="tests.test_demo" name="test_ok"/>'
    b'<testcase classname="tests.test_demo" name="test_fail">'
    b'<failure type="AssertionError">boom</failure></testcase></testsuite>'
)
JUNIT_ALL_SKIPPED = (
    b'<?xml version="1.0"?><testsuite name="pytest" tests="1" failures="0" errors="0" skipped="1">'
    b'<testcase classname="tests.test_demo" name="test_ok"><skipped/></testcase></testsuite>'
)


def test_verifier_ready_end_to_end(tmp_path):
    snapshot, profile, plan, build_result = _sample_repo(tmp_path)
    config = build_verification_config(profile, plan, snapshot)
    assert set(config.protected_files) == {
        "pyproject.toml",
        "demo/__init__.py",
        "tests/test_demo.py",
        "tests/conftest.py",
    }
    executor = FakeVerifierExecutor(_ok_responses(), junit_xml=JUNIT_PASS)
    out = tmp_path / "verify_out"
    report = IndependentVerifier().verify(
        profile, plan, build_result, config, output_dir=out, executor=executor
    )
    assert report.readiness == "READY"
    assert executor.created_calls == [(IMG, False, True)]
    assert executor.removed == ["container-1"]
    assert (out / "verification_report.json").is_file()
    assert (out / "readiness_report.md").is_file()
    assert (out / "verification_config.json").is_file()
    assert (out / "evidence.jsonl").is_file()
    assert (out / "pytest.xml").is_file()


def test_verifier_partial_lists_failed_ids_and_never_ready(tmp_path):
    snapshot, profile, plan, build_result = _sample_repo(tmp_path)
    config = build_verification_config(profile, plan, snapshot)
    responses = _ok_responses(
        collect_out="2 tests collected in 0.01s\n",
        pytest_status="FAILED",
        pytest_code=1,
    )
    executor = FakeVerifierExecutor(responses, junit_xml=JUNIT_PARTIAL)
    report = IndependentVerifier().verify(
        profile, plan, build_result, config, output_dir=tmp_path / "out", executor=executor
    )
    assert report.readiness == "PARTIAL"
    assert report.test_summary["failed_test_ids"] == ["tests.test_demo::test_fail"]
    assert READINESS_EXIT_CODES[report.readiness] == 2


def test_verifier_python_version_mismatch_fails(tmp_path):
    snapshot, profile, plan, build_result = _sample_repo(tmp_path)
    config = build_verification_config(profile, plan, snapshot)
    executor = FakeVerifierExecutor(_ok_responses(py_version="3.10.14"), junit_xml=JUNIT_PASS)
    report = IndependentVerifier().verify(
        profile, plan, build_result, config, output_dir=tmp_path / "out", executor=executor
    )
    assert report.readiness == "FAILED"
    assert any(c.name == "python_version" and c.status == "FAILED" for c in report.checks)


def test_verifier_declared_dependency_missing_fails(tmp_path):
    snapshot, profile, plan, build_result = _sample_repo(tmp_path)
    config = build_verification_config(profile, plan, snapshot)
    responses = _ok_responses(
        dep_status="FAILED",
        dep_out='{"installed_count": 1, "missing": ["click>=8.1"], "mismatched": []}',
    )
    executor = FakeVerifierExecutor(responses, junit_xml=JUNIT_PASS)
    report = IndependentVerifier().verify(
        profile, plan, build_result, config, output_dir=tmp_path / "out", executor=executor
    )
    assert report.readiness == "FAILED"


def test_verifier_import_failure_fails(tmp_path):
    snapshot, profile, plan, build_result = _sample_repo(tmp_path)
    config = build_verification_config(profile, plan, snapshot)
    executor = FakeVerifierExecutor(_ok_responses(imp_status="FAILED"), junit_xml=JUNIT_PASS)
    report = IndependentVerifier().verify(
        profile, plan, build_result, config, output_dir=tmp_path / "out", executor=executor
    )
    assert report.readiness == "FAILED"


def test_verifier_zero_tests_collected_not_ready(tmp_path):
    snapshot, profile, plan, build_result = _sample_repo(tmp_path)
    config = build_verification_config(profile, plan, snapshot)
    responses = _ok_responses(collect_out="0 tests collected in 0.01s\n")
    executor = FakeVerifierExecutor(responses, junit_xml=JUNIT_PASS)
    report = IndependentVerifier().verify(
        profile, plan, build_result, config, output_dir=tmp_path / "out", executor=executor
    )
    assert report.readiness == "FAILED"


def test_verifier_all_tests_skipped_not_ready(tmp_path):
    snapshot, profile, plan, build_result = _sample_repo(tmp_path)
    config = build_verification_config(profile, plan, snapshot)
    executor = FakeVerifierExecutor(_ok_responses(), junit_xml=JUNIT_ALL_SKIPPED)
    report = IndependentVerifier().verify(
        profile, plan, build_result, config, output_dir=tmp_path / "out", executor=executor
    )
    assert report.readiness == "FAILED"


def test_verifier_modified_protected_file_fails(tmp_path):
    snapshot, profile, plan, build_result = _sample_repo(tmp_path)
    config = build_verification_config(profile, plan, snapshot)
    responses = _ok_responses(
        int_status="FAILED",
        int_out='{"checked": 4, "missing": [], "modified": ["tests/conftest.py"], "added_tests": []}',
    )
    executor = FakeVerifierExecutor(responses, junit_xml=JUNIT_PASS)
    report = IndependentVerifier().verify(
        profile, plan, build_result, config, output_dir=tmp_path / "out", executor=executor
    )
    assert report.readiness == "FAILED"
    assert any(c.name == "integrity" and c.status == "FAILED" for c in report.checks)


def test_scope_validation_blocks_narrowing_flags_and_addopts(tmp_path):
    snapshot, profile, plan, _ = _sample_repo(tmp_path)
    config = build_verification_config(profile, plan, snapshot)

    ok, err = validate_test_command_scope(
        [VENV_PYTHON, "-m", "pytest", "-k", "only_one", "--", "tests"], config
    )
    assert not ok and "-k" in err

    ok, err = validate_test_command_scope(
        [VENV_PYTHON, "-m", "pytest", "--deselect", "tests/test_demo.py::test_ok", "--", "tests"], config
    )
    assert not ok and "--deselect" in err

    ok, err = validate_test_command_scope(
        config.test_command, config, environment={"PYTEST_ADDOPTS": "-k fast"}
    )
    assert not ok and "PYTEST_ADDOPTS" in err

    # Declared deselect with reason is allowed; without reason raises ValidationError
    with pytest.raises(ValueError, match="deselect_reason"):
        VerificationConfig(allowed_deselect=["tests/test_demo.py::test_slow"])
    cfg_allowed = build_verification_config(
        profile,
        plan,
        snapshot,
        allowed_deselect=["tests/test_demo.py::test_slow"],
        deselect_reason="Requires external GPU",
    )
    ok, err = validate_test_command_scope(cfg_allowed.test_command, cfg_allowed)
    assert ok and err is None


def test_verifier_timeout_returns_not_verified(tmp_path):
    snapshot, profile, plan, build_result = _sample_repo(tmp_path)
    config = build_verification_config(profile, plan, snapshot)
    responses = _ok_responses(pytest_status="TIMEOUT", pytest_code=None)
    executor = FakeVerifierExecutor(responses, junit_xml=None)
    report = IndependentVerifier().verify(
        profile, plan, build_result, config, output_dir=tmp_path / "out", executor=executor
    )
    assert report.readiness == "NOT_VERIFIED"
    assert READINESS_EXIT_CODES[report.readiness] == 4


def test_verifier_missing_service_returns_blocked(tmp_path):
    snapshot, profile, plan, build_result = _sample_repo(tmp_path)
    config = build_verification_config(profile, plan, snapshot, required_services=["postgres"])
    executor = FakeVerifierExecutor(_ok_responses(), junit_xml=JUNIT_PASS)
    report = IndependentVerifier().verify(
        profile, plan, build_result, config, output_dir=tmp_path / "out", executor=executor
    )
    assert report.readiness == "BLOCKED"
    assert not executor.created_calls
    assert READINESS_EXIT_CODES[report.readiness] == 3


def test_reusable_report_rejects_mismatched_hash_or_image(tmp_path):
    snapshot, profile, plan, build_result = _sample_repo(tmp_path)
    config = build_verification_config(profile, plan, snapshot)
    plan_hash = environment_plan_hash(plan)
    cfg_hash = verification_config_hash(config)
    report = VerificationReport(
        commit_sha=SHA,
        image_id=IMG,
        environment_plan_hash=plan_hash,
        verification_config_hash=cfg_hash,
        readiness="READY",
    )
    assert validate_reusable_report(
        report,
        commit_sha=SHA,
        image_id=IMG,
        environment_plan_hash_value=plan_hash,
        verification_config_hash_value=cfg_hash,
    )
    assert not validate_reusable_report(
        report,
        commit_sha=SHA,
        image_id="sha256:" + "9" * 64,
        environment_plan_hash_value=plan_hash,
        verification_config_hash_value=cfg_hash,
    )
    assert not validate_reusable_report(
        report,
        commit_sha=SHA,
        image_id=IMG,
        environment_plan_hash_value=plan_hash,
        verification_config_hash_value=hashlib.sha256(b"changed").hexdigest(),
    )


def test_sandbox_register_candidate_image_enforces_ownership_and_readonly(tmp_path):
    client = MagicMock()
    img = MagicMock()
    img.attrs = {"Config": {"Labels": {"repoready.task": "task-123", "repoready.owner": "owner-abc"}}}
    client.images.get.return_value = img
    executor = DockerExecutor(tmp_path / "out", client=client, task_id="verify-999")
    with pytest.raises(ValueError, match="ownership"):
        executor.register_candidate_image(IMG, "wrong-task")
    executor.register_candidate_image(IMG, "task-123")
    with pytest.raises(ValueError, match="read-only without network"):
        executor.create(IMG, network=True, readonly=True)
    with pytest.raises(ValueError, match="read-only without network"):
        executor.create(IMG, network=False, readonly=False)


def test_parse_junit_xml_handles_malformed():
    assert parse_junit_xml(b"not xml")["parsed"] is False
    assert parse_junit_xml(b"")["parsed"] is False
    parsed = parse_junit_xml(JUNIT_PARTIAL)
    assert parsed["parsed"] is True
    assert parsed["passed"] == 1
    assert parsed["failures"] == 1
    assert parsed["failed_test_ids"] == ["tests.test_demo::test_fail"]


def test_cli_verify_help_and_blocked_exit_code(tmp_path):
    runner = CliRunner()
    help_res = runner.invoke(cli_main, ["verify", "--help"])
    assert help_res.exit_code == 0
    assert "PARTIAL=2" in help_res.output

    snapshot, profile, plan, build_result = _sample_repo(tmp_path)
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "repository_profile.json").write_text(profile.model_dump_json(), encoding="utf-8")
    (run_dir / "environment_plan.json").write_text(plan.model_dump_json(), encoding="utf-8")
    (run_dir / "build_result.json").write_text(build_result.model_dump_json(), encoding="utf-8")
    res = runner.invoke(cli_main, ["verify", str(run_dir), "--require-service", "redis"])
    assert res.exit_code == 3
    report = VerificationReport.model_validate_json((run_dir / "verification_report.json").read_text())
    assert report.readiness == "BLOCKED"
