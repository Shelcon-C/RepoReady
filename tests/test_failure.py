"""Real execution/log regressions for conservative diagnosis and repeat detection."""

import importlib

import pytest

from repoready.environment import BuildExecutionResult, BuildResult, EnvironmentPlan


def failure_api():
    return importlib.import_module("repoready.failure")


@pytest.fixture
def plan():
    return EnvironmentPlan(
        commit_sha="a" * 40,
        snapshot_digest="b" * 64,
        python_version="3.11",
        base_image="python:3.11-slim-bookworm",
        build_dependencies=["setuptools>=77"],
    )


def failed(text="", *, stage="project", status="FAILED", log_ref=None, **kwargs):
    execution = BuildExecutionResult(
        status=status,
        stage=stage,
        stderr=text,
        log_ref=log_ref,
        exit_code=1,
        command=["python", "-m", "pip", "install", "."],
    )
    return BuildResult(
        task_id="test-task",
        commit_sha="a" * 40,
        snapshot_digest="b" * 64,
        plan_digest="c" * 64,
        status=status,
        failure_stage=stage,
        executions=[execution],
        **kwargs,
    )


@pytest.mark.parametrize(
    "text,stage,category,modules,packages",
    [
        (
            "ModuleNotFoundError: No module named 'Cython'",
            "project",
            "BUILD_DEPENDENCY",
            ["Cython"],
            ["Cython"],
        ),
        (
            "ModuleNotFoundError: No module named 'numpy.linalg'",
            "imports",
            "PYTHON_DEPENDENCY",
            ["numpy"],
            ["numpy"],
        ),
        (
            "error: command 'gcc' failed: No such file or directory",
            "project",
            "SYSTEM_DEPENDENCY",
            [],
            ["build-essential"],
        ),
        ("fatal error: ffi.h: No such file or directory", "project", "SYSTEM_DEPENDENCY", [], ["libffi-dev"]),
        (
            "LookupError: setuptools-scm was unable to detect version for /workspace/repository",
            "project",
            "BUILD_ENVIRONMENT",
            [],
            [],
        ),
        (
            "ERROR: Package 'sample' requires a different Python: 3.11.9 not in '>=3.12'",
            "runtime",
            "PYTHON_VERSION",
            [],
            [],
        ),
        (
            "ReadTimeoutError: HTTPSConnectionPool(host='pypi.org', port=443): Read timed out",
            "project",
            "NETWORK",
            [],
            [],
        ),
        (
            "psycopg2.OperationalError: connection to server at localhost port 5432 failed: "
            "Connection refused",
            "test_0",
            "EXTERNAL_SERVICE",
            [],
            [],
        ),
        ("ValueError: sample algorithm received a negative size", "test_0", "SOURCE_CODE", [], []),
        (
            "ERROR: Directory '.' is not installable. Neither 'setup.py' nor 'pyproject.toml' found.",
            "project",
            "INSTALLATION",
            [],
            [],
        ),
        (
            "python: can't open file '/workspace/repository/run.py': [Errno 2] No such file or directory",
            "test_0",
            "COMMAND",
            [],
            [],
        ),
        ("The build backend does not support build isolation", "project", "BUILD_ISOLATION", [], []),
        ("something failed; see docs about build isolation", "project", "UNKNOWN", [], []),
        ("error: command 'gcc' failed with exit code 1", "project", "UNKNOWN", [], []),
        ("Read-only file system; install gcc to fix this", "project", "UNKNOWN", [], []),
        ("PermissionError: [Errno 13] Permission denied: '/usr/bin/gcc'", "project", "UNKNOWN", [], []),
        (
            "Connection refused while connecting to the Docker daemon at unix:///var/run/docker.sock",
            "docker",
            "UNKNOWN",
            [],
            [],
        ),
        ("deadline exceeded", "project", "UNKNOWN", [], []),
    ],
)
def test_failure_hints_require_specific_evidence(tmp_path, plan, text, stage, category, modules, packages):
    report = failure_api().classify_failure(failed(text, stage=stage), tmp_path, plan)
    assert report.category == category
    assert report.stage == stage
    assert report.missing_modules == modules
    assert report.packages == packages
    assert report.evidence_refs == ["execution:0"]


def test_recorded_log_exposes_stable_references_and_redacts_secrets(tmp_path, plan):
    log = tmp_path / "exec-0001.log"
    secret = "sk-" + "x" * 40
    log.write_text(
        "\x1b[31mModuleNotFoundError: No module named 'Cython'\x1b[0m\n"
        f"api_key={secret}\npassword=letmein\nAuthorization: Bearer opaque-token\n"
        "https://alice:secret@example.invalid/path?token=hidden\n"
    )
    result = failed("truncated output", log_ref=str(log))
    evidence = failure_api().read_build_log(result, tmp_path)
    assert evidence["log_ref"] == "log:exec-0001.log"
    assert evidence["evidence_ref"] == "execution:0"
    report = failure_api().classify_failure(result, tmp_path, plan)
    assert report.category == "BUILD_DEPENDENCY"
    assert set(report.evidence_refs) == {"execution:0", "log:exec-0001.log"}
    for sensitive in [secret, "letmein", "opaque-token", "alice:secret", "hidden", "\x1b"]:
        assert sensitive not in report.model_dump_json()
        assert sensitive not in evidence["text"]


def test_log_unavailable_uses_execution_output(tmp_path, plan):
    result = failed("ModuleNotFoundError: No module named 'wheel'", log_ref="missing.log")
    evidence = failure_api().read_build_log(result, tmp_path)
    assert evidence["log_ref"] is None
    assert "wheel" in evidence["text"]
    assert failure_api().classify_failure(result, tmp_path, plan).category == "BUILD_DEPENDENCY"


@pytest.mark.parametrize("unsafe", ["../outside.log", "symlink.log", "linked/inside.log", "fifo.log"])
def test_log_reader_rejects_unsafe_recorded_paths(tmp_path, plan, unsafe):
    import os

    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    outside = tmp_path / "outside.log"
    outside.write_text("unrelated sensitive content")
    (artifacts / "symlink.log").symlink_to(outside)
    (artifacts / "linked").symlink_to(tmp_path, target_is_directory=True)
    os.mkfifo(artifacts / "fifo.log")
    result = failed("safe fallback", log_ref=unsafe)
    with pytest.raises(ValueError, match="[Uu]nsafe"):
        failure_api().read_build_log(result, artifacts)
    report = failure_api().classify_failure(result, artifacts, plan)
    assert "sensitive" not in report.excerpt


def test_reader_does_not_discover_unrecorded_build_log(tmp_path):
    (tmp_path / "build.log").write_text("unrelated secret")
    assert failure_api().read_build_log(failed("actual stderr"), tmp_path)["text"] == "actual stderr"


def test_bounded_long_log_keeps_key_errors_before_verbose_tail(tmp_path, plan):
    log = tmp_path / "long.log"
    with log.open("w") as stream:
        stream.write("ModuleNotFoundError: No module named 'Cython'\n")
        stream.write("verbose progress " * 400_000)
        stream.write("\nfinished logging\n")
    result = failed("", log_ref=str(log))
    evidence = failure_api().read_build_log(result, tmp_path, tail=500)
    assert len(evidence["text"]) <= 500
    assert "Cython" in evidence["text"]
    assert "finished logging" in evidence["text"]
    report = failure_api().classify_failure(result, tmp_path, plan)
    assert len(report.excerpt) <= 12_000
    assert report.category == "BUILD_DEPENDENCY"


def test_log_limit_validation_and_execution_index(tmp_path):
    api = failure_api()
    with pytest.raises(ValueError):
        api.read_build_log(failed("error"), tmp_path, tail=0)
    with pytest.raises(ValueError):
        api.read_build_log(failed("error"), tmp_path, index=-1)


def test_plan_digest_ignores_provenance_but_detects_execution_changes(plan):
    api = failure_api()
    decorated = plan.model_copy(deep=True)
    decorated.assumptions = ["new hypothesis"]
    decorated.model_name = "changed-model"
    decorated.mode = "agent"
    decorated.selection_basis = {"python_version": "LLM says so"}
    assert api.plan_fingerprint(plan) == api.plan_fingerprint(decorated)
    changed = plan.model_copy(update={"python_version": "3.12"})
    assert api.plan_fingerprint(plan) != api.plan_fingerprint(changed)
    changed = plan.model_copy(update={"build_dependencies": ["setuptools>=78"]})
    assert api.plan_fingerprint(plan) != api.plan_fingerprint(changed)


def test_error_fingerprint_ignores_transient_details_and_plan_but_preserves_versions(tmp_path, plan):
    api = failure_api()
    one = failed(
        "Traceback: /tmp/pip-build-env-abc123/overlay/a.py\n"
        "task 86a0de2b-cd23-48a2-a912-36774ac23916 took 1.23s\n"
        "ModuleNotFoundError: No module named 'Cython'\n"
    )
    two = failed(
        "Traceback: /tmp/pip-build-env-xyz987/overlay/a.py\n"
        "task 99999999-cd23-48a2-a912-36774ac23916 took 8.99s\n"
        "ModuleNotFoundError: No module named 'Cython'\n"
    )
    left = api.classify_failure(one, tmp_path, plan)
    right = api.classify_failure(two, tmp_path, plan)
    assert left.error_fingerprint == right.error_fingerprint
    assert left.fingerprint == right.fingerprint
    changed = api.classify_failure(two, tmp_path, plan.model_copy(update={"build_isolation": False}))
    assert changed.error_fingerprint == left.error_fingerprint
    assert changed.fingerprint != left.fingerprint
    old = api.classify_failure(failed("ImportError: requires setuptools==65.0"), tmp_path, plan)
    new = api.classify_failure(failed("ImportError: requires setuptools==77.0"), tmp_path, plan)
    assert old.error_fingerprint != new.error_fingerprint


@pytest.mark.parametrize("status,cleanup", [("UNKNOWN_OUTCOME", []), ("FAILED", ["container:pending"])])
def test_uncertain_docker_state_cannot_suggest_a_dependency_fix(tmp_path, plan, status, cleanup):
    result = failed("ModuleNotFoundError: No module named 'Cython'", status=status, cleanup_pending=cleanup)
    report = failure_api().classify_failure(result, tmp_path, plan)
    assert report.category == "UNKNOWN"
    assert report.packages == []


def test_only_failed_execution_drives_diagnosis(tmp_path, plan):
    result = failed("ModuleNotFoundError: No module named 'Cython'", stage="project")
    result.executions.insert(0, BuildExecutionResult(status="SUCCESS", stage="build", stderr="gcc not found"))
    report = failure_api().classify_failure(result, tmp_path, plan)
    assert report.category == "BUILD_DEPENDENCY"
    assert report.evidence_refs == ["execution:1"]


def test_credential_cut_by_tail_boundary_is_not_disclosed(tmp_path):
    log = tmp_path / "boundary.log"
    secret = "top-secret-" * 600
    log.write_text("password=" + secret + "\nfinished logging\n")
    text = failure_api().read_build_log(failed(log_ref=str(log)), tmp_path, tail=300)["text"]
    assert "top-secret" not in text
    assert "finished logging" in text


def test_service_package_download_failure_is_a_network_hint(tmp_path, plan):
    result = failed("Downloading redis from https://pypi.org/simple/redis/: Connection refused")
    assert failure_api().classify_failure(result, tmp_path, plan).category == "NETWORK"


def test_explicit_missing_build_variable_has_build_environment_hint(tmp_path, plan):
    result = failed("RuntimeError: Required environment variable BUILD_MODE is not set")
    assert failure_api().classify_failure(result, tmp_path, plan).category == "BUILD_ENVIRONMENT"


def test_semantically_equal_requirement_spellings_do_not_fake_progress(plan):
    api = failure_api()
    one = plan.model_copy(update={"build_dependencies": ["Some_Package >= 1.2", "wheel"]})
    two = plan.model_copy(update={"build_dependencies": ["wheel", "some-package>=1.2", "wheel"]})
    assert api.plan_fingerprint(one) == api.plan_fingerprint(two)


def test_pip_check_missing_requirement_is_a_python_dependency_hint(tmp_path, plan):
    result = failed("sample 1.0 requires numpy, which is not installed.", stage="pip_check")
    report = failure_api().classify_failure(result, tmp_path, plan)
    assert report.category == "PYTHON_DEPENDENCY"
    assert report.packages == ["numpy"]


def test_timeout_does_not_itself_prove_a_network_failure(tmp_path, plan):
    result = failed("Execution deadline exceeded after 30.0 seconds", status="TIMEOUT", stage="test_0")
    assert failure_api().classify_failure(result, tmp_path, plan).category == "UNKNOWN"


@pytest.mark.parametrize(
    "assignment", ["OPENAI_API_KEY=opaque-credential", "BUILD_AUTH_TOKEN='opaque-credential'"]
)
def test_vendor_prefixed_secrets_are_redacted_in_captured_errors(tmp_path, plan, assignment):
    result = failed("RuntimeError: " + assignment)
    report = failure_api().classify_failure(result, tmp_path, plan)
    assert "opaque-credential" not in report.model_dump_json()


def test_denied_execution_is_not_recoverable_missing_dependency_evidence(tmp_path, plan):
    result = failed("ModuleNotFoundError: No module named 'Cython'", status="DENIED")
    assert failure_api().classify_failure(result, tmp_path, plan).category == "UNKNOWN"
