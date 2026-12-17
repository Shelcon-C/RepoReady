import pytest
from test_planner import inputs
from test_sandbox import IMAGE
from test_sandbox import setup as setup

from repoready.environment import installation_commands, validate_plan
from repoready.planner import plan_environment


@pytest.mark.parametrize(
    "value",
    [
        "http://example.com/simple",
        "https://user:pass@example.com/simple",
        "https://example.com/simple?token=x",
        "file:///tmp/wheels",
        "https://example.com/#secret",
        "https://127.0.0.1/simple",
        "https://bad..example.com/simple",
        "https://-bad.example.com/simple",
        "https://example.com/si\nmple",
    ],
)
def test_invalid_index_is_denied(repo, tmp_path, value):
    profile, snapshot = inputs(repo, tmp_path)
    plan = plan_environment(profile, snapshot)
    plan.pip_index_url = value
    with pytest.raises(ValueError):
        validate_plan(plan, profile, snapshot)


def test_mirror_arguments_preserve_declared_constraints(repo, tmp_path):
    profile, snapshot = inputs(repo, tmp_path)
    plan = plan_environment(profile, snapshot)
    plan.pip_index_url = "https://pypi.tuna.tsinghua.edu.cn/simple"
    plan.pip_cache_dir = str(tmp_path / "repoready-pip-cache")
    validate_plan(plan, profile, snapshot)
    for stage, command, _ in installation_commands(plan):
        if stage not in {"venv", "wheel", "cache_prepare", "cache_cleanup"}:
            assert "--index-url" in command
            assert "--cache-dir" in command
    assert plan.runtime_dependencies == ["click>=8"]


def test_cache_mount_is_readonly_and_never_used_by_smoke(setup, tmp_path):
    executor, sdk, context = setup
    executor.prepare_image(context)
    cache = tmp_path / "repoready-pip-cache"
    cache.mkdir()
    executor.create(IMAGE, pip_cache_dir=cache)
    assert sdk.container.kwargs["mounts"][0]["ReadOnly"] is True
    assert sdk.container.kwargs["mounts"][0]["Source"] == str(cache)
    executor.remove(sdk.container.id)
    executor.create(IMAGE, readonly=True)
    assert sdk.container.kwargs["volumes"] == {}
    with pytest.raises(ValueError):
        executor.create(IMAGE, readonly=True, pip_cache_dir=cache)


def test_segmented_timeouts_reach_each_installation_step(repo, tmp_path):
    from repoready.builder import build_environment
    from repoready.environment import BuildExecutionResult

    profile, snapshot = inputs(repo, tmp_path)
    plan = plan_environment(profile, snapshot)

    class Executor:
        task_id = "stage-test"

        def available(self):
            pass

        def prepare_image(self, context):
            return "sha256:" + "1" * 64

        def create(self, image, **kwargs):
            return "container"

        def execute(self, container, command, **kwargs):
            seen.append((kwargs["stage"], kwargs["timeout"]))
            return BuildExecutionResult(
                status="FAILED" if kwargs["stage"] == "project" else "SUCCESS",
                stage=kwargs["stage"],
                command=command,
            )

    seen = []
    result = build_environment(
        profile, snapshot, plan, tmp_path / "build", Executor(), install_timeout=45, project_build_timeout=90
    )
    assert result.status == "FAILED"
    assert seen == [("venv", 45), ("build", 45), ("runtime", 45), ("project", 90)]


@pytest.mark.parametrize(
    "message",
    [
        "ReadTimeoutError: timed out",
        "ConnectTimeoutError: timeout",
        "Temporary failure in name resolution",
        "HTTPError: 503 Service Unavailable",
    ],
)
def test_network_error_classification(repo, tmp_path, message):
    from test_diagnostic import failed

    from repoready.failure import classify_failure

    profile, snapshot = inputs(repo, tmp_path)
    plan = plan_environment(profile, snapshot)
    result = failed(plan)
    result.executions[0].stderr = message
    assert classify_failure(result, tmp_path, plan).category == "NETWORK"


def test_pip_dependency_deadline_is_network_and_retryable(repo, tmp_path):
    from test_diagnostic import failed

    from repoready.diagnostic import rule_diagnosis
    from repoready.failure import classify_failure

    profile, snapshot = inputs(repo, tmp_path)
    plan = plan_environment(profile, snapshot)
    result = failed(plan)
    result.status = "TIMEOUT"
    result.failure_stage = "build"
    result.executions[0].stage = "build"
    result.executions[0].command = ["python", "-m", "pip", "install", "numpy"]
    result.executions[0].stderr = "Execution deadline exceeded; container removal confirmed"
    failure = classify_failure(result, tmp_path, plan)
    assert failure.category == "NETWORK"
    assert rule_diagnosis(profile, snapshot, plan, failure).actions[0].type == "RETRY"


def test_cache_mode_normalizes_before_hashing(repo, tmp_path):
    import hashlib

    profile, snapshot = inputs(repo, tmp_path)
    plan = plan_environment(profile, snapshot)
    old = hashlib.sha256(plan.model_dump_json().encode()).hexdigest()
    plan.pip_cache_dir = str(tmp_path / "repoready-pip-cache")
    assert plan.pip_cache_mode == "read_only"
    assert hashlib.sha256(plan.model_dump_json().encode()).hexdigest() != old


def test_readonly_seed_is_copied_to_private_cache_then_removed(repo, tmp_path):
    profile, snapshot = inputs(repo, tmp_path)
    plan = plan_environment(profile, snapshot)
    seed = tmp_path / "repoready-pip-cache"
    seed.mkdir()
    (seed / "wheel.whl").write_bytes(b"cached wheel")
    local = tmp_path / "private-cache"
    plan.pip_cache_dir = str(seed)
    commands = {stage: argv for stage, argv, _ in installation_commands(plan)}
    prepare = commands["cache_prepare"][-1]
    assert not any(ord(char) < 32 for char in prepare)
    prepare = prepare.replace("/workspace/state/pip-cache", str(local)).replace(
        "/workspace/pip-cache", str(seed)
    )
    exec(prepare, {})
    assert (local / "wheel.whl").read_bytes() == b"cached wheel"
    assert (seed / "wheel.whl").read_bytes() == b"cached wheel"
    cleanup = commands["cache_cleanup"][-1].replace("/workspace/state/pip-cache", str(local))
    exec(cleanup, {})
    assert not local.exists()
    (seed / "linked-wheel").symlink_to(seed / "wheel.whl")
    with pytest.raises(ValueError, match="symlinks"):
        exec(prepare, {})


def test_stage_budget_does_not_widen_bootstrap_cap(setup):
    executor, _, _ = setup
    executor.timeout = 5
    assert executor._remaining() == 5
    assert executor._remaining(900) == 900


def test_saved_cache_plan_hash_matches_report(repo, tmp_path):
    import hashlib
    import json

    from repoready.builder import build_environment
    from repoready.sandbox import DockerUnavailable

    class UnavailableExecutor:
        task_id = "cache-plan-test"

        def available(self):
            raise DockerUnavailable("offline unit test")

    profile, snapshot = inputs(repo, tmp_path)
    plan = plan_environment(profile, snapshot)
    plan.pip_cache_dir = str(tmp_path / "repoready-pip-cache")
    output = tmp_path / "build"
    result = build_environment(profile, snapshot, plan, output, executor=UnavailableExecutor())
    saved = json.loads((output / "environment_plan.json").read_text())
    assert saved["pip_cache_mode"] == "read_only"
    assert (
        hashlib.sha256(type(plan).model_validate(saved).model_dump_json().encode()).hexdigest()
        == result.plan_digest
    )


@pytest.mark.parametrize("value", [0, -1, float("nan"), float("inf")])
def test_invalid_segment_budget_rejected(repo, tmp_path, value):
    from repoready.builder import build_environment

    profile, snapshot = inputs(repo, tmp_path)
    plan = plan_environment(profile, snapshot)
    with pytest.raises(ValueError):
        build_environment(profile, snapshot, plan, tmp_path / "out", install_timeout=value)


@pytest.mark.parametrize("value", [0, False, float("nan")])
def test_recovery_rejects_invalid_segment_budget_before_execution(repo, tmp_path, value):
    from repoready.recovery import run_recovery

    profile, snapshot = inputs(repo, tmp_path)
    plan = plan_environment(profile, snapshot)

    def no_build(*args, **kwargs):
        raise AssertionError("invalid budget reached builder")

    with pytest.raises(ValueError):
        run_recovery(profile, snapshot, plan, tmp_path / "recovery", install_timeout=value, build_fn=no_build)
