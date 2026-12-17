import json

import pytest
from test_diagnostic import failed
from test_planner import inputs

from repoready.environment import BuildResult
from repoready.planner import plan_environment
from repoready.recovery import RecoveryLimits, run_recovery


def test_rule_loop_applies_validated_feedback_and_saves_actual_last_result(repo, tmp_path):
    profile, snapshot = inputs(repo, tmp_path)
    plan = plan_environment(profile, snapshot)
    calls = []

    def builder(profile, snapshot, current, output, **kwargs):
        calls.append(current)
        if len(calls) == 1:
            return failed(current)
        assert "Cython" in current.build_dependencies
        assert current.build_isolation is False
        return BuildResult(
            task_id="done",
            commit_sha=current.commit_sha,
            snapshot_digest=current.snapshot_digest,
            plan_digest="new",
            status="SUCCESS",
            image_id="sha256:" + "1" * 64,
        )

    output = tmp_path / "recovery"
    report = run_recovery(profile, snapshot, plan, output, build_fn=builder)
    assert report["status"] == "RECOVERED"
    assert report["rebuilds"] == 1
    assert report["readiness"] == "NOT_VERIFIED"
    assert plan.build_isolation
    assert json.loads((output / "build_result.json").read_text())["status"] == "SUCCESS"
    assert json.loads((output / "recovery_history.json").read_text())[0]["diff"]


def test_same_error_without_progress_and_budget_are_bounded(repo, tmp_path):
    profile, snapshot = inputs(repo, tmp_path)
    plan = plan_environment(profile, snapshot)
    calls = []

    def builder(profile, snapshot, current, output, **kwargs):
        calls.append(1)
        return failed(current)

    report = run_recovery(profile, snapshot, plan, tmp_path / "same", build_fn=builder)
    assert len(calls) == 2
    assert report["termination_reason"] == "REPEATED_FAILURE"
    calls.clear()
    report = run_recovery(
        profile, snapshot, plan, tmp_path / "zero", build_fn=builder, limits=RecoveryLimits(max_rebuilds=0)
    )
    assert len(calls) == 1
    assert report["termination_reason"] == "REBUILD_BUDGET"


def test_unknown_outcome_never_runs_diagnostics_or_rebuilds(repo, tmp_path):
    profile, snapshot = inputs(repo, tmp_path)
    plan = plan_environment(profile, snapshot)
    calls = []

    def builder(profile, snapshot, current, output, **kwargs):
        calls.append(1)
        r = failed(current)
        r.status = "UNKNOWN_OUTCOME"
        return r

    report = run_recovery(profile, snapshot, plan, tmp_path / "unknown", build_fn=builder)
    assert len(calls) == 1
    assert report["termination_reason"] == "UNKNOWN_OUTCOME"


def test_confirmed_network_failures_can_retry_within_global_limit(repo, tmp_path):
    profile, snapshot = inputs(repo, tmp_path)
    plan = plan_environment(profile, snapshot)
    calls = []

    def builder(profile, snapshot, current, output, **kwargs):
        calls.append(1)
        r = failed(current)
        r.executions[
            0
        ].stderr = "ConnectionError: temporary failure in name resolution connecting to pypi.org"
        return r

    report = run_recovery(profile, snapshot, plan, tmp_path / "network", build_fn=builder)
    assert len(calls) == 3
    assert report["rebuilds"] == 2
    assert report["termination_reason"] == "REBUILD_BUDGET"


def test_agent_model_calls_are_aggregated_across_rebuilds(repo, tmp_path):
    from corecoder.llm import LLMResponse, ToolCall
    from test_recovery_policy import proposal
    from test_runtime import ScriptedModel

    from repoready.recovery_policy import RecoveryAction
    from repoready.runtime import AgentRuntime

    profile, snapshot = inputs(repo, tmp_path)
    plan = plan_environment(profile, snapshot)
    calls = []
    answer = proposal(
        [
            RecoveryAction(type="ADD_BUILD_DEPENDENCY", packages=["Cython"]),
            RecoveryAction(type="CHANGE_BUILD_ISOLATION", enabled=False),
        ]
    )
    runtime = AgentRuntime(
        ScriptedModel(
            [
                LLMResponse(tool_calls=[ToolCall("read", "read_file", {"path": "pyproject.toml"})]),
                LLMResponse(content=answer.model_dump_json()),
            ]
        )
    )

    def builder(profile, snapshot, current, output, **kwargs):
        calls.append(1)
        r = failed(current)
        if len(calls) > 1:
            r.executions[0].stderr = "ModuleNotFoundError: No module named 'wheel'"
        return r

    report = run_recovery(
        profile,
        snapshot,
        plan,
        tmp_path / "models",
        mode="agent",
        runtime=runtime,
        build_fn=builder,
        limits=RecoveryLimits(max_model_calls=2),
    )
    assert report["model_calls"] == 2
    assert report["tool_calls"] == 1
    assert len(calls) == 2
    assert report["termination_reason"] == "MODEL_BUDGET"
    assert report["prompt_tokens"] is None
    assert report["completion_tokens"] is None


def test_rejected_resume_cannot_publish_an_unrelated_success(repo, tmp_path):
    profile, snapshot = inputs(repo, tmp_path)
    plan = plan_environment(profile, snapshot)
    unrelated = failed(plan)
    unrelated.status = "SUCCESS"
    unrelated.commit_sha = "f" * 40
    unrelated.image_id = "sha256:" + "7" * 64
    output = tmp_path / "bad-resume"
    report = run_recovery(
        profile, snapshot, plan, output, initial_result=unrelated, initial_artifact=tmp_path
    )
    assert report["termination_reason"] == "INVALID_INPUT"
    assert report["image_id"] is None
    assert not (output / "build_result.json").exists()


@pytest.mark.parametrize("value", [float("inf"), float("nan"), -1, 0, True])
def test_nonfinite_or_nonpositive_wall_budget_is_denied(value):
    with pytest.raises(ValueError):
        RecoveryLimits(total_timeout=value)


def test_hybrid_repeat(repo, tmp_path):
    from test_runtime import ScriptedModel

    from repoready.runtime import AgentRuntime

    profile, snapshot = inputs(repo, tmp_path)
    plan = plan_environment(profile, snapshot)
    report = run_recovery(
        profile,
        snapshot,
        plan,
        tmp_path / "hybrid",
        mode="agent",
        rule_first=True,
        runtime=AgentRuntime(ScriptedModel()),
        build_fn=lambda *args, **kw: failed(args[2]),
    )
    assert report["model_calls"] == 0
    assert report["termination_reason"] == "REPEATED_FAILURE"


def test_hybrid_fallback_single_budget(repo, tmp_path):
    from corecoder.llm import LLMResponse
    from test_recovery_policy import proposal
    from test_runtime import ScriptedModel

    from repoready.recovery_policy import RecoveryAction
    from repoready.runtime import AgentRuntime

    profile, snapshot = inputs(repo, tmp_path)
    plan = plan_environment(profile, snapshot)
    answer = proposal([RecoveryAction(type="ADD_BUILD_DEPENDENCY", packages=["wheel"])])
    calls = []

    def builder(profile, snapshot, current, output, **kwargs):
        calls.append(1)
        result = failed(current)
        if len(calls) > 1:
            result.executions[0].stderr = "another error"
        return result

    report = run_recovery(
        profile,
        snapshot,
        plan,
        tmp_path / "fallback",
        mode="agent",
        rule_first=True,
        runtime=AgentRuntime(ScriptedModel([LLMResponse(content=answer.model_dump_json())])),
        build_fn=builder,
    )
    assert report["model_calls"] == 1 and report["rebuilds"] == 2
    assert report["termination_reason"] == "REBUILD_BUDGET"


def test_hybrid_rule_success_zero_calls(repo, tmp_path):
    from repoready.runtime import AgentRuntime, ModelConfig

    profile, snapshot = inputs(repo, tmp_path)
    plan = plan_environment(profile, snapshot)

    def builder(p, s, current, out, **kw):
        if "Cython" not in current.build_dependencies:
            return failed(current)
        return BuildResult(
            task_id="done",
            commit_sha=current.commit_sha,
            snapshot_digest=current.snapshot_digest,
            plan_digest="new",
            status="SUCCESS",
            image_id="sha256:" + "1" * 64,
        )

    runtime = AgentRuntime(ModelConfig("disabled", "local", "http://127.0.0.1:1"))
    report = run_recovery(
        profile,
        snapshot,
        plan,
        tmp_path / "success",
        mode="agent",
        rule_first=True,
        runtime=runtime,
        build_fn=builder,
    )
    assert report["status"] == "RECOVERED" and report["model_calls"] == 0
    report = run_recovery(
        profile,
        snapshot,
        plan,
        tmp_path / "disabled",
        mode="agent",
        diagnostic_v3=True,
        runtime=runtime,
        build_fn=builder,
    )
    assert report["termination_reason"] == "PAID_DISABLED" and not report["model_calls"]


def test_hybrid_network_repeat_respects_limits(repo, tmp_path):
    from corecoder.llm import LLMResponse
    from test_recovery_policy import proposal
    from test_runtime import ScriptedModel

    from repoready.recovery_policy import RecoveryAction
    from repoready.runtime import AgentRuntime

    profile, snapshot = inputs(repo, tmp_path)
    plan = plan_environment(profile, snapshot)

    def build(p, s, current, out, **kw):
        r = failed(current)
        r.executions[
            0
        ].stderr = "ConnectionError: temporary failure in name resolution connecting to pypi.org"
        return r

    answer = proposal([RecoveryAction(type="RETRY")])
    report = run_recovery(
        profile,
        snapshot,
        plan,
        tmp_path / "net",
        mode="agent",
        rule_first=True,
        runtime=AgentRuntime(ScriptedModel([LLMResponse(content=answer.model_dump_json())])),
        build_fn=build,
    )
    assert (
        report["termination_reason"] == "REBUILD_BUDGET"
        and report["model_calls"] == 1
        and report["rebuilds"] == 2
    )


def test_hybrid_cannot_bypass_denial(repo, tmp_path, monkeypatch):
    from test_recovery_policy import proposal
    from test_runtime import ScriptedModel

    from repoready.recovery_policy import RecoveryAction
    from repoready.runtime import AgentRuntime

    profile, snapshot = inputs(repo, tmp_path)
    plan = plan_environment(profile, snapshot)
    denied = proposal([RecoveryAction(type="ADD_DECLARED_DEPENDENCY", packages=["unknown-package"])])
    monkeypatch.setattr("repoready.recovery.rule_diagnosis", lambda *a: denied)
    report = run_recovery(
        profile,
        snapshot,
        plan,
        tmp_path / "denied",
        mode="agent",
        rule_first=True,
        runtime=AgentRuntime(ScriptedModel()),
        build_fn=lambda *args, **kw: failed(args[2]),
    )
    assert (
        report["termination_reason"] == "POLICY_DENIED"
        and report["model_calls"] == 0
        and report["rebuilds"] == 0
    )


@pytest.mark.parametrize("timeout", [False, True])
def test_cross_round_token_limit_and_killed_worker(repo, tmp_path, timeout):
    from corecoder.llm import LLMResponse
    from test_recovery_policy import proposal
    from test_runtime import ScriptedModel

    from benchmarks.records import TokenLedger
    from repoready.recovery_policy import RecoveryAction
    from repoready.runtime import AgentRuntime, RuntimeLimits

    profile, snapshot = inputs(repo, tmp_path)
    plan = plan_environment(profile, snapshot)

    def build(p, s, current, out, **kw):
        r = failed(current)
        r.executions[
            0
        ].stderr = "ConnectionError: temporary failure in name resolution connecting to pypi.org"
        return r

    answer = proposal([RecoveryAction(type="RETRY")])
    runtime = AgentRuntime(
        ScriptedModel(
            [LLMResponse(content=answer.model_dump_json(), prompt_tokens=5, completion_tokens=3)],
            delay=5 if timeout else 0,
        ),
        RuntimeLimits(token_budget_cap=100, request_token_bound=100, timeout=0.3 if timeout else 10),
    )
    path = tmp_path / "requests.jsonl"
    report = run_recovery(
        profile,
        snapshot,
        plan,
        tmp_path / "ledger",
        mode="agent",
        diagnostic_v3=True,
        runtime=runtime,
        token_ledger=TokenLedger(path, 1000),
        build_fn=build,
    )
    if timeout:
        assert TokenLedger(path, 1000).available == 0
    else:
        assert report["termination_reason"] == "NOT_RUN_BUDGET" and report["model_calls"] == 1
        assert TokenLedger(path, 1000).available == 992
