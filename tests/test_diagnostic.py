import json

import pytest
from corecoder.llm import LLMResponse, ToolCall
from test_planner import inputs
from test_runtime import ScriptedModel

from repoready.diagnostic import diagnose, diagnostic_tools
from repoready.environment import BuildExecutionResult, BuildResult
from repoready.failure import classify_failure
from repoready.planner import plan_environment
from repoready.runtime import AgentRuntime


def failed(plan):
    return BuildResult(
        task_id="test",
        commit_sha=plan.commit_sha,
        snapshot_digest=plan.snapshot_digest,
        plan_digest="abc",
        status="FAILED",
        failure_stage="project",
        executions=[
            BuildExecutionResult(
                status="FAILED",
                stage="project",
                command=["pip", "install", "."],
                exit_code=1,
                stderr="ModuleNotFoundError: No module named 'Cython'",
            )
        ],
    )


def test_real_runtime_diagnostic_investigates_before_proposing(repo, tmp_path):
    profile, snapshot = inputs(repo, tmp_path)
    plan = plan_environment(profile, snapshot)
    result = failed(plan)
    failure = classify_failure(result, tmp_path, plan)
    answer = {
        "failure_category": "BUILD_DEPENDENCY",
        "root_cause": "Cython is unavailable in the build environment",
        "confidence": "medium",
        "evidence_refs": ["execution:0", "file:pyproject.toml"],
        "actions": [
            {"type": "ADD_BUILD_DEPENDENCY", "packages": ["Cython"]},
            {"type": "CHANGE_BUILD_ISOLATION", "enabled": False},
        ],
        "recoverable": True,
        "explanation": "Preinstall Cython and make it visible to the backend",
    }
    runtime = AgentRuntime(
        ScriptedModel(
            [
                LLMResponse(tool_calls=[ToolCall("inspect", "read_file", {"path": "pyproject.toml"})]),
                LLMResponse(content=json.dumps(answer)),
            ]
        )
    )
    diagnosis, audit = diagnose(
        profile, snapshot, plan, result, tmp_path, failure, [], {"model_calls": 4}, runtime=runtime
    )
    assert diagnosis.actions[0].packages == ["Cython"]
    assert audit["agent_result"]["tool_calls"] == 1
    assert audit["agent_result"]["executions"][0]["name"] == "read_file"


def test_diagnostic_tools_have_no_docker_or_write_capability(repo, tmp_path):
    profile, snapshot = inputs(repo, tmp_path)
    plan = plan_environment(profile, snapshot)
    result = failed(plan)
    tools = diagnostic_tools(profile, snapshot, plan, result, tmp_path, [], None)
    assert {t.name for t in tools} == {
        "get_build_log",
        "read_file",
        "get_environment_plan",
        "get_execution_result",
        "get_recovery_history",
    }
    log = next(t for t in tools if t.name == "get_build_log")
    assert "Cython" in log.execute(index=0)
    with pytest.raises(ValueError):
        log.execute(index=50)


def test_all_diagnostic_result_views_redact_unquoted_credentials(repo, tmp_path):
    profile, snapshot = inputs(repo, tmp_path)
    plan = plan_environment(profile, snapshot)
    result = failed(plan)
    result.executions[0].stderr = "Authorization: Bearer FAKE_EXAMPLE\npassword=FAKE_EXAMPLE"
    tools = diagnostic_tools(profile, snapshot, plan, result, tmp_path, [], None)
    data = next(t for t in tools if t.name == "get_execution_result").execute(index=0)
    assert "FAKE_EXAMPLE" not in data


def test_history_tool_redacts_nested_execution_values(repo, tmp_path):
    profile, snapshot = inputs(repo, tmp_path)
    plan = plan_environment(profile, snapshot)
    result = failed(plan)
    history = [{"result": {"stderr": "Authorization: Bearer HIDDEN_EXAMPLE\npassword=HIDDEN_EXAMPLE"}}]
    tools = diagnostic_tools(profile, snapshot, plan, result, tmp_path, history, None)
    assert "HIDDEN_EXAMPLE" not in next(t for t in tools if t.name == "get_recovery_history").execute()


def test_rule_uses_declared_missing_pip_check_package(repo, tmp_path):
    from repoready.diagnostic import rule_diagnosis

    profile, snapshot = inputs(repo, tmp_path)
    plan = plan_environment(profile, snapshot)
    result = failed(plan)
    result.failure_stage = "pip_check"
    result.executions[0].stage = "pip_check"
    result.executions[0].stderr = "sample 0.1 requires click, which is not installed"
    failure = classify_failure(result, tmp_path, plan)
    p = rule_diagnosis(profile, snapshot, plan, failure)
    assert p.actions[0].type == "ADD_DECLARED_DEPENDENCY"
    assert p.actions[0].packages == ["click>=8"]


def test_injection_evidence_requires_wire(repo, tmp_path):
    from test_recovery_policy import proposal

    from repoready.recovery_policy import RecoveryAction
    from repoready.retrieval import KnowledgeRetriever

    profile, snapshot = inputs(repo, tmp_path)
    plan = plan_environment(profile, snapshot)
    result = failed(plan)
    failure = classify_failure(result, tmp_path, plan)
    search = KnowledgeRetriever()
    answer = proposal([RecoveryAction(type="ADD_BUILD_DEPENDENCY", packages=["Cython"])])
    _, audit = diagnose(
        profile,
        snapshot,
        plan,
        result,
        tmp_path,
        failure,
        [],
        {},
        runtime=AgentRuntime(ScriptedModel([LLMResponse(content=answer.model_dump_json())])),
        retriever=search,
        inject_knowledge=True,
    )
    assert len(search.records) == 1
    row = audit["retrievals"][0]
    assert row["returned_ids"] and not row["results"]
    assert audit["prompt_version"] == "diagnostic-v3"


def test_injected_search_once_per_round(repo, tmp_path, monkeypatch):
    """Local SSE transport fixture only, no model or provider access."""
    from http.server import BaseHTTPRequestHandler, HTTPServer
    from threading import Thread

    from test_recovery_policy import proposal

    from repoready.recovery_policy import RecoveryAction
    from repoready.retrieval import KnowledgeRetriever
    from repoready.runtime import ModelConfig, RuntimeLimits

    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    wire = []

    class Local(BaseHTTPRequestHandler):
        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            wire.append(payload)
            hits = json.loads(payload["messages"][1]["content"].split("\n", 1)[1])["knowledge_context"]
            answer = proposal([RecoveryAction(type="ADD_BUILD_DEPENDENCY", packages=["Cython"])])
            answer.knowledge_refs = [h["id"] for h in hits[:1]]
            chunk = dict(
                id="local",
                object="chat.completion.chunk",
                created=1,
                model="local",
                choices=[dict(index=0, delta=dict(content=answer.model_dump_json()), finish_reason="stop")],
                usage=dict(prompt_tokens=5, completion_tokens=3, total_tokens=8),
            )
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.wfile.write(("data: " + json.dumps(chunk) + "\n\ndata: [DONE]\n\n").encode())

    profile, snapshot = inputs(repo, tmp_path)
    plan = plan_environment(profile, snapshot)
    result = failed(plan)
    failure = classify_failure(result, tmp_path, plan)
    kb = KnowledgeRetriever()
    with HTTPServer(("127.0.0.1", 0), Local) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            runtime = AgentRuntime(
                ModelConfig("local", "local", f"http://127.0.0.1:{server.server_port}/v1"),
                RuntimeLimits(
                    token_budget_cap=100,
                    request_token_bound=100,
                    max_context_tokens=16384,
                    max_output_tokens=2048,
                ),
            )
            for inject in (False, True):
                _, audit = diagnose(
                    profile,
                    snapshot,
                    plan,
                    result,
                    tmp_path,
                    failure,
                    [],
                    {},
                    runtime=runtime,
                    retriever=kb,
                    diagnostic_v3=True,
                    inject_knowledge=inject,
                )
                assert len(kb.records) == int(inject)
                req = audit["agent_result"]["request_usage"][0]
                assert req["prompt_tokens"] == 5 and req["completion_tokens"] == 3
                assert bool(req["sent_ids"]) == inject
                if inject:
                    hit = audit["retrievals"][0]
                    assert hit["cited_ids"] == req["sent_ids"][:1] and hit["results"]
            assert wire[0]["tools"] == wire[1]["tools"]
            assert "search_knowledge" not in json.dumps(wire[0]["tools"])
        finally:
            server.shutdown()
            thread.join()
