import json
from dataclasses import dataclass

from corecoder.llm import LLMResponse
from test_runtime import Answer, ScriptedModel

from repoready.model_config import api_host, load_model_environment, record_model_trace
from repoready.runtime import AgentRuntime, ModelConfig, RuntimeLimits


class CredentialError(Exception):
    status_code = 400
    body = {"message": "Rejected credential p@ssword42 from encoded-user"}


@dataclass
class CredentialFailureModel:
    model: str = "offline-provider"
    api_key: str = "not-a-real-key"
    base_url: str = "https://encoded%2Duser:p%40ssword42@api.example.org/v1"

    def __call__(self):
        return self

    def chat(self, **kwargs):
        raise CredentialError()


def test_provider_error_redacts_decoded_url_credentials():
    result = AgentRuntime(CredentialFailureModel()).run("task", {}, [], Answer)
    assert result.status == "model_error"
    assert "HTTP 400" in result.error
    assert "p@ssword42" not in result.error
    assert "encoded-user" not in result.error
    assert result.model_metadata["api_host"] == "api.example.org"


def test_api_metadata_never_preserves_credentials_path_or_query():
    assert api_host("https://user:secret@api.example.org/v1/token-secret?key=hidden") == "api.example.org"
    runtime = AgentRuntime(
        ModelConfig("chosen", "private-key", "https://api.example.org/secret", temperature=0.2),
        RuntimeLimits(max_output_tokens=777),
    )
    from repoready.model_config import model_metadata

    metadata = model_metadata(runtime, "uniform-v1")
    assert metadata == {
        "model_name": "chosen",
        "api_host": "api.example.org",
        "prompt_version": "uniform-v1",
        "temperature": 0.2,
        "max_tokens": 777,
    }
    assert "private" not in json.dumps(metadata)


def test_env_does_not_override_existing_configuration(tmp_path, monkeypatch):
    path = tmp_path / ".env"
    path.write_text("REPOREADY_MODEL=file-model\nOPENAI_API_KEY=secret\nUNRELATED=bad\n")
    monkeypatch.setenv("REPOREADY_MODEL", "existing-model")
    monkeypatch.delenv("UNRELATED", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    load_model_environment(path)
    import os

    assert os.environ["REPOREADY_MODEL"] == "existing-model"
    assert "UNRELATED" not in os.environ


def test_explicit_dotenv_model_is_overridden_by_cli(repo, tmp_path, monkeypatch):
    from click.testing import CliRunner

    from repoready.analyzer import analyze_static
    from repoready.cli import main

    for key in ("OPENAI_API_KEY", "REPOREADY_MODEL", "CORECODER_MODEL"):
        monkeypatch.delenv(key, raising=False)
    path = tmp_path / "control.env"
    path.write_text("REPOREADY_MODEL=file-model\nOPENAI_API_KEY=example\n")
    captured = []

    def analyze(snapshot, runtime):
        captured.append(runtime.model_name)
        return analyze_static(snapshot)

    monkeypatch.setattr("repoready.cli.analyze_repository", analyze)
    result = CliRunner().invoke(
        main,
        [
            "--env-file",
            str(path),
            "analyze",
            str(repo),
            "--allow-root",
            str(tmp_path),
            "--model",
            "cli-model",
            "--output",
            str(tmp_path / "output"),
        ],
    )
    assert result.exit_code == 0, result.output
    assert captured == ["cli-model"]


def test_actual_stream_usage_preserves_explicit_zero_and_missing_field():
    from types import SimpleNamespace

    from repoready.runtime import _BoundedLLM

    model = _BoundedLLM.__new__(_BoundedLLM)
    model.before_request = lambda: 1
    recorded = []
    model.on_request_usage = lambda *args: recorded.append(args)
    chunk = SimpleNamespace(usage=SimpleNamespace(prompt_tokens=0, completion_tokens=None))
    model.client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kw: iter([chunk])))
    )
    assert list(model._create_stream({})) == [chunk]
    assert recorded == [(1, 0, None)]


def test_failed_call_still_records_request_with_null_usage():
    result = AgentRuntime(ScriptedModel(fail=True)).run("task", {}, [], Answer, prompt_version="shared-v1")
    assert result.status == "model_error"
    assert result.request_usage == [{"request_id": 1, "prompt_tokens": None, "completion_tokens": None}]


def test_planning_trace_does_not_precreate_builder_reserved_artifacts(repo, tmp_path, monkeypatch):
    from click.testing import CliRunner

    from repoready.builder import _check_output
    from repoready.cli import main
    from repoready.environment import BuildResult
    from repoready.planner import plan_environment
    from repoready.schemas import AgentResult

    monkeypatch.setenv("OPENAI_API_KEY", "example")

    def planned(profile, snapshot, runtime):
        plan = plan_environment(profile, snapshot)
        plan.agent_result = AgentResult(
            status="completed",
            model_calls=1,
            model_metadata={"model_name": "chosen", "prompt_version": "v1"},
            request_usage=[{"request_id": 1, "prompt_tokens": None, "completion_tokens": None}],
        )
        return plan

    def built(profile, snapshot, plan, output, **kwargs):
        _check_output(output, snapshot)
        (output / "trace.jsonl").write_text("")
        return BuildResult(
            task_id="unit",
            commit_sha=plan.commit_sha,
            snapshot_digest=plan.snapshot_digest,
            plan_digest="unit",
            status="SUCCESS",
        )

    monkeypatch.setattr("repoready.build_cli.plan_environment", planned)
    monkeypatch.setattr("repoready.build_cli.build_environment", built)
    output = tmp_path / "build"
    result = CliRunner().invoke(
        main,
        [
            "build",
            str(repo),
            "--allow-root",
            str(tmp_path),
            "--mode",
            "agent",
            "--model",
            "chosen",
            "--output",
            str(output),
        ],
    )
    assert result.exit_code == 0, result.output
    rows = [json.loads(line) for line in (output / "trace.jsonl").read_text().splitlines()]
    assert rows[0]["operation"] == "model_request"


def test_each_request_records_null_or_actual_usage_and_trace(tmp_path):
    result = AgentRuntime(ScriptedModel([LLMResponse(content='{"answer":"ok"}')])).run(
        "task", {}, [], Answer, prompt_version="v1"
    )
    assert len(result.request_usage) == 1
    assert result.request_usage[0]["prompt_tokens"] is None
    assert result.request_usage[0]["completion_tokens"] is None
    assert result.model_metadata["prompt_version"] == "v1"
    record_model_trace(tmp_path / "trace.jsonl", result, "v1")
    rows = [json.loads(line) for line in (tmp_path / "trace.jsonl").read_text().splitlines()]
    assert rows[0]["prompt_tokens"] is None
    assert rows[0]["model_name"] == "ScriptedModel"
