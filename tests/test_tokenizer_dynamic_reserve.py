"""Local HTTP unit tests for Plan D (official Tokenizer dynamic reservation).

NOTE: All tests in this module use a local in-process HTTP test server on 127.0.0.1
to simulate /api/paas/v4/tokenizer and /api/paas/v4/chat/completions.
Zero external network calls, zero real Tokenizer API calls, zero paid model calls.
"""

from __future__ import annotations

import json
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
from corecoder.tools.base import Tool
from pydantic import BaseModel

from benchmarks.records import PooledTokenLedger, load_config
from benchmarks.v2_runner import (
    BatchStopError,
    StopController,
    decide_resume_action,
    evaluate_paid_gate,
)
from repoready.analyzer import analyze_static
from repoready.environment import BuildExecutionResult, BuildResult
from repoready.planner import plan_environment
from repoready.recovery import RecoveryLimits, run_recovery
from repoready.repository import RepositoryLoader
from repoready.runtime import AgentRuntime, ModelConfig, RuntimeLimits


class _MiniOutput(BaseModel):
    answer: str


class _EchoTool(Tool):
    name = "echo_note"
    description = "Return a short deterministic note for unit testing"
    parameters = {
        "type": "object",
        "properties": {"topic": {"type": "string"}},
        "required": ["topic"],
        "additionalProperties": False,
    }

    def execute(self, topic: str) -> str:
        return json.dumps({"topic": topic, "note": "observed-evidence"})


def _sse_chunk(delta: dict, *, finish_reason: str | None = None, usage: dict | None = None) -> bytes:
    payload: dict = {
        "id": "chatcmpl-unit",
        "object": "chat.completion.chunk",
        "created": 1700000000,
        "model": "glm-4.5-air",
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
    }
    if usage is not None:
        payload["usage"] = usage
    return f"data: {json.dumps(payload)}\n\n".encode()


class _MockProviderServer:
    """Local HTTP test server simulating BigModel /tokenizer and /chat/completions."""

    def __init__(self, *, tokenizer_handler, chat_handler):
        self.tokenizer_requests: list[dict] = []
        self.chat_requests: list[dict] = []
        self._tok_fn = tokenizer_handler
        self._chat_fn = chat_handler
        parent = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                return

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}
                auth = self.headers.get("Authorization", "")
                if self.path.endswith("/tokenizer"):
                    parent.tokenizer_requests.append({"body": body, "auth": auth})
                    status, resp_body = parent._tok_fn(body, len(parent.tokenizer_requests))
                    raw = resp_body if isinstance(resp_body, bytes) else json.dumps(resp_body).encode("utf-8")
                    self.send_response(status)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                elif self.path.endswith("/chat/completions"):
                    parent.chat_requests.append({"body": body, "auth": auth})
                    chunks = parent._chat_fn(body, len(parent.chat_requests))
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    for chunk in chunks:
                        self.wfile.write(chunk)
                        self.wfile.flush()
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                else:
                    self.send_response(404)
                    self.end_headers()

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self._server.server_address[1]
        self.base_url = f"http://127.0.0.1:{self.port}/api/paas/v4/"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *_args):
        self._server.shutdown()
        self._server.server_close()


def _make_failed_recovery_fixture(tmp_path: Path):
    import hashlib

    repo_dir = tmp_path / "repo"
    repo_dir.mkdir(parents=True, exist_ok=True)
    (repo_dir / "setup.py").write_text("from setuptools import setup\nsetup(name='x')\n", encoding="utf-8")
    subprocess.run(["git", "init", "-q"], cwd=repo_dir, check=True)
    subprocess.run(["git", "config", "user.name", "Unit"], cwd=repo_dir, check=True)
    subprocess.run(["git", "config", "user.email", "u@local"], cwd=repo_dir, check=True)
    subprocess.run(["git", "add", "."], cwd=repo_dir, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=repo_dir, check=True)

    snapshot = RepositoryLoader(tmp_path / "ws", allowed_roots=[tmp_path]).load(str(repo_dir))
    profile = analyze_static(snapshot)
    plan = plan_environment(profile, snapshot)

    init_dir = tmp_path / "init_artifact"
    init_dir.mkdir(parents=True, exist_ok=True)
    (init_dir / "exec-0001.log").write_text("ModuleNotFoundError: No module named 'foo'\n", encoding="utf-8")
    plan_raw = plan.model_dump(mode="json")
    (init_dir / "environment_plan.json").write_text(json.dumps(plan_raw, indent=2), encoding="utf-8")
    plan_digest = hashlib.sha256(
        json.dumps(plan_raw, ensure_ascii=False, separators=(",", ":")).encode()
    ).hexdigest()
    init_result = BuildResult(
        task_id="unit-task-1",
        status="FAILED",
        failure_stage="project",
        commit_sha=snapshot.commit_sha,
        snapshot_digest=plan.snapshot_digest,
        plan_digest=plan_digest,
        executions=[
            BuildExecutionResult(
                stage="project",
                command=["pip", "install", "-e", "."],
                status="FAILED",
                exit_code=1,
                stderr="ModuleNotFoundError: No module named 'foo'",
            )
        ],
    )
    (init_dir / "build_result.json").write_text(init_result.model_dump_json(indent=2), encoding="utf-8")
    return profile, snapshot, plan, init_result, init_dir


def test_01_normal_counting_dynamic_reserve_and_release():
    """1. Normal tokenizer counting, dynamic reservation, delta audit, and unused release."""

    def tok_fn(body, _n):
        return 200, {"usage": {"prompt_tokens": 1200, "total_tokens": 1200}}

    def chat_fn(_body, _n):
        return [
            _sse_chunk({"role": "assistant", "content": '{"answer": "ok"}'}),
            _sse_chunk(
                {},
                finish_reason="stop",
                usage={"prompt_tokens": 1230, "completion_tokens": 120, "total_tokens": 1350},
            ),
        ]

    with _MockProviderServer(tokenizer_handler=tok_fn, chat_handler=chat_fn) as srv:
        mc = ModelConfig("glm-4.5-air", "unit-secret-key", srv.base_url, request_timeout=5.0)
        limits = RuntimeLimits(
            max_model_calls=2,
            max_tool_calls=2,
            timeout=15.0,
            max_context_tokens=16384,
            max_output_tokens=2048,
            token_budget_cap=10000,
            tokenizer_dynamic_reserve=True,
            request_reserve_cap=24000,
            safety_margin_ratio=0.10,
            safety_margin_min=512,
            tokenizer_timeout=5.0,
        )
        res = AgentRuntime(mc, limits).run(
            "Return JSON.",
            {"k": "v"},
            [],
            _MiniOutput,
            prompt_version="diagnostic-v3",
        )
        assert res.status == "completed", (res.error, res.tokenizer_events)
        assert res.output == {"answer": "ok"}
        assert res.tokenizer_calls == 1
        assert res.model_calls == 1
        assert len(srv.tokenizer_requests) == 1
        assert len(srv.chat_requests) == 1
        assert srv.tokenizer_requests[0]["auth"] == "Bearer unit-secret-key"
        # Shared exact model & messages
        assert srv.tokenizer_requests[0]["body"]["model"] == srv.chat_requests[0]["body"]["model"]
        assert srv.tokenizer_requests[0]["body"]["messages"] == srv.chat_requests[0]["body"]["messages"]

        req = res.request_usage[0]
        # Verify all 13 required audit fields
        assert req["request_id"] == 1
        assert req["model_name"] == "glm-4.5-air"
        assert req["api_host"] == "127.0.0.1"
        assert req["prompt_version"] == "diagnostic-v3"
        assert req["tokenizer_prompt_tokens"] == 1200
        assert req["safety_margin_tokens"] == 512  # max(512, ceil(1200 * 0.10)=120)
        assert req["reserved_tokens"] == 1200 + 512 + 2048
        assert req["actual_prompt_tokens"] == 1230
        assert req["actual_completion_tokens"] == 120
        assert req["prompt_token_delta"] == 30
        assert req["reserve_overrun"] == 0
        assert isinstance(req["tokenizer_duration_ms"], float)
        assert req["settlement_status"] == "SETTLED"
        # Secret key never leaked in audit
        assert "unit-secret-key" not in json.dumps(res.model_dump(mode="json"))


def test_02_tokenizer_timeout_and_error_fail_closed():
    """2. Tokenizer HTTP error or timeout refuses model call with zero fallback."""

    def tok_err(_body, _n):
        return 500, {"error": "internal"}

    def chat_should_not_run(_body, _n):
        raise AssertionError("Model endpoint must not be called when tokenizer fails")

    with _MockProviderServer(tokenizer_handler=tok_err, chat_handler=chat_should_not_run) as srv:
        mc = ModelConfig("glm-4.5-air", "unit-secret-key", srv.base_url, request_timeout=5.0)
        limits = RuntimeLimits(
            max_model_calls=2,
            max_tool_calls=2,
            timeout=10.0,
            max_context_tokens=16384,
            max_output_tokens=2048,
            token_budget_cap=20000,
            tokenizer_dynamic_reserve=True,
            request_reserve_cap=24000,
            tokenizer_timeout=1.0,
        )
        res = AgentRuntime(mc, limits).run("Return JSON.", {}, [], _MiniOutput)
        assert res.status == "budget_exceeded"
        assert res.tokenizer_calls == 1
        assert res.model_calls == 0
        assert len(srv.chat_requests) == 0

    # Timeout case
    def tok_slow(_body, _n):
        time.sleep(1.2)
        return 200, {"usage": {"prompt_tokens": 500}}

    with _MockProviderServer(tokenizer_handler=tok_slow, chat_handler=chat_should_not_run) as srv:
        mc = ModelConfig("glm-4.5-air", "unit-secret-key", srv.base_url, request_timeout=5.0)
        limits = RuntimeLimits(
            max_model_calls=2,
            max_tool_calls=2,
            timeout=10.0,
            max_context_tokens=16384,
            max_output_tokens=2048,
            token_budget_cap=20000,
            tokenizer_dynamic_reserve=True,
            request_reserve_cap=24000,
            tokenizer_timeout=0.3,
        )
        res = AgentRuntime(mc, limits).run("Return JSON.", {}, [], _MiniOutput)
        assert res.status == "budget_exceeded"
        assert res.tokenizer_calls == 1
        assert res.model_calls == 0
        assert len(srv.chat_requests) == 0


def test_03_multi_turn_tool_calling_messages():
    """3. Multi-turn tool calling passes exact messages/tools (including tool_calls + role=tool)."""

    def tok_fn(body, call_idx):
        return 200, {"usage": {"prompt_tokens": 1000 * call_idx}}

    def chat_fn(_body, call_idx):
        if call_idx == 1:
            return [
                _sse_chunk(
                    {
                        "role": "assistant",
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call_1",
                                "type": "function",
                                "function": {"name": "echo_note", "arguments": '{"topic": "deps"}'},
                            }
                        ],
                    }
                ),
                _sse_chunk(
                    {},
                    finish_reason="tool_calls",
                    usage={"prompt_tokens": 1010, "completion_tokens": 40, "total_tokens": 1050},
                ),
            ]
        return [
            _sse_chunk({"role": "assistant", "content": '{"answer": "verified-with-tool"}'}),
            _sse_chunk(
                {},
                finish_reason="stop",
                usage={"prompt_tokens": 2020, "completion_tokens": 50, "total_tokens": 2070},
            ),
        ]

    with _MockProviderServer(tokenizer_handler=tok_fn, chat_handler=chat_fn) as srv:
        mc = ModelConfig("glm-4.5-air", "unit-secret-key", srv.base_url, request_timeout=5.0)
        limits = RuntimeLimits(
            max_model_calls=3,
            max_tool_calls=2,
            timeout=15.0,
            max_context_tokens=16384,
            max_output_tokens=2048,
            token_budget_cap=20000,
            tokenizer_dynamic_reserve=True,
            request_reserve_cap=24000,
        )
        res = AgentRuntime(mc, limits).run("Use tool then return JSON.", {}, [_EchoTool()], _MiniOutput)
        assert res.status == "completed", (res.error, res.tokenizer_events)
        assert res.output == {"answer": "verified-with-tool"}
        assert res.tokenizer_calls == 2
        assert res.model_calls == 2
        assert res.tool_calls == 1
        # Turn 1 had tools in both tokenizer and chat requests
        assert srv.tokenizer_requests[0]["body"].get("tools") == srv.chat_requests[0]["body"].get("tools")
        assert len(srv.tokenizer_requests[0]["body"]["tools"]) == 1
        # Turn 2 forwarded assistant tool_calls + role=tool message to tokenizer identically
        turn2_msgs = srv.tokenizer_requests[1]["body"]["messages"]
        assert turn2_msgs == srv.chat_requests[1]["body"]["messages"]
        assert any(m.get("role") == "tool" for m in turn2_msgs)
        assert all(r["settlement_status"] == "SETTLED" for r in res.request_usage)


def test_04_missing_usage_leaves_unsettled_lease(tmp_path):
    """4. Missing usage from model stream freezes lease and stops recovery."""
    profile, snapshot, plan, init_result, init_dir = _make_failed_recovery_fixture(tmp_path)

    def tok_fn(_body, _n):
        return 200, {"usage": {"prompt_tokens": 1000}}

    def chat_no_usage(_body, _n):
        return [
            _sse_chunk({"role": "assistant", "content": '{"answer": "no-usage"}'}),
            _sse_chunk({}, finish_reason="stop", usage=None),
        ]

    ledger = PooledTokenLedger(
        tmp_path / "requests.jsonl", 120_000, {"dev": 120_000}, auth_grant_id="dev-calib-01"
    )
    with _MockProviderServer(tokenizer_handler=tok_fn, chat_handler=chat_no_usage) as srv:
        mc = ModelConfig("glm-4.5-air", "unit-secret-key", srv.base_url, request_timeout=5.0)
        rt = AgentRuntime(
            mc,
            RuntimeLimits(
                max_model_calls=2,
                max_tool_calls=2,
                timeout=10.0,
                max_context_tokens=16384,
                max_output_tokens=2048,
                token_budget_cap=120_000,
                tokenizer_dynamic_reserve=True,
                request_reserve_cap=24000,
            ),
        )
        rep = run_recovery(
            profile,
            snapshot,
            plan,
            tmp_path / "rec_out",
            mode="agent",
            diagnostic_v3=True,
            token_ledger=ledger.pool_view("dev"),
            allow_paid=True,
            limits=RecoveryLimits(max_rebuilds=1, max_model_calls=2, max_tool_calls=2),
            runtime=rt,
            initial_result=init_result,
            initial_artifact=init_dir,
        )
        assert rep["termination_reason"] == "UNSETTLED_USAGE"
        assert ledger.pending is not None
        assert ledger.available == 0


def test_05_actual_overrun_persists_usage_and_halts_across_restarts(tmp_path):
    """5. actual_tokens > reserved_tokens persists real usage, disables refund, halts batch & restarts."""
    profile, snapshot, plan, init_result, init_dir = _make_failed_recovery_fixture(tmp_path)

    def tok_fn(_body, _n):
        # reserve = 1000 + 512 + 2048 = 3560
        return 200, {"usage": {"prompt_tokens": 1000}}

    def chat_overrun(_body, _n):
        # actual = 2500 + 1500 = 4000 > 3560 (overrun = 440)
        return [
            _sse_chunk(
                {
                    "role": "assistant",
                    "content": json.dumps(
                        {
                            "failure_category": "PYTHON_DEPENDENCY",
                            "root_cause": "missing foo",
                            "confidence": "low",
                            "evidence_refs": ["execution:0"],
                            "knowledge_refs": [],
                            "actions": [{"type": "STOP"}],
                            "recoverable": False,
                            "explanation": "stop",
                        }
                    ),
                }
            ),
            _sse_chunk(
                {},
                finish_reason="stop",
                usage={"prompt_tokens": 2500, "completion_tokens": 1500, "total_tokens": 4000},
            ),
        ]

    raw_root = tmp_path / "raw_v2"
    req_path = raw_root / "dev01" / "requests.jsonl"
    ledger = PooledTokenLedger(req_path, 120_000, {"dev": 120_000}, auth_grant_id="dev-calib-01")
    with _MockProviderServer(tokenizer_handler=tok_fn, chat_handler=chat_overrun) as srv:
        mc = ModelConfig("glm-4.5-air", "unit-secret-key", srv.base_url, request_timeout=5.0)
        rt = AgentRuntime(
            mc,
            RuntimeLimits(
                max_model_calls=2,
                max_tool_calls=2,
                timeout=10.0,
                max_context_tokens=16384,
                max_output_tokens=2048,
                token_budget_cap=120_000,
                tokenizer_dynamic_reserve=True,
                request_reserve_cap=24000,
            ),
        )
        rep = run_recovery(
            profile,
            snapshot,
            plan,
            tmp_path / "rec_overrun",
            mode="agent",
            diagnostic_v3=True,
            token_ledger=ledger.pool_view("dev"),
            allow_paid=True,
            limits=RecoveryLimits(max_rebuilds=1, max_model_calls=2, max_tool_calls=2),
            runtime=rt,
            initial_result=init_result,
            initial_artifact=init_dir,
        )
        assert rep["termination_reason"] == "RESERVE_OVERRUN"
        assert rep["request_usage"][0]["reserve_overrun"] == 440
        assert rep["request_usage"][0]["settlement_status"] == "RESERVE_OVERRUN"
        assert ledger.spent_total == 4000
        assert ledger.overrun_halted is True
        assert ledger.available == 0

        # StopController immediately stops batch
        stopper = StopController()
        with pytest.raises(BatchStopError) as exc_stop:
            stopper.observe({"status": "COMPLETED", "termination_reason": "RESERVE_OVERRUN"}, ledger=ledger)
        assert exc_stop.value.reason == "RESERVE_OVERRUN"

        # Process restart: reloading ledger stays halted and refuses new reserve / resume / new batch
        reloaded = PooledTokenLedger(req_path, 120_000, {"dev": 120_000}, auth_grant_id="dev-calib-01")
        assert reloaded.overrun_halted is True
        assert reloaded.spent_total == 4000
        assert reloaded.available == 0
        with pytest.raises(ValueError, match="overrun"):
            reloaded.reserve("dev_pilot/EB-DEV-01/agent_kb/1", 1000, pool="dev")
        action, reason = decide_resume_action([], {"sample_id": "X"}, ledger=reloaded)
        assert action == "STOP" and "overrun" in reason

        cfg, _ = load_config(Path("benchmarks/configs/v2.0-dev-calib.json"))
        cfg["paid_enabled"] = True
        ok, cap, _, gate_reason, _ = evaluate_paid_gate(
            cfg,
            allow_paid=True,
            authorized_tokens=120_000,
            balance_tokens=6_078_160,
            accounted_tokens=4_206_525,
            budget_mode="dev_only",
            auth_grant_id="dev-calib-02",
            suites=["dev_pilot"],
            split="dev",
            raw_v2_root=raw_root,
            current_batch="dev02",
        )
        assert not ok and cap == 0 and "overrun" in gate_reason


def test_06_remaining_below_24000_succeeds_when_dynamic_reserve_fits(tmp_path):
    """6. Remaining < 24000 (e.g., 10000) still runs normally when dynamic reserve fits (4560)."""
    profile, snapshot, plan, init_result, init_dir = _make_failed_recovery_fixture(tmp_path)

    def tok_fn(_body, _n):
        # reserve = 2000 + 512 + 2048 = 4560 <= 10000
        return 200, {"usage": {"prompt_tokens": 2000}}

    def chat_fn(_body, _n):
        return [
            _sse_chunk(
                {
                    "role": "assistant",
                    "content": json.dumps(
                        {
                            "failure_category": "PYTHON_DEPENDENCY",
                            "root_cause": "missing foo",
                            "confidence": "low",
                            "evidence_refs": ["execution:0"],
                            "knowledge_refs": [],
                            "actions": [{"type": "STOP"}],
                            "recoverable": False,
                            "explanation": "stop",
                        }
                    ),
                }
            ),
            _sse_chunk(
                {},
                finish_reason="stop",
                usage={"prompt_tokens": 2050, "completion_tokens": 100, "total_tokens": 2150},
            ),
        ]

    ledger = PooledTokenLedger(
        tmp_path / "requests.jsonl", 10_000, {"dev": 10_000}, auth_grant_id="dev-calib-01"
    )
    with _MockProviderServer(tokenizer_handler=tok_fn, chat_handler=chat_fn) as srv:
        mc = ModelConfig("glm-4.5-air", "unit-secret-key", srv.base_url, request_timeout=5.0)
        rt = AgentRuntime(
            mc,
            RuntimeLimits(
                max_model_calls=2,
                max_tool_calls=2,
                timeout=10.0,
                max_context_tokens=16384,
                max_output_tokens=2048,
                token_budget_cap=10_000,
                tokenizer_dynamic_reserve=True,
                request_reserve_cap=24000,
            ),
        )
        rep = run_recovery(
            profile,
            snapshot,
            plan,
            tmp_path / "rec_low_rem",
            mode="agent",
            diagnostic_v3=True,
            token_ledger=ledger.pool_view("dev"),
            allow_paid=True,
            limits=RecoveryLimits(max_rebuilds=1, max_model_calls=2, max_tool_calls=2),
            runtime=rt,
            initial_result=init_result,
            initial_artifact=init_dir,
        )
        assert rep["termination_reason"] == "UNRECOVERABLE"
        assert rep["model_calls"] == 1
        assert rep["tokenizer_calls"] == 1
        assert ledger.spent_total == 2150
        assert ledger.available == 10_000 - 2150


def test_07_dynamic_reserve_exceeding_remaining_refuses_before_model_call():
    """7. Dynamic reserve > remaining rejects before calling model endpoint."""

    def tok_fn(_body, _n):
        # reserve = 3000 + 512 + 2048 = 5560 > remaining 4000
        return 200, {"usage": {"prompt_tokens": 3000}}

    def chat_should_not_run(_body, _n):
        raise AssertionError("Model must not be called when reserve > remaining")

    with _MockProviderServer(tokenizer_handler=tok_fn, chat_handler=chat_should_not_run) as srv:
        mc = ModelConfig("glm-4.5-air", "unit-secret-key", srv.base_url, request_timeout=5.0)
        limits = RuntimeLimits(
            max_model_calls=2,
            max_tool_calls=2,
            timeout=10.0,
            max_context_tokens=16384,
            max_output_tokens=2048,
            token_budget_cap=4000,
            tokenizer_dynamic_reserve=True,
            request_reserve_cap=24000,
        )
        res = AgentRuntime(mc, limits).run("Return JSON.", {}, [], _MiniOutput)
        assert res.status == "budget_exceeded"
        assert res.tokenizer_calls == 1
        assert res.model_calls == 0
        assert len(srv.chat_requests) == 0


def test_08_worker_interruption_and_restart_preserves_pending_lease(tmp_path):
    """8. Killed worker leaves unsettled lease; restart refuses further spending."""
    profile, snapshot, plan, init_result, init_dir = _make_failed_recovery_fixture(tmp_path)

    def tok_fn(_body, _n):
        return 200, {"usage": {"prompt_tokens": 1000}}

    def chat_hang(_body, _n):
        yield _sse_chunk({"role": "assistant", "content": '{"partial":'})
        time.sleep(5.0)

    req_path = tmp_path / "requests.jsonl"
    ledger = PooledTokenLedger(req_path, 120_000, {"dev": 120_000}, auth_grant_id="dev-calib-01")
    with _MockProviderServer(tokenizer_handler=tok_fn, chat_handler=chat_hang) as srv:
        mc = ModelConfig("glm-4.5-air", "unit-secret-key", srv.base_url, request_timeout=5.0)
        rt = AgentRuntime(
            mc,
            RuntimeLimits(
                max_model_calls=2,
                max_tool_calls=2,
                timeout=0.8,
                max_context_tokens=16384,
                max_output_tokens=2048,
                token_budget_cap=120_000,
                tokenizer_dynamic_reserve=True,
                request_reserve_cap=24000,
            ),
        )
        rep = run_recovery(
            profile,
            snapshot,
            plan,
            tmp_path / "rec_kill",
            mode="agent",
            diagnostic_v3=True,
            token_ledger=ledger.pool_view("dev"),
            allow_paid=True,
            limits=RecoveryLimits(max_rebuilds=1, max_model_calls=2, max_tool_calls=2),
            runtime=rt,
            initial_result=init_result,
            initial_artifact=init_dir,
        )
        assert rep["termination_reason"] == "UNSETTLED_USAGE"

    reloaded = PooledTokenLedger(req_path, 120_000, {"dev": 120_000}, auth_grant_id="dev-calib-01")
    assert reloaded.pending is not None
    assert reloaded.available == 0
    action, reason = decide_resume_action([], {"sample_id": "X"}, ledger=reloaded)
    assert action == "STOP" and "unresolved_ledger_lease" in reason


def test_09_cross_batch_cross_pool_same_grant_with_dev_calib_config(tmp_path):
    """9. Cross-batch / cross-pool / same-grant protection using v2.0-dev-calib.json."""
    cfg_path = Path("benchmarks/configs/v2.0-dev-calib.json")
    cfg, _ = load_config(cfg_path)
    # Default config MUST remain paid_enabled=False and request_token_bound=None
    assert cfg["paid_enabled"] is False
    assert cfg["request_token_bound"] is None
    assert cfg["dynamic_reservation"]["enabled"] is True
    assert cfg["dynamic_reservation"]["request_reserve_cap"] == 24000
    assert cfg["dynamic_reservation"]["is_provider_hard_upper_bound"] is False
    assert cfg["dynamic_reservation"]["tokenizer_billing_status"] == "unverified"

    cfg_paid = json.loads(json.dumps(cfg))
    cfg_paid["paid_enabled"] = True

    # Must refuse if someone conflates request_token_bound with request_reserve_cap
    ok_bad, cap_bad, _, reason_bad, _ = evaluate_paid_gate(
        cfg_paid,
        allow_paid=True,
        authorized_tokens=120_000,
        balance_tokens=6_078_160,
        accounted_tokens=4_206_525,
        request_token_bound_override=24000,
        budget_mode="dev_only",
        auth_grant_id="dev-calib-01",
        suites=["dev_pilot"],
        split="dev",
        raw_v2_root=tmp_path,
        current_batch="dev01",
    )
    assert not ok_bad and cap_bad == 0 and "conflate" in reason_bad

    # Batch 1 spends 70,000 under dev-calib-01
    b1 = PooledTokenLedger(
        tmp_path / "dev01/requests.jsonl", 120_000, {"dev": 120_000}, auth_grant_id="dev-calib-01"
    )
    b1.reserve("dev_pilot/EB-DEV-01/agent_only/1", 70_000, pool="dev")
    b1.settle(
        "dev_pilot/EB-DEV-01/agent_only/1",
        [{"request_id": 1, "prompt_tokens": 60_000, "completion_tokens": 10_000}],
        pool="dev",
    )

    # Batch 2 reusing dev-calib-01 gets at most 50,000
    ok2, cap2, bound2, _, _ = evaluate_paid_gate(
        cfg_paid,
        allow_paid=True,
        authorized_tokens=120_000,
        balance_tokens=6_078_160,
        accounted_tokens=4_206_525,
        budget_mode="dev_only",
        auth_grant_id="dev-calib-01",
        suites=["dev_pilot"],
        split="dev",
        raw_v2_root=tmp_path,
        current_batch="dev02",
    )
    assert ok2 and cap2 == 50_000 and bound2 is None


def test_10_legacy_fixed_bound_mode_remains_compatible():
    """10. Original non-dynamic fixed request_token_bound mode remains intact."""
    v2_cfg, _ = load_config(Path("benchmarks/configs/v2.0.json"))
    assert v2_cfg["paid_enabled"] is False
    assert v2_cfg["request_token_bound"] is None
    assert "dynamic_reservation" not in v2_cfg

    # Fixed mode still requires positive request_token_bound when token_budget_cap > 0
    with pytest.raises(ValueError, match="request token bound"):
        RuntimeLimits(token_budget_cap=10_000, request_token_bound=None)

    # Fixed mode works without calling /tokenizer
    def tok_should_not_run(_body, _n):
        raise AssertionError("Legacy fixed-bound mode must not call /tokenizer")

    def chat_fn(_body, _n):
        return [
            _sse_chunk({"role": "assistant", "content": '{"answer": "legacy-ok"}'}),
            _sse_chunk(
                {},
                finish_reason="stop",
                usage={"prompt_tokens": 500, "completion_tokens": 50, "total_tokens": 550},
            ),
        ]

    with _MockProviderServer(tokenizer_handler=tok_should_not_run, chat_handler=chat_fn) as srv:
        mc = ModelConfig("glm-4.5-air", "unit-secret-key", srv.base_url, request_timeout=5.0)
        limits = RuntimeLimits(
            max_model_calls=2,
            max_tool_calls=2,
            timeout=10.0,
            max_context_tokens=16384,
            max_output_tokens=2048,
            token_budget_cap=20_000,
            request_token_bound=10_000,
            tokenizer_dynamic_reserve=False,
        )
        res = AgentRuntime(mc, limits).run("Return JSON.", {}, [], _MiniOutput)
        assert res.status == "completed", (res.error, res.tokenizer_events)
        assert res.output == {"answer": "legacy-ok"}
        assert res.tokenizer_calls == 0
        assert res.model_calls == 1
        assert len(srv.tokenizer_requests) == 0


def test_11_v2_runner_records_tokenizer_calls_from_recovery_report(tmp_path, monkeypatch):
    """11. v2_runner.execute_cell persists tokenizer_calls into result.json and attempts.jsonl."""
    from benchmarks import v2_runner

    profile, snapshot, plan, init_result, init_dir = _make_failed_recovery_fixture(tmp_path)
    cfg, cfg_digest = load_config(Path("benchmarks/configs/v2.0-dev-calib.json"))
    cfg["paid_enabled"] = True

    from repoready.schemas import VerificationConfig

    def fake_shared_init(*_args, **_kwargs):
        return init_dir, "art-init-1", snapshot, profile, plan, init_result, VerificationConfig(), {}, False

    def fake_run_recovery(*_args, **_kwargs):
        return {
            "status": "NOT_RECOVERED",
            "rebuilds": 0,
            "termination_reason": "UNRECOVERABLE",
            "model_calls": 2,
            "tokenizer_calls": 3,
            "tool_calls": 1,
            "prompt_tokens": 1200,
            "completion_tokens": 80,
            "error": None,
            "final_artifact": str(init_dir),
        }

    monkeypatch.setattr(v2_runner, "load_or_run_shared_initial_build", fake_shared_init)
    monkeypatch.setattr(v2_runner, "run_recovery", fake_run_recovery)
    monkeypatch.setenv("OPENAI_API_KEY", "unit-secret-key")
    monkeypatch.setenv("OPENAI_BASE_URL", "http://127.0.0.1:9/api/paas/v4/")

    batch_dir = tmp_path / "batch_tok_calls"
    batch_dir.mkdir(parents=True, exist_ok=True)
    ledger = PooledTokenLedger(
        batch_dir / "requests.jsonl", 120_000, {"dev": 120_000}, auth_grant_id="dev-calib-01"
    )
    cell = v2_runner.ScheduledCell(
        experiment="dev_pilot",
        split="dev",
        sample={
            "sample_id": "EB-DEV-01",
            "url": str(tmp_path / "repo"),
            "commit": snapshot.commit_sha,
            "commit_sha": snapshot.commit_sha,
        },
        group="agent_only",
        pool="dev",
        manifest_digest="m" * 64,
        order_index=0,
    )
    rec = v2_runner.execute_cell(
        batch_dir,
        cfg,
        cfg_digest,
        "c" * 64,
        "v2-unit",
        cell,
        ledger=ledger,
        allow_paid=True,
        request_token_bound=None,
    )
    assert rec["model_calls"] == 2
    assert rec["tokenizer_calls"] == 3
    saved_result = json.loads((Path(rec["run_dir"]) / "result.json").read_text(encoding="utf-8"))
    assert saved_result["tokenizer_calls"] == 3
    attempts = [
        json.loads(line)
        for line in (batch_dir / "attempts.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert attempts[-1]["tokenizer_calls"] == 3


@pytest.mark.parametrize(
    "case_name,tok_resp,budget_cap,expected_reason",
    [
        ("service_http_500", (500, {"error": "down"}), 20_000, "TOKENIZER_SERVICE_ERROR"),
        ("count_invalid_zero", (200, {"usage": {"prompt_tokens": 0}}), 20_000, "TOKENIZER_COUNT_INVALID"),
        (
            "context_exceeded",
            (200, {"usage": {"prompt_tokens": 15_000}}),
            30_000,
            "TOKENIZER_CONTEXT_EXCEEDED",
        ),
        ("real_budget_exhausted", (200, {"usage": {"prompt_tokens": 3_000}}), 4_000, "MODEL_BUDGET"),
    ],
)
def test_12_distinct_tokenizer_error_reasons_vs_budget_exhaustion(
    tmp_path, case_name, tok_resp, budget_cap, expected_reason
):
    """12. Distinguish tokenizer service, count, context errors vs real budget exhaustion."""
    profile, snapshot, plan, init_result, init_dir = _make_failed_recovery_fixture(tmp_path)

    def tok_fn(_body, _n):
        return tok_resp

    def chat_should_not_run(_body, _n):
        raise AssertionError(f"Model must not be called for {case_name}")

    ledger = PooledTokenLedger(
        tmp_path / f"req_{case_name}.jsonl",
        budget_cap,
        {"dev": budget_cap},
        auth_grant_id="dev-calib-01",
    )
    with _MockProviderServer(tokenizer_handler=tok_fn, chat_handler=chat_should_not_run) as srv:
        mc = ModelConfig("glm-4.5-air", "unit-secret-key", srv.base_url, request_timeout=5.0)
        rt = AgentRuntime(
            mc,
            RuntimeLimits(
                max_model_calls=2,
                max_tool_calls=2,
                timeout=10.0,
                max_context_tokens=16384,
                max_output_tokens=2048,
                token_budget_cap=budget_cap,
                tokenizer_dynamic_reserve=True,
                request_reserve_cap=24000,
                tokenizer_timeout=2.0,
            ),
        )
        rep = run_recovery(
            profile,
            snapshot,
            plan,
            tmp_path / f"rec_{case_name}",
            mode="agent",
            diagnostic_v3=True,
            token_ledger=ledger.pool_view("dev"),
            allow_paid=True,
            limits=RecoveryLimits(max_rebuilds=1, max_model_calls=2, max_tool_calls=2),
            runtime=rt,
            initial_result=init_result,
            initial_artifact=init_dir,
        )
        assert rep["termination_reason"] == expected_reason
        assert rep["model_calls"] == 0
        assert rep["tokenizer_calls"] == 1
        assert len(srv.chat_requests) == 0
        assert ledger.spent_total == 0
        assert ledger.pending is None
