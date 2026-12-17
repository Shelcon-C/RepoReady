"""Parameterized regression suite for RepoReady-Bench v1.1 (Tasks 1, 2, 3, 6)."""

from __future__ import annotations

from pathlib import Path

import pytest

from benchmarks.metrics import compute_metrics
from benchmarks.records import (
    allocate_attempt_dir,
    can_afford_batch,
    config_digest,
    run_identity,
    select_attempts,
    summarize_budget,
)


def _rec(**overrides):
    base = {
        "protocol_version": "v1.1",
        "config_digest": "cfg111",
        "code_version": "code111",
        "data_version": "v1.1",
        "experiment": "exp1_fixtures",
        "sample_id": "FIX-01",
        "repository": "missing_system_dependency",
        "commit_sha": "a" * 40,
        "split": "test",
        "expected": "recoverable",
        "group": "agent",
        "model": "glm-4.5-air",
        "prompt_version": "diagnostic-v2",
        "repeat": 1,
        "attempt": 1,
        "status": "COMPLETED",
        "initial_build_status": "FAILED",
        "recovery_status": "RECOVERED",
        "readiness": "READY",
        "runnable": True,
        "false_recovery": False,
        "rebuilds": 1,
        "termination_reason": "BUILD_SUCCESS",
        "image_id": "sha256:" + "1" * 64,
        "verification_config_hash": "vcfg111",
        "stage_durations_s": {
            "clone": 0.5,
            "analyze": 0.1,
            "plan": 0.05,
            "initial_build": 20.0,
            "recovery": 12.0,
            "verification": 2.5,
        },
        "recovery_duration_s": 12.0,
        "duration_s": 14.5,
        "prompt_tokens": 10000,
        "completion_tokens": 500,
    }
    base.update(overrides)
    return base


@pytest.mark.parametrize(
    "case",
    ["version_or_model_change", "first_valid_failure_kept", "infra_retry_once", "append_only_attempt_dir"],
)
def test_run_identity_and_attempt_selection(tmp_path: Path, case: str):
    if case == "version_or_model_change":
        r1 = _rec(protocol_version="v1.0", model="old-model")
        r2 = _rec(protocol_version="v1.1", model="glm-4.5-air")
        r3 = _rec(protocol_version="v1.1", model="MiniCPM5-2B")
        assert run_identity(r1) != run_identity(r2)
        assert run_identity(r2) != run_identity(r3)
        selected = select_attempts([r1, r2, r3], protocol_version="v1.1")
        assert len(selected) == 2
    elif case == "first_valid_failure_kept":
        # A valid completed failure on attempt 1 MUST NOT be replaced by a later successful attempt 2
        a1 = _rec(
            attempt=1,
            status="COMPLETED",
            recovery_status="NOT_RECOVERED",
            readiness="NOT_VERIFIED",
            runnable=False,
        )
        a2 = _rec(
            attempt=2, status="COMPLETED", recovery_status="RECOVERED", readiness="READY", runnable=True
        )
        selected = select_attempts([a2, a1], protocol_version="v1.1")
        assert len(selected) == 1
        assert selected[0]["attempt"] == 1
        assert selected[0]["runnable"] is False
    elif case == "infra_retry_once":
        # One INFRA_ERROR followed by valid attempt 2 -> selects attempt 2, N stays 1
        a1 = _rec(
            attempt=1,
            status="INFRA_ERROR",
            error_class="TRANSIENT_NETWORK",
            runnable=False,
            readiness="NOT_VERIFIED",
        )
        a2 = _rec(attempt=2, status="COMPLETED", runnable=True, readiness="READY")
        selected = select_attempts([a1, a2], protocol_version="v1.1")
        assert len(selected) == 1
        assert selected[0]["attempt"] == 2
        # Two INFRA_ERRORs -> stays INFRA_ERROR, N stays 1
        b1 = _rec(
            sample_id="FIX-02", attempt=1, status="INFRA_ERROR", runnable=False, readiness="NOT_VERIFIED"
        )
        b2 = _rec(
            sample_id="FIX-02", attempt=2, status="INFRA_ERROR", runnable=False, readiness="NOT_VERIFIED"
        )
        b3 = _rec(sample_id="FIX-02", attempt=3, status="COMPLETED", runnable=True, readiness="READY")
        selected_b = select_attempts([b1, b2, b3], protocol_version="v1.1", max_infra_retries=1)
        assert len(selected_b) == 1
        assert selected_b[0]["status"] == "INFRA_ERROR"
        assert selected_b[0]["attempt"] == 2
    elif case == "append_only_attempt_dir":
        base = tmp_path / "raw/v1.1/exp1/FIX-01/agent/r1"
        d1, n1 = allocate_attempt_dir(base)
        (d1 / "marker.txt").write_text("attempt1", encoding="utf-8")
        d2, n2 = allocate_attempt_dir(base)
        assert n1 == 1 and n2 == 2
        assert d1 != d2
        assert (d1 / "marker.txt").read_text(encoding="utf-8") == "attempt1"


@pytest.mark.parametrize(
    "case",
    ["retry_denominator", "candidate_dedup", "version_isolation", "stage_recovery_timing"],
)
def test_metrics_denominators_dedup_and_stage_costs(tmp_path: Path, case: str):
    if case == "retry_denominator":
        rows = [
            _rec(attempt=1, status="INFRA_ERROR", runnable=False, readiness="NOT_VERIFIED"),
            _rec(attempt=2, status="COMPLETED", runnable=True, readiness="READY"),
        ]
        out = compute_metrics(rows, tmp_path / "p1", protocol_version="v1.1")
        row = out["exp1_summary"][0]
        assert row["n"] == 1
        assert row["ready"] == 1
        assert row["infra_failed"] == 0
    elif case == "candidate_dedup":
        # Shared initial-success candidate across A/B/C has same (commit, image_id, verification_config_hash)
        rows = [
            _rec(
                sample_id="EB-01",
                group=g,
                model=None if g == "rule_based" else "glm-4.5-air",
                initial_build_status="SUCCESS",
                recovery_status="INITIAL_SUCCESS",
                readiness="PARTIAL",
                runnable=True,
            )
            for g in ("rule_based", "agent", "agent_rag")
        ]
        out = compute_metrics(rows, tmp_path / "p2", protocol_version="v1.1")
        nat = out["exp2_natural"]
        assert nat["total_runs_succeeded"] == 3
        assert nat["unique_candidates"] == 1
        assert nat["unique_non_ready"] == 1
    elif case == "version_isolation":
        rows = [
            _rec(protocol_version="v1.0", sample_id="FIX-01", readiness="FAILED", runnable=False),
            _rec(protocol_version="v1.1", sample_id="FIX-01", readiness="READY", runnable=True),
        ]
        out = compute_metrics(rows, tmp_path / "p3", protocol_version="v1.1")
        assert len(out["exp1_summary"]) == 1
        assert out["exp1_summary"][0]["n"] == 1
        assert out["exp1_summary"][0]["ready"] == 1
    elif case == "stage_recovery_timing":
        # Group A paid 200s initial_build + 10s recovery; Group B reused initial_build (0s) + 10s recovery
        a = _rec(
            group="rule_based",
            model=None,
            stage_durations_s={"initial_build": 200.0, "recovery": 10.0, "verification": 2.0},
            recovery_duration_s=10.0,
            duration_s=212.0,
        )
        b = _rec(
            group="agent",
            stage_durations_s={"initial_build": 0.0, "recovery": 10.0, "verification": 2.0},
            recovery_duration_s=10.0,
            duration_s=12.0,
        )
        out = compute_metrics([a, b], tmp_path / "p4", protocol_version="v1.1")
        by_grp = {r["group"]: r for r in out["exp1_summary"]}
        assert by_grp["rule_based"]["median_recovery_s"] == by_grp["agent"]["median_recovery_s"] == 10.0


@pytest.mark.parametrize("case", ["interrupted_usage", "unknown_usage_blocks", "budget_cap_blocks"])
def test_budget_accounts_unknown_and_interrupted_usage(case: str):
    if case == "interrupted_usage":
        rows = [
            _rec(status="INTERRUPTED", prompt_tokens=30000, completion_tokens=2000),
            _rec(sample_id="FIX-02", status="COMPLETED", prompt_tokens=10000, completion_tokens=500),
        ]
        summary = summarize_budget(rows, max_paid_tokens=100000)
        assert summary["known_total_tokens"] == 42500
        assert summary["unknown_usage_runs"] == 0
        ok, _ = can_afford_batch(20000, summary)
        assert ok
    elif case == "unknown_usage_blocks":
        rows = [
            _rec(status="COMPLETED", prompt_tokens=None, completion_tokens=None),
        ]
        summary = summarize_budget(rows, max_paid_tokens=100000)
        assert summary["unknown_usage_runs"] == 1
        ok, reason = can_afford_batch(5000, summary)
        assert not ok and "unknown" in reason.lower()
    elif case == "budget_cap_blocks":
        rows = [_rec(prompt_tokens=6500000, completion_tokens=400000)]
        summary = summarize_budget(rows, max_paid_tokens=7000000)
        ok, reason = can_afford_batch(200000, summary)
        assert not ok and "budget" in reason.lower()
        assert config_digest({"a": 1, "b": 2}) == config_digest({"b": 2, "a": 1})


@pytest.mark.parametrize(
    "case", ["idempotent_commit", "fix06_tomlkit", "fix07_valid_order", "fix08_real_network"]
)
def test_fixture_contracts(tmp_path: Path, case: str):
    from benchmarks.fixtures.build_fixtures import build_all
    from repoready.analyst import analyze_static
    from repoready.environment import validate_plan
    from repoready.planner import plan_environment
    from repoready.repository import RepositoryLoader

    first = build_all(tmp_path / "fx", write_manifest=False)
    if case == "idempotent_commit":
        second = build_all(tmp_path / "fx", write_manifest=False)
        for sid in first:
            assert first[sid]["commit_sha"] == second[sid]["commit_sha"]
            assert first[sid]["source_digest"] == second[sid]["source_digest"]
    elif case == "fix06_tomlkit":
        info = first["FIX-06"]
        assert "tomlkit>=0.13,<1" not in info["plan_override"]["test_dependencies"]
        assert "tomlkit>=0.13,<1" in info["healthy_override"]["test_dependencies"]
        test_src = (Path(info["path"]) / "tests/test_fix06.py").read_text(encoding="utf-8")
        assert test_src.lstrip().startswith("import tomlkit")
    elif case == "fix07_valid_order":
        info = first["FIX-07"]
        assert info["plan_override"]["install_steps"] == ["venv", "build", "project", "runtime", "test"]
        assert info["healthy_override"]["install_steps"] == ["venv", "build", "runtime", "project", "test"]
        # Both initial and healthy plans must pass production validate_plan() without weakening rules
        snap = RepositoryLoader(tmp_path / "s7", allowed_roots=[tmp_path / "fx"]).load(
            info["path"], info["commit_sha"]
        )
        prof = analyze_static(snap)
        for ov in (info["plan_override"], info["healthy_override"]):
            pl = plan_environment(prof, snap, None)
            for k, v in ov.items():
                setattr(pl, k, v)
            validate_plan(pl, prof, snap)
    elif case == "fix08_real_network":
        info = first["FIX-08"]
        assert info["initial_network"] is False
        assert info["disable_cache"] is True
        assert info["healthy_network"] is True
        assert "simulate_initial_network_timeout" not in info


@pytest.mark.parametrize(
    "case", ["exit_zero_ready", "nonzero_or_timeout_not_ready", "independent_timing_and_labels"]
)
def test_baseline_uses_execution_evidence_and_own_timing(tmp_path: Path, case: str):
    from benchmarks.fixtures.run_verifier_bench import evaluate_baseline_from_execution

    if case == "exit_zero_ready":
        assert evaluate_baseline_from_execution(True, 0) == "READY"
        assert evaluate_baseline_from_execution(False, 0) == "NOT_READY"
    elif case == "nonzero_or_timeout_not_ready":
        assert evaluate_baseline_from_execution(True, 1) == "NOT_READY"
        assert evaluate_baseline_from_execution(True, 5) == "NOT_READY"
        assert evaluate_baseline_from_execution(True, None) == "NOT_READY"
    elif case == "independent_timing_and_labels":
        rows = [
            {
                "protocol_version": "v1.1",
                "config_digest": "c1",
                "code_version": "v",
                "data_version": "v1.1",
                "experiment": "exp2_verifier",
                "sample_id": "V04",
                "case_kind": "runtime",
                "group": "baseline",
                "model": None,
                "prompt_version": None,
                "repeat": 1,
                "attempt": 1,
                "status": "COMPLETED",
                "expected_ready": False,
                "predicted_ready": True,
                "multi_state_match": False,
                "duration_s": 0.9,
            },
            {
                "protocol_version": "v1.1",
                "config_digest": "c1",
                "code_version": "v",
                "data_version": "v1.1",
                "experiment": "exp2_verifier",
                "sample_id": "V04",
                "case_kind": "runtime",
                "group": "verifier",
                "model": None,
                "prompt_version": None,
                "repeat": 1,
                "attempt": 1,
                "status": "COMPLETED",
                "expected_ready": False,
                "predicted_ready": False,
                "multi_state_match": True,
                "duration_s": 2.4,
            },
        ]
        out = compute_metrics(rows, tmp_path / "m2", protocol_version="v1.1")
        by_g = {r["group"]: r for r in out["exp2_verifier"]}
        assert by_g["baseline"]["median_duration_s"] != by_g["verifier"]["median_duration_s"]
        assert by_g["baseline"]["fp_false_ready"] == 1


@pytest.mark.parametrize("case", ["policy_alignment", "context_isolation", "blank_shell_non_root"])
def test_downstream_group_isolation_and_policy(tmp_path: Path, case: str):
    from benchmarks.downstream import build_group_spec
    from repoready.container_shell import ContainerShell

    ws = tmp_path / "repo"
    ws.mkdir()
    img = "sha256:" + "a" * 64
    agents_md = "# Project Instructions\n\n## Verified Commands\n- `pytest tests`\n"

    a = build_group_spec("raw", workspace_dir=ws, candidate_image_id=img, agents_md_text=agents_md)
    b = build_group_spec("env_ready", workspace_dir=ws, candidate_image_id=img, agents_md_text=agents_md)
    c = build_group_spec("repoready", workspace_dir=ws, candidate_image_id=img, agents_md_text=agents_md)

    if case == "policy_alignment":
        for spec in (a, b, c):
            assert spec["user"] == "10001:10001"
            assert spec["network"] is True
            assert spec["memory_mb"] == 2048
            assert spec["cpus"] == 2.0
            assert spec["pids"] == 256
            assert spec["extra_env"] == a["extra_env"]
    elif case == "context_isolation":
        assert a["image"] == "python:3.12-slim-bookworm"
        assert b["image"] == img and c["image"] == img
        assert a["context_block"] == "" and b["context_block"] == ""
        assert "AGENTS.md" not in a["delivered_artifacts"]
        assert "AGENTS.md" not in b["delivered_artifacts"]
        assert "Verified Commands" in c["context_block"]
        assert "AGENTS.md" in c["delivered_artifacts"]
    elif case == "blank_shell_non_root":
        shell = ContainerShell.from_blank_image(ws, base_image="python:3.12-slim-bookworm")
        assert shell.user == "10001:10001"


@pytest.mark.parametrize("case", ["patch_mod_del_add", "censored_and_env_setup", "unique_eval_and_error"])
def test_patch_and_evaluation_records(tmp_path: Path, case: str):
    import subprocess

    from benchmarks.downstream import analyze_tool_trace, export_patch, summarize_downstream

    if case == "patch_mod_del_add":
        repo = tmp_path / "r"
        repo.mkdir()
        (repo / "keep.py").write_text("x = 1\n", encoding="utf-8")
        (repo / "drop.py").write_text("y = 2\n", encoding="utf-8")
        env = {
            "GIT_AUTHOR_NAME": "t",
            "GIT_AUTHOR_EMAIL": "t@t",
            "GIT_COMMITTER_NAME": "t",
            "GIT_COMMITTER_EMAIL": "t@t",
        }
        subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
        subprocess.run(["git", "add", "-A"], cwd=repo, check=True)
        subprocess.run(["git", "commit", "-q", "-m", "base"], cwd=repo, env=env, check=True)
        base_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()

        (repo / "keep.py").write_text("x = 42\n", encoding="utf-8")
        (repo / "drop.py").unlink()
        (repo / "added.py").write_text("z = 99\n", encoding="utf-8")

        patch = export_patch(repo, base_sha)
        assert "keep.py" in patch and "+x = 42" in patch
        assert "drop.py" in patch and "-y = 2" in patch
        assert "added.py" in patch and "+z = 99" in patch
    elif case == "censored_and_env_setup":
        events = [
            {"command": "python -m venv /tmp/v", "exit_code": 0, "stdout_preview": "", "stderr_preview": ""},
            {"command": "pip install pytest", "exit_code": 0, "stdout_preview": "", "stderr_preview": ""},
            {
                "command": "pytest -q",
                "exit_code": 127,
                "stdout_preview": "",
                "stderr_preview": "pytest: command not found",
            },
        ]
        m = analyze_tool_trace(events)
        assert m["env_setup_calls"] == 2
        assert m["steps_to_first_test_run"] is None and m["first_test_run_censored"] is True
        assert m["steps_to_first_green"] is None and m["first_green_censored"] is True

        events_ok = events + [
            {
                "command": "/tmp/v/bin/pytest -q",
                "exit_code": 1,
                "stdout_preview": "1 failed",
                "stderr_preview": "",
            },
            {
                "command": "/tmp/v/bin/pytest -q",
                "exit_code": 0,
                "stdout_preview": "1 passed",
                "stderr_preview": "",
            },
        ]
        m2 = analyze_tool_trace(events_ok)
        assert m2["steps_to_first_test_run"] == 4 and m2["first_test_run_censored"] is False
        assert m2["steps_to_first_green"] == 5 and m2["first_green_censored"] is False
    elif case == "unique_eval_and_error":
        rows = [
            {
                "task_id": "CD-01",
                "repository": "pallets/markupsafe",
                "split": "test",
                "group": "raw",
                "repeat": 1,
                "timestamp": "2026-12-12T00:00:01Z",
                "resolved": False,
                "eval_status": "EVAL_ERROR",
                "total_tokens": 1000,
                "duration_s": 5.0,
                "tool_calls": 2,
                "env_setup_calls": 1,
                "steps_to_first_test_run": None,
                "first_test_run_censored": True,
                "steps_to_first_green": None,
                "first_green_censored": True,
                "eval_run_id": "CD-01-raw-r1-a1-aaa",
            }
        ]
        res = summarize_downstream(rows, tmp_path / "ds_out")
        assert res["summary"][0]["eval_errors"] == 1
        assert res["summary"][0]["resolved"] == 0
        assert res["summary"][0]["first_test_censored"] == 1
