import json
from pathlib import Path

import pytest

from benchmarks.select_v2 import stratum


def test_split():
    assert stratum(False, ["tests"], ["dev"], "setuptools.build_meta") == "Easy"
    assert stratum(False, ["tests"], ["src/a.py"], "") == "Medium"
    assert stratum(True, ["tests"], [], "") == "Hard"


def test_verifier_denominators():
    from collections import Counter

    from benchmarks.fixtures.run_verifier_bench import cases

    assert Counter(r["kind"] for r in cases().values()) == {
        "runtime": 12,
        "stress": 2,
        "guard": 2,
        "policy": 4,
    }
    assert sum(r["expected"] == "READY" for r in cases().values()) == 5


def test_test_start_evidence():
    from benchmarks.downstream import analyze_tool_trace

    events = [
        dict(command="python -m pytest", exit_code=1, stderr_preview="No module named pytest")
        for _ in range(7)
    ]
    events.append(dict(command="pytest", exit_code=1, stdout_preview="1 failed"))
    events.extend([{}] * 7)
    events.append(dict(command="pytest", exit_code=0, stdout_preview="1 passed"))
    result = analyze_tool_trace(events)
    assert result["steps_to_first_test_run"] == 8 and result["calls_before_test"] == 7
    assert result["steps_to_first_green"] == 16


def test_ledger(tmp_path):
    import pytest

    from benchmarks.records import TokenLedger

    path = tmp_path / "requests.jsonl"
    ledger = TokenLedger(path, 120)
    ledger.reserve("dev/1", 100)
    with pytest.raises(ValueError):
        TokenLedger(path, 120).reserve("dev/2", 1)
    ledger.settle("dev/1", [dict(request_id=1, prompt_tokens=13, completion_tokens=7)])
    assert TokenLedger(path, 120).available == 100
    with pytest.raises(ValueError):
        ledger.reserve("dev/1", 1)
    ledger.reserve("dev/2", 100)
    with pytest.raises(ValueError):
        ledger.settle("dev/2", [dict(request_id=1, prompt_tokens=None, completion_tokens=0)])
    assert TokenLedger(path, 120).available == 0


def test_v2_resume_and_billing(tmp_path):
    from benchmarks.records import allocate_attempt_dir, run_identity, select_attempts

    a = dict(
        protocol_version="v2.0",
        manifest_digest="one",
        split="test",
        commit_sha="a",
        attempt=1,
        status="INFRA_ERROR",
        prompt_tokens=3,
    )
    b = dict(a, attempt=2, status="COMPLETED", prompt_tokens=5)
    assert select_attempts([a, b]) == [b]
    assert sum(x["prompt_tokens"] for x in [a, b]) == 8
    for field in ("commit_sha", "manifest_digest", "split"):
        assert run_identity(a) != run_identity(dict(a, **{field: "other"}))
    first, _ = allocate_attempt_dir(tmp_path)
    (first / "old").write_text("original")
    assert allocate_attempt_dir(tmp_path)[1] == 2
    assert (first / "old").read_text() == "original"


def test_history_audit_missing_evidence(tmp_path):
    from benchmarks.audit_v11 import searches
    from benchmarks.metrics import compute_metrics

    assert searches({}) is None and searches({"retrievals": []}) == 0
    a = dict(
        experiment="exp1_control",
        sample_id="c1",
        group="agent",
        protocol_version="v1.1",
        status="COMPLETED",
        initial_build_status="SUCCESS",
        readiness="FAILED",
        attempt=2,
    )
    r = compute_metrics([dict(a, attempt=1, status="INFRA_ERROR"), a], tmp_path, protocol_version="v1.1")[
        "exp2_natural"
    ]
    assert r["unique_non_ready"] == 1 and r["strict_false_ready_with_baseline_zero"] is None


def test_policy_denial_is_not_voluntary_stop():
    from benchmarks.metrics import voluntary_stop

    assert not voluntary_stop(dict(termination_reason="POLICY_DENIED"))
    assert voluntary_stop(dict(termination_reason="UNRECOVERABLE"))


def test_split_is_disjoint_and_order_invariant():
    from benchmarks.select_v2 import select_candidates

    rows = [
        dict(repository=x, revision=str(i), dm="pip")
        for i, x in enumerate(("old/project", "OLD/PROJECT", "new/a", "new/b"))
    ]
    seen = {"https://github.com/Old/Project.git/"}
    pool = select_candidates(rows, rows[-1:], seen)
    assert pool == select_candidates(rows[::-1], rows[-1:], seen)
    assert {r["repository"] for r in pool} == {"new/a", "new/b"}
    assert {r["repository"] for r in pool if r["hard"]} == {"new/b"}


def test_test_start_evidence_rejects_preflight():
    from benchmarks.downstream import analyze_tool_trace

    for msg in (
        "No module named pytest",
        "_FailedTest Ran 1 test in 0s",
        "ERROR collecting tests",
        "1 skipped",
        "0 passed",
        "can't cd",
        "",
    ):
        m = analyze_tool_trace([dict(command="pytest", exit_code=1, stdout_preview=msg)])
        assert m["first_attempt_index"] == 1 and m["first_test_run_censored"] and m["first_green_censored"]


def test_no_paid_capacity_without_current_numbers():
    from benchmarks.records import authorized_limit

    assert authorized_limit() == 0
    assert authorized_limit(authorized=True, balance=6_000_000, accounted=1) == 0
    assert authorized_limit(authorized=2_000_000, balance=3_040_000, accounted=1) == 40_000
    assert authorized_limit(authorized=2_000_000, balance=6_000_000, accounted=6_970_000) == 30_000


def test_pooled_ledger_caps_scaling_and_restart(tmp_path):
    import pytest

    from benchmarks.records import PooledTokenLedger, compute_pool_caps

    bcfg = {"dev": 120_000, "e1": 1_080_000, "e2": 700_000, "retry": 100_000, "additional_limit": 2_000_000}
    scaled = compute_pool_caps(bcfg, 1_000_000)
    assert scaled == {"dev": 60_000, "e1": 540_000, "e2": 350_000, "retry": 50_000}
    rolled = compute_pool_caps(bcfg, 2_000_000, dev_rollover_to_e1=50_000)
    assert rolled["dev"] == 70_000 and rolled["e1"] == 1_130_000
    with pytest.raises(ValueError):
        compute_pool_caps(bcfg, 2_000_000, dev_rollover_to_e1=120_001)

    path = tmp_path / "requests.jsonl"
    ledger = PooledTokenLedger(path, 200, {"e1": 120, "e2": 100})
    e1_view = ledger.pool_view("e1")
    e2_view = ledger.pool_view("e2")
    assert e1_view.available == 120 and e2_view.available == 100
    e1_view.reserve("e1/E-01/1", 100)
    # Pending lease blocks all pools including reload
    assert e2_view.available == 0
    with pytest.raises(ValueError):
        PooledTokenLedger(path, 200, {"e1": 120, "e2": 100}).pool_view("e2").reserve("e2/1", 10)
    e1_view.settle("e1/E-01/1", [{"request_id": 1, "prompt_tokens": 70, "completion_tokens": 10}])
    # Reload preserves exact pool & global balances
    reloaded = PooledTokenLedger(path, 200, {"e1": 120, "e2": 100})
    assert reloaded.pool_available("e1") == 40
    assert reloaded.pool_available("e2") == 100
    with pytest.raises(ValueError):
        reloaded.pool_view("e1").reserve("e1/E-02/1", 50)  # exceeds e1 remaining 40
    # Incomplete usage locks all subsequent grants
    reloaded.pool_view("e2").reserve("e2/FIX-01/1", 50)
    with pytest.raises(ValueError):
        reloaded.pool_view("e2").settle(
            "e2/FIX-01/1", [{"request_id": 1, "prompt_tokens": None, "completion_tokens": 5}]
        )
    assert PooledTokenLedger(path, 200, {"e1": 120, "e2": 100}).available == 0


def test_v2_paid_gate_fail_closed():
    from benchmarks.v2_runner import evaluate_paid_gate

    cfg_off = {"paid_enabled": False, "request_token_bound": 20_000}
    ok, cap, _, reason, _ = evaluate_paid_gate(
        cfg_off,
        allow_paid=True,
        authorized_tokens=1_500_000,
        balance_tokens=6_000_000,
        accounted_tokens=4_175_663,
    )
    assert not ok and cap == 0 and "paid_enabled" in reason

    cfg_no_bound = {"paid_enabled": True, "request_token_bound": None}
    ok, cap, _, reason, _ = evaluate_paid_gate(
        cfg_no_bound,
        allow_paid=True,
        authorized_tokens=1_500_000,
        balance_tokens=6_000_000,
        accounted_tokens=4_175_663,
    )
    assert not ok and cap == 0 and "request_token_bound" in reason

    cfg_on = {"paid_enabled": True, "request_token_bound": 20_000}
    ok, cap, _, _, _ = evaluate_paid_gate(
        cfg_on,
        allow_paid=False,
        authorized_tokens=1_500_000,
        balance_tokens=6_000_000,
        accounted_tokens=4_175_663,
    )
    assert not ok and cap == 0

    ok, cap, bound, reason, _ = evaluate_paid_gate(
        cfg_on,
        allow_paid=True,
        authorized_tokens=1_500_000,
        balance_tokens=6_000_000,
        accounted_tokens=4_175_663,
    )
    assert ok and cap == 1_500_000 and bound == 20_000 and reason == "OK"


def test_v2_schedule_order_and_parity_rotation():
    from benchmarks.v2_runner import build_schedule

    cells, digests = build_schedule(["e1", "e2"], split="test")
    e1_cells = [c for c in cells if c.experiment == "e1"]
    e2_cells = [c for c in cells if c.experiment == "e2"]
    assert len(e1_cells) == 45 and len(e2_cells) == 40
    assert "e1" in digests and "e2" in digests
    assert [c.group for c in e1_cells[:3]] == ["static", "rule", "hybrid"]
    assert [c.group for c in e1_cells[3:6]] == ["static", "hybrid", "rule"]
    assert [c.group for c in e2_cells[:4]] == ["rule", "agent", "agent_injected", "hybrid"]
    assert [c.group for c in e2_cells[4:8]] == ["agent", "agent_injected", "hybrid", "rule"]

    dev_cells, _ = build_schedule(["dev_pilot"], split="dev")
    assert len(dev_cells) == 10
    assert [c.sample["sample_id"] for c in dev_cells[::2]] == [
        "EB-DEV-01",
        "EB-DEV-02",
        "EB-DEV-03",
        "EB-DEV-04",
        "EB-DEV-05",
    ]
    assert [c.group for c in dev_cells[:2]] == ["agent", "agent_injected"]


def test_v2_stop_controller_and_resume_semantics(tmp_path):
    import pytest

    from benchmarks.records import PooledTokenLedger
    from benchmarks.v2_runner import BatchStopError, StopController, decide_resume_action

    rd = tmp_path / "run_ok"
    rd.mkdir()
    stopper = StopController(max_consecutive_service_errors=2)
    stopper.observe({"status": "INFRA_ERROR", "error_class": "TRANSIENT_API", "run_dir": str(rd)})
    stopper.observe(
        {
            "status": "COMPLETED",
            "experiment": "e1",
            "sample_id": "E-01",
            "group": "static",
            "attempt": 1,
            "run_dir": str(rd),
        }
    )
    assert stopper.consecutive_service_errors == 0
    stopper.observe({"status": "INFRA_ERROR", "error_class": "TRANSIENT_DOCKER", "run_dir": str(rd)})
    with pytest.raises(BatchStopError) as exc:
        stopper.observe({"status": "INFRA_ERROR", "error_class": "TRANSIENT_API", "run_dir": str(rd)})
    assert exc.value.reason == "CONSECUTIVE_SERVICE_ERRORS"
    assert exc.value.last_key["sample_id"] == "E-01"

    with pytest.raises(BatchStopError) as exc2:
        StopController().observe({"status": "COMPLETED", "cleanup_pending": ["cid1"], "run_dir": str(rd)})
    assert exc2.value.reason == "UNCONFIRMED_CONTAINER_CLEANUP"

    probe = {
        "protocol_version": "v2.0",
        "config_digest": "c1",
        "config_sha256": "c1full",
        "code_version": "18779be",
        "data_version": "v2.0",
        "experiment": "e1",
        "sample_id": "E-01",
        "group": "hybrid",
        "model": "glm-4.5-air",
        "prompt_version": "diagnostic-v3",
        "repeat": 1,
        "manifest_digest": "m1",
        "split": "test",
        "commit_sha": "sha1",
    }
    assert decide_resume_action([], probe)[0] == "RUN"
    assert decide_resume_action([{**probe, "attempt": 1, "status": "COMPLETED"}], probe)[0] == "SKIP"
    assert (
        decide_resume_action(
            [{**probe, "attempt": 1, "status": "NOT_RUN_BUDGET", "termination_reason": "NOT_RUN_BUDGET"}],
            probe,
        )[0]
        == "SKIP"
    )
    transient = [{**probe, "attempt": 1, "status": "INFRA_ERROR", "error_class": "TRANSIENT_API"}]
    assert decide_resume_action(transient, probe, max_infra_retries=1)[0] == "RUN"
    # Unresolved ledger blocks retry
    ledger = PooledTokenLedger(tmp_path / "req.jsonl", 100, {"e1": 100})
    ledger.reserve("e1/E-01/1", 50, pool="e1")
    assert decide_resume_action(transient, probe, max_infra_retries=1, ledger=ledger)[0] == "STOP"


def test_v2_freeze_binding_and_metrics_recomputation(tmp_path):
    import pytest

    from benchmarks.metrics import compute_v2_metrics
    from benchmarks.records import full_digest, load_config
    from benchmarks.v2_runner import BatchStopError, build_schedule, write_or_verify_freeze

    cfg, cfg_d = load_config(Path("benchmarks/configs/v2.0.json"))
    cfg_sha = full_digest(cfg)
    cells, digests = build_schedule(["e1", "e2"], split="test")
    batch_dir = tmp_path / "batch01"
    f1 = write_or_verify_freeze(
        batch_dir,
        cfg,
        cfg_d,
        cfg_sha,
        suites=["e1", "e2"],
        split="test",
        cells=cells,
        manifest_digests=digests,
        global_cap=0,
        pool_caps={"dev": 0, "e1": 0, "e2": 0, "retry": 0},
        allow_dirty_code=True,
    )
    assert f1["scheduled_cells"] == 85
    # Mismatched pool_caps must raise FREEZE_MISMATCH
    with pytest.raises(BatchStopError) as exc:
        write_or_verify_freeze(
            batch_dir,
            cfg,
            cfg_d,
            cfg_sha,
            suites=["e1", "e2"],
            split="test",
            cells=cells,
            manifest_digests=digests,
            global_cap=100,
            pool_caps={"dev": 100, "e1": 0, "e2": 0, "retry": 0},
            allow_dirty_code=True,
        )
    assert exc.value.reason == "FREEZE_MISMATCH"

    # Metrics recomputation on partial batch: 1 rule strict_delivered, 1 hybrid NOT_RUN_BUDGET
    (batch_dir / "attempts.jsonl").write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "protocol_version": "v2.0",
                        "config_digest": cfg_d,
                        "config_sha256": cfg_sha,
                        "code_version": "18779be",
                        "data_version": "v2.0",
                        "experiment": "e1",
                        "sample_id": "E-01",
                        "group": "rule",
                        "model": None,
                        "prompt_version": None,
                        "repeat": 1,
                        "attempt": 1,
                        "manifest_digest": digests["e1"],
                        "split": "test",
                        "commit_sha": cells[0].sample["commit_sha"],
                        "status": "COMPLETED",
                        "readiness": "READY",
                        "delivery_status": "DELIVERED",
                        "workspace_validated": True,
                        "strict_delivered": True,
                        "runnable": True,
                    }
                ),
                json.dumps(
                    {
                        "protocol_version": "v2.0",
                        "config_digest": cfg_d,
                        "config_sha256": cfg_sha,
                        "code_version": "18779be",
                        "data_version": "v2.0",
                        "experiment": "e1",
                        "sample_id": "E-01",
                        "group": "hybrid",
                        "model": "glm-4.5-air",
                        "prompt_version": "diagnostic-v3",
                        "repeat": 1,
                        "attempt": 1,
                        "manifest_digest": digests["e1"],
                        "split": "test",
                        "commit_sha": cells[0].sample["commit_sha"],
                        "status": "NOT_RUN_BUDGET",
                        "readiness": "NOT_VERIFIED",
                        "delivery_status": "NOT_DELIVERED",
                        "workspace_validated": False,
                        "strict_delivered": False,
                        "runnable": False,
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    out1 = tmp_path / "m1"
    out2 = tmp_path / "m2"
    r1 = compute_v2_metrics(batch_dir, out1)
    compute_v2_metrics(batch_dir, out2)
    assert r1["coverage"][0]["expected_cells"] == 45
    assert r1["coverage"][1]["expected_cells"] == 40
    assert r1["paired_deltas"][0]["n_pair"] == 0
    assert r1["paired_deltas"][0]["missing_bound_low"] <= r1["paired_deltas"][0]["missing_bound_high"]
    for fname in (
        "e1_matrix.csv",
        "e1_by_stratum.csv",
        "e2_matrix.csv",
        "paired_deltas.csv",
        "coverage.csv",
        "budget.json",
        "summary.md",
    ):
        assert (out1 / fname).read_text(encoding="utf-8") == (out2 / fname).read_text(encoding="utf-8")


def test_dev_only_budget_mode_and_formal_rejection():
    import pytest

    from benchmarks.records import compute_pool_caps
    from benchmarks.v2_runner import evaluate_paid_gate

    bcfg = {"dev": 120_000, "e1": 1_080_000, "e2": 700_000, "retry": 100_000, "additional_limit": 2_000_000}
    dev_caps = compute_pool_caps(bcfg, 120_000, budget_mode="dev_only")
    assert dev_caps == {"dev": 120_000, "e1": 0, "e2": 0, "retry": 0}
    assert compute_pool_caps(bcfg, 500_000, budget_mode="dev_only") == {
        "dev": 120_000,
        "e1": 0,
        "e2": 0,
        "retry": 0,
    }
    with pytest.raises(ValueError):
        compute_pool_caps(bcfg, 120_000, budget_mode="dev_only", dev_rollover_to_e1=10_000)

    assert compute_pool_caps(bcfg, 2_000_000, budget_mode="formal") == {
        "dev": 120_000,
        "e1": 1_080_000,
        "e2": 700_000,
        "retry": 100_000,
    }

    cfg_on = {"paid_enabled": True, "request_token_bound": 20_000, "budget": bcfg}
    ok, cap, _, reason, _ = evaluate_paid_gate(
        cfg_on,
        allow_paid=True,
        authorized_tokens=120_000,
        balance_tokens=6_000_000,
        accounted_tokens=4_175_663,
        budget_mode="dev_only",
        suites=["e1"],
        split="test",
    )
    assert not ok and cap == 0 and "dev_only" in reason

    ok, cap, bound, reason, _ = evaluate_paid_gate(
        cfg_on,
        allow_paid=True,
        authorized_tokens=120_000,
        balance_tokens=6_000_000,
        accounted_tokens=4_175_663,
        budget_mode="dev_only",
        suites=["dev_pilot"],
        split="dev",
    )
    assert ok and cap == 120_000 and bound == 20_000 and reason == "OK"


def test_freeze_request_token_bound_and_cli_consistency(tmp_path):
    import pytest

    from benchmarks.records import full_digest, load_config
    from benchmarks.v2_runner import (
        BatchStopError,
        build_schedule,
        evaluate_paid_gate,
        write_or_verify_freeze,
    )

    cfg_on = {
        "paid_enabled": True,
        "request_token_bound": 20_000,
        "budget": {"dev": 120_000, "additional_limit": 2_000_000},
    }
    ok, _, _, reason, _ = evaluate_paid_gate(
        cfg_on,
        allow_paid=True,
        authorized_tokens=120_000,
        balance_tokens=6_000_000,
        accounted_tokens=4_175_663,
        request_token_bound_override=25_000,
        budget_mode="dev_only",
        suites=["dev_pilot"],
        split="dev",
    )
    assert not ok and "disagrees" in reason

    cfg, cfg_d = load_config(Path("benchmarks/configs/v2.0.json"))
    cfg_sha = full_digest(cfg)
    cells, digests = build_schedule(["e1"], split="test")
    batch_dir = tmp_path / "b_freeze"
    f = write_or_verify_freeze(
        batch_dir,
        cfg,
        cfg_d,
        cfg_sha,
        suites=["e1"],
        split="test",
        cells=cells,
        manifest_digests=digests,
        global_cap=0,
        pool_caps={"dev": 0, "e1": 0, "e2": 0, "retry": 0},
        budget_mode="formal",
        request_token_bound=20_000,
        allow_dirty_code=True,
    )
    assert f["request_token_bound"] == 20_000 and f["budget_mode"] == "formal"
    with pytest.raises(BatchStopError) as exc:
        write_or_verify_freeze(
            batch_dir,
            cfg,
            cfg_d,
            cfg_sha,
            suites=["e1"],
            split="test",
            cells=cells,
            manifest_digests=digests,
            global_cap=0,
            pool_caps={"dev": 0, "e1": 0, "e2": 0, "retry": 0},
            budget_mode="formal",
            request_token_bound=24_000,
            allow_dirty_code=True,
        )
    assert exc.value.reason == "FREEZE_MISMATCH"


def test_cross_batch_accounting_prevents_double_spend(tmp_path):
    from benchmarks.records import PooledTokenLedger
    from benchmarks.v2_runner import evaluate_paid_gate

    raw_root = tmp_path / "raw_v2"
    a_ledger = PooledTokenLedger(raw_root / "batch_a/requests.jsonl", 2_000_000, {"e1": 2_000_000})
    a_ledger.reserve("e1/E-01/1", 1_950_000, pool="e1")
    a_ledger.settle(
        "e1/E-01/1",
        [{"request_id": 1, "prompt_tokens": 1_900_000, "completion_tokens": 50_000}],
        pool="e1",
    )

    cfg = {
        "paid_enabled": True,
        "request_token_bound": 20_000,
        "budget": {"additional_limit": 2_000_000, "dev": 120_000},
    }
    # Reusing the same default grant after 1.95M spent refuses additional 200k under that grant
    ok_same, cap_same, _, _, cross_same = evaluate_paid_gate(
        cfg,
        allow_paid=True,
        authorized_tokens=200_000,
        balance_tokens=9_000_000,
        accounted_tokens=4_175_663,
        raw_v2_root=raw_root,
        current_batch="batch_b",
    )
    assert not ok_same and cap_same == 0 and cross_same["prior_spent_tokens"] == 1_950_000

    # Explicit new grant is still bounded by the 2M additional limit (2_000_000 - 1_950_000 = 50_000)
    ok, cap, _, _, cross = evaluate_paid_gate(
        cfg,
        allow_paid=True,
        authorized_tokens=200_000,
        balance_tokens=9_000_000,
        accounted_tokens=4_175_663,
        auth_grant_id="grant-extra-1",
        raw_v2_root=raw_root,
        current_batch="batch_b",
    )
    assert ok and cap == 50_000 and cross["prior_spent_tokens"] == 1_950_000

    a_ledger.reserve("e1/E-02/1", 20_000, pool="e1")
    ok2, cap2, _, reason2, _ = evaluate_paid_gate(
        cfg,
        allow_paid=True,
        authorized_tokens=200_000,
        balance_tokens=9_000_000,
        accounted_tokens=4_175_663,
        raw_v2_root=raw_root,
        current_batch="batch_b",
    )
    assert not ok2 and cap2 == 0 and "unresolved" in reason2


def test_initial_build_retry_dir_is_reused_and_stop_on_unknown_usage(tmp_path):
    import pytest

    from benchmarks.records import PooledTokenLedger
    from benchmarks.v2_runner import BatchStopError, StopController, _find_completed_initial_dir

    init_base = tmp_path / "initial_builds/e1/E-01/art123"
    init_base.mkdir(parents=True)
    retry_a1 = init_base.parent / "art123_retry/a1"
    retry_a1.mkdir(parents=True)
    (retry_a1 / "initial_meta.json").write_text("{}", encoding="utf-8")
    assert _find_completed_initial_dir(init_base, "art123") == retry_a1

    rd = tmp_path / "r_dir"
    rd.mkdir()
    with pytest.raises(BatchStopError) as exc:
        StopController().observe(
            {
                "status": "COMPLETED",
                "model_calls": 2,
                "prompt_tokens": None,
                "completion_tokens": 10,
                "run_dir": str(rd),
            }
        )
    assert exc.value.reason == "UNKNOWN_TOKEN_USAGE"

    ledger = PooledTokenLedger(tmp_path / "req.jsonl", 100, {"dev": 100})
    ledger.reserve("dev/1", 50, pool="dev")
    with pytest.raises(BatchStopError) as exc2:
        StopController().observe({"status": "COMPLETED", "run_dir": str(rd)}, ledger=ledger)
    assert exc2.value.reason == "LEDGER_UNRESOLVED"


def test_dev_sample_selection_picks_first_failing_and_rejects_test(tmp_path, monkeypatch):
    import pytest

    from benchmarks import v2_runner
    from repoready.environment import BuildResult, EnvironmentPlan
    from repoready.failure import FailureReport

    samples = [
        {"sample_id": "EB-DEV-02", "split": "dev", "commit_sha": "b" * 40, "url": "https://example.com/b"},
        {"sample_id": "EB-DEV-01", "split": "dev", "commit_sha": "a" * 40, "url": "https://example.com/a"},
        {"sample_id": "EB-DEV-03", "split": "dev", "commit_sha": "c" * 40, "url": "https://example.com/c"},
    ]
    plan = EnvironmentPlan(
        commit_sha="a" * 40,
        snapshot_digest="d" * 64,
        python_version="3.12",
        base_image="python:3.12-slim-bookworm",
    )

    def fake_init(batch_dir, cfg, cfg_sha256, cell, **kwargs):
        sid = cell.sample["sample_id"]
        status = "SUCCESS" if sid == "EB-DEV-01" else "FAILED"
        br = BuildResult(
            task_id=sid,
            commit_sha=cell.sample["commit_sha"],
            snapshot_digest="d" * 64,
            plan_digest="p" * 64,
            status=status,
            failure_stage=None if status == "SUCCESS" else "project",
        )
        return tmp_path, f"art-{sid}", None, None, plan, br, None, {}, False

    monkeypatch.setattr(v2_runner, "load_or_run_shared_initial_build", fake_init)
    monkeypatch.setattr(
        v2_runner,
        "classify_failure",
        lambda res, art, pl: FailureReport(
            category="BUILD_DEPENDENCY",
            stage="project",
            fingerprint="f1",
            error_fingerprint="ef1",
            excerpt="missing cython",
        ),
    )
    selected, log = v2_runner.select_first_failing_dev_sample(tmp_path, {}, "sha", samples, "md")
    assert selected is not None and selected["sample_id"] == "EB-DEV-02"
    assert [x["sample_id"] for x in log] == ["EB-DEV-01", "EB-DEV-02"]

    with pytest.raises(v2_runner.BatchStopError) as exc:
        v2_runner.select_first_failing_dev_sample(
            tmp_path, {}, "sha", [{"sample_id": "E-01", "split": "test", "commit_sha": "x" * 40}], "md"
        )
    assert exc.value.reason == "DEV_SELECTION_CONTAMINATION"


def test_dev_only_cross_batch_authorization_prevents_double_spend(tmp_path):
    from benchmarks.records import PooledTokenLedger, compute_pool_caps
    from benchmarks.v2_runner import evaluate_paid_gate

    raw_root = tmp_path / "raw_v2"
    cfg = {
        "paid_enabled": True,
        "request_token_bound": 20_000,
        "budget": {
            "additional_limit": 2_000_000,
            "dev": 120_000,
            "e1": 1_440_000,
            "e2": 320_000,
            "retry": 120_000,
        },
    }

    # Batch 1 spends 80,000 in dev under default grant
    b1 = PooledTokenLedger(
        raw_root / "dev_b1/requests.jsonl", 120_000, {"dev": 120_000}, auth_grant_id="default"
    )
    b1.reserve("dev_pilot/EB-DEV-01/agent_only/1", 80_000, pool="dev")
    b1.settle(
        "dev_pilot/EB-DEV-01/agent_only/1",
        [{"request_id": 1, "prompt_tokens": 70_000, "completion_tokens": 10_000}],
        pool="dev",
    )

    # New batch with same default grant gets at most 40,000
    ok, cap, _, _, cross = evaluate_paid_gate(
        cfg,
        allow_paid=True,
        authorized_tokens=120_000,
        balance_tokens=9_000_000,
        accounted_tokens=4_175_663,
        budget_mode="dev_only",
        suites=["dev_pilot"],
        split="dev",
        raw_v2_root=raw_root,
        current_batch="dev_b2",
    )
    assert ok and cap == 40_000
    caps_b2 = compute_pool_caps(
        cfg["budget"],
        cap,
        budget_mode="dev_only",
        prior_spent_by_pool=cross["prior_spent_by_pool"],
    )
    assert caps_b2 == {"dev": 40_000, "e1": 0, "e2": 0, "retry": 0}

    # Resuming dev_b1 itself does NOT double-deduct its own 80,000 spend
    ok_resume, cap_resume, _, _, cross_resume = evaluate_paid_gate(
        cfg,
        allow_paid=True,
        authorized_tokens=120_000,
        balance_tokens=9_000_000,
        accounted_tokens=4_175_663,
        budget_mode="dev_only",
        suites=["dev_pilot"],
        split="dev",
        raw_v2_root=raw_root,
        current_batch="dev_b1",
    )
    assert ok_resume and cap_resume == 120_000 and cross_resume["prior_spent_tokens"] == 0
    b1_reloaded = PooledTokenLedger(raw_root / "dev_b1/requests.jsonl", cap_resume, {"dev": cap_resume})
    assert (
        b1_reloaded.spent_total == 80_000
        and b1_reloaded.available == 40_000
        and b1_reloaded.pool_available("dev") == 40_000
    )

    # Batch 2 spends the remaining 40,000 under default grant (total dev = 120,000)
    b2 = PooledTokenLedger(
        raw_root / "dev_b2/requests.jsonl", 40_000, {"dev": 40_000}, auth_grant_id="default"
    )
    b2.reserve("dev_pilot/EB-DEV-01/agent_kb/1", 40_000, pool="dev")
    b2.settle(
        "dev_pilot/EB-DEV-01/agent_kb/1",
        [{"request_id": 1, "prompt_tokens": 35_000, "completion_tokens": 5_000}],
        pool="dev",
    )

    # Batch 3 reusing default grant is REFUSED
    ok3, cap3, _, _, _ = evaluate_paid_gate(
        cfg,
        allow_paid=True,
        authorized_tokens=120_000,
        balance_tokens=9_000_000,
        accounted_tokens=4_175_663,
        budget_mode="dev_only",
        suites=["dev_pilot"],
        split="dev",
        raw_v2_root=raw_root,
        current_batch="dev_b3",
    )
    assert not ok3 and cap3 == 0

    # Explicit new authorization grant_id is allowed up to its grant (still bounded by 2M/7M/3M)
    ok_new, cap_new, _, _, _ = evaluate_paid_gate(
        cfg,
        allow_paid=True,
        authorized_tokens=60_000,
        balance_tokens=9_000_000,
        accounted_tokens=4_175_663,
        budget_mode="dev_only",
        auth_grant_id="dev-extra-grant-2",
        suites=["dev_pilot"],
        split="dev",
        raw_v2_root=raw_root,
        current_batch="dev_b3",
    )
    assert ok_new and cap_new == 60_000

    # Once dev-extra-grant-2 spends 60,000, reusing dev-extra-grant-2 in dev_b4 is REFUSED
    b3 = PooledTokenLedger(
        raw_root / "dev_b3/requests.jsonl", 60_000, {"dev": 60_000}, auth_grant_id="dev-extra-grant-2"
    )
    b3.reserve("dev_pilot/EB-DEV-02/agent_only/1", 60_000, pool="dev")
    b3.settle(
        "dev_pilot/EB-DEV-02/agent_only/1",
        [{"request_id": 1, "prompt_tokens": 50_000, "completion_tokens": 10_000}],
        pool="dev",
    )
    ok4, cap4, _, _, _ = evaluate_paid_gate(
        cfg,
        allow_paid=True,
        authorized_tokens=60_000,
        balance_tokens=9_000_000,
        accounted_tokens=4_175_663,
        budget_mode="dev_only",
        auth_grant_id="dev-extra-grant-2",
        suites=["dev_pilot"],
        split="dev",
        raw_v2_root=raw_root,
        current_batch="dev_b4",
    )
    assert not ok4 and cap4 == 0


def test_formal_cross_batch_per_pool_cumulative_caps(tmp_path):
    from benchmarks.records import PooledTokenLedger, compute_pool_caps
    from benchmarks.v2_runner import evaluate_paid_gate

    raw_root = tmp_path / "raw_v2"
    cfg = {
        "paid_enabled": True,
        "request_token_bound": 20_000,
        "budget": {
            "additional_limit": 2_000_000,
            "dev": 120_000,
            "e1": 1_440_000,
            "e2": 320_000,
            "retry": 120_000,
        },
    }
    b1 = PooledTokenLedger(
        raw_root / "formal_b1/requests.jsonl",
        2_000_000,
        {"dev": 120_000, "e1": 1_440_000, "e2": 320_000, "retry": 120_000},
        auth_grant_id="formal-1",
    )
    b1.reserve("e1/E-01/agent_only/1", 500_000, pool="e1")
    b1.settle(
        "e1/E-01/agent_only/1",
        [{"request_id": 1, "prompt_tokens": 450_000, "completion_tokens": 50_000}],
        pool="e1",
    )
    b1.reserve("e2/F-01/agent_only/1", 100_000, pool="e2")
    b1.settle(
        "e2/F-01/agent_only/1",
        [{"request_id": 1, "prompt_tokens": 90_000, "completion_tokens": 10_000}],
        pool="e2",
    )

    ok, cap, _, _, cross = evaluate_paid_gate(
        cfg,
        allow_paid=True,
        authorized_tokens=1_400_000,
        balance_tokens=9_500_000,
        accounted_tokens=4_175_663,
        budget_mode="formal",
        auth_grant_id="formal-2",
        suites=["e1", "e2"],
        split="test",
        raw_v2_root=raw_root,
        current_batch="formal_b2",
    )
    assert ok and cap == 1_400_000
    caps = compute_pool_caps(
        cfg["budget"],
        cap,
        budget_mode="formal",
        prior_spent_by_pool=cross["prior_spent_by_pool"],
    )
    assert caps == {"dev": 120_000, "e1": 940_000, "e2": 220_000, "retry": 120_000}


def test_dev_pilot_freeze_execute_resume_and_refuse_before_freeze(tmp_path, monkeypatch, capsys):
    from benchmarks import v2_runner

    raw_root = tmp_path / "raw_v2"
    monkeypatch.setattr(v2_runner, "RAW_V2_ROOT", raw_root)
    monkeypatch.setenv("REPOREADY_APT_MIRROR", "")

    dev_manifest = tmp_path / "dev_samples.json"
    cands = [
        {
            "sample_id": "DEV-1",
            "split": "dev",
            "repository": "https://example.com/r1",
            "commit_sha": "aaa111",
        },
        {
            "sample_id": "DEV-2",
            "split": "dev",
            "repository": "https://example.com/r2",
            "commit_sha": "bbb222",
        },
    ]
    dev_manifest.write_text("\n".join(json.dumps(c) for c in cands) + "\n", encoding="utf-8")

    screen_calls = {"n": 0}

    def fake_select(batch_dir, cfg, cfg_sha256, dev_cands, manifest_sha):
        screen_calls["n"] += 1
        return dev_cands[1], [
            {"sample_id": "DEV-1", "initial_build_status": "SUCCESS", "selected": False},
            {
                "sample_id": "DEV-2",
                "repository": "https://example.com/r2",
                "commit_sha": "bbb222",
                "initial_build_status": "FAILED",
                "initial_failure_stage": "install",
                "failure_category": "DEPENDENCY_FAILURE",
                "initial_artifact_id": "art-dev2-001",
                "selected": True,
            },
        ]

    monkeypatch.setattr(v2_runner, "select_first_failing_dev_sample", fake_select)

    # 1. Unauthorized / failed paid gate MUST refuse BEFORE writing freeze.json
    with pytest.raises(SystemExit) as exc1:
        v2_runner.main(
            [
                "--batch",
                "dev_refuse_1",
                "--split",
                "dev",
                "--suite",
                "dev_pilot",
                "--stage",
                "paid",
                "--budget-mode",
                "dev_only",
                "--dev-manifest",
                str(dev_manifest),
                "--freeze",
            ]
        )
    assert "[REFUSED]" in str(exc1.value)
    assert not (raw_root / "dev_refuse_1" / "freeze.json").exists()
    assert screen_calls["n"] == 0

    with pytest.raises(SystemExit) as exc2:
        v2_runner.main(
            [
                "--batch",
                "dev_refuse_2",
                "--split",
                "dev",
                "--suite",
                "dev_pilot",
                "--stage",
                "all",
                "--allow-paid",
                "--budget-mode",
                "dev_only",
                "--authorized-tokens",
                "120000",
                "--balance-tokens",
                "1000000",
                "--accounted-tokens",
                "4175663",
                "--dev-manifest",
                str(dev_manifest),
                "--freeze",
            ]
        )
    assert "[REFUSED]" in str(exc2.value)
    assert not (raw_root / "dev_refuse_2" / "freeze.json").exists()
    assert screen_calls["n"] == 0

    # 2. Zero-paid freeze screens candidates, displays selection, and freezes ONLY 2 cells
    rc = v2_runner.main(
        [
            "--batch",
            "dev_ok",
            "--split",
            "dev",
            "--suite",
            "dev_pilot",
            "--stage",
            "offline",
            "--budget-mode",
            "dev_only",
            "--dev-manifest",
            str(dev_manifest),
            "--freeze",
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert (
        "[DEV SELECTION]" in out and "DEV-2" in out and "art-dev2-001" in out and "scheduled_cells=2" in out
    )
    freeze_data = json.loads((raw_root / "dev_ok" / "freeze.json").read_text(encoding="utf-8"))
    assert freeze_data["scheduled_cells"] == 2
    assert freeze_data["dev_selection"]["sample_id"] == "DEV-2"
    assert freeze_data["dev_selection"]["initial_artifact_id"] == "art-dev2-001"
    assert screen_calls["n"] == 1

    # 3. Resume / execute reuses frozen dev_selection without re-screening and passes freeze verification
    def boom(*_args, **_kwargs):
        raise AssertionError("Resume should reuse frozen dev_selection without re-screening")

    monkeypatch.setattr(v2_runner, "select_first_failing_dev_sample", boom)
    rc_resume = v2_runner.main(
        [
            "--batch",
            "dev_ok",
            "--split",
            "dev",
            "--suite",
            "dev_pilot",
            "--stage",
            "offline",
            "--budget-mode",
            "dev_only",
            "--dev-manifest",
            str(dev_manifest),
        ]
    )
    assert rc_resume == 0
