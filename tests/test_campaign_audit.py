import json

import pytest

from benchmarks import analyze_v21_campaign as audit
from benchmarks import downstream_v21, run_e1_v21_retest


@pytest.mark.parametrize("runner", [downstream_v21, run_e1_v21_retest])
def test_campaign_requires_explicit_paid_flag(runner):
    with pytest.raises(SystemExit) as error:
        runner.main([])
    assert error.value.code == 2


def test_verification_does_not_replace_evidence(tmp_path):
    with pytest.raises(FileExistsError):
        downstream_v21.main(["--verify-only", "--verification-output", str(tmp_path)])


def test_invalid_usage_blocks_resume(tmp_path):
    ledger = tmp_path / "ledger"
    ledger.write_text(json.dumps({"total_tokens": 0, "unknown_usage": True}))
    with pytest.raises(ValueError):
        downstream_v21._ledger_spent(ledger)


def test_elapsed_missing_and_valid():
    assert audit.elapsed({}) is None
    assert audit.elapsed({"started_at": "2026-12-14T00:00:00Z", "timestamp": "2026-12-14T00:00:02.1Z"}) == 2.1


def test_paired_and_amortized_cost():
    assert audit.paired_p(4, 0) == 0.125
    assert audit.paired_p(1, 4) == 0.375
    rows = [
        dict(
            task_id=i,
            repo_key="repo",
            group="env_ready",
            repeat=1,
            model_calls=1,
            tool_calls=1,
            env_error_count=i,
            duration_s=12,
            upstream_prep_duration_s=10,
            e2e_duration_s=22,
        )
        for i in (0, 2)
    ]
    stats = audit._agg_downstream_records(rows)["group_stats"]["env_ready"]
    assert stats["mean_e2e_duration_s"] == 22 and stats["mean_amortized_e2e_duration_s"] == 17
    assert stats["runs_with_env_errors"] == 1 and stats["total_env_errors"] == 2
