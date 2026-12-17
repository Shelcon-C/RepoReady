"""Resumable runner for E1 v2.1 same-cohort regression retest (15 frozen repos x 3 groups = 45 cells).

Writes strictly to benchmarks/results/raw/v2.1/<batch_id>/ with an independent PooledTokenLedger,
leaving all historical v2.0 raw data, configs, and ledgers completely untouched.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

from benchmarks.records import PooledTokenLedger, full_digest, load_config
from benchmarks.v2_runner import (
    BatchStopError,
    StopController,
    _cell_identity_payload,
    _ensure_git_proxy,
    _load_jsonl,
    _runner_code_version,
    build_schedule,
    decide_resume_action,
    execute_cell,
    write_or_verify_freeze,
)
from repoready.model_config import load_model_environment

REPO_ROOT = Path(__file__).resolve().parent.parent
RAW_V21_ROOT = REPO_ROOT / "benchmarks" / "results" / "raw" / "v2.1"
DEFAULT_CFG = REPO_ROOT / "benchmarks" / "configs" / "v2.1-e1-retest.json"


def _worktree_diff_digest() -> str:
    diff = subprocess.check_output(["git", "diff", "HEAD"], cwd=REPO_ROOT)
    return hashlib.sha256(diff).hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CFG)
    parser.add_argument("--batch", default="e1_v21_retest_20261214")
    parser.add_argument("--e1-cap", type=int, default=800_000)
    parser.add_argument("--allow-paid", action="store_true")
    args = parser.parse_args(argv)
    if not args.allow_paid:
        parser.error("Explicit --allow-paid required")

    load_model_environment()
    _ensure_git_proxy()
    cfg, cfg_digest = load_config(args.config)
    cfg_sha256 = full_digest(cfg)
    batch_dir = RAW_V21_ROOT / args.batch
    batch_dir.mkdir(parents=True, exist_ok=True)
    code_version = _runner_code_version()

    cells, manifest_digests = build_schedule(["e1"], split="test")
    pool_caps = {"dev": 0, "e1": args.e1_cap, "e2": 0, "retry": 100_000}
    global_cap = args.e1_cap + 100_000

    write_or_verify_freeze(
        batch_dir,
        cfg,
        cfg_digest,
        cfg_sha256,
        suites=["e1"],
        split="test",
        cells=cells,
        manifest_digests=manifest_digests,
        global_cap=global_cap,
        pool_caps=pool_caps,
        budget_mode="formal",
        auth_grant_id="v21-campaign-20261214",
        request_token_bound=None,
        prior_v2_spent_tokens=0,
        allow_dirty_code=True,
    )
    # Record dirty worktree diff digest separately for full v2.1 provenance
    meta_path = batch_dir / "v21_provenance.json"
    if not meta_path.is_file():
        meta_path.write_text(
            json.dumps(
                {
                    "campaign": "v2.1-e1-same-cohort-retest",
                    "batch": args.batch,
                    "code_version": code_version,
                    "worktree_diff_sha256": _worktree_diff_digest(),
                    "config_digest": cfg_digest,
                    "scheduled_cells": len(cells),
                    "created_at": datetime.now(UTC).isoformat(),
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

    if cfg.get("download", {}).get("apt_mirror"):
        os.environ.setdefault("REPOREADY_APT_MIRROR", cfg["download"]["apt_mirror"])

    ledger = PooledTokenLedger(
        batch_dir / "requests.jsonl",
        global_cap,
        pool_caps,
        auth_grant_id="v21-campaign-20261214",
    )
    stopper = StopController(max_consecutive_service_errors=3)
    max_retries = int(cfg["recovery"]["max_infra_retries"])

    print(
        f"[E1 v2.1 RETEST] batch={args.batch} cells={len(cells)} "
        f"e1_cap={args.e1_cap} code={code_version[:16]}"
    )

    try:
        for cell in cells:
            existing = _load_jsonl(batch_dir / "attempts.jsonl")
            probe = _cell_identity_payload(cfg, cfg_digest, cfg_sha256, code_version, cell)
            action, reason = decide_resume_action(
                existing, probe, max_infra_retries=max_retries, ledger=ledger
            )
            if action == "STOP":
                raise BatchStopError("RESUME_BLOCKED", reason, last_key=stopper.last_completed_key)
            if action == "SKIP":
                print(f"[SKIP] {cell.experiment} | {cell.sample['sample_id']} | {cell.group} ({reason})")
                continue

            print(f"[RUN] {cell.experiment} | {cell.sample['sample_id']} | {cell.group}", flush=True)
            rec = execute_cell(
                batch_dir,
                cfg,
                cfg_digest,
                cfg_sha256,
                code_version,
                cell,
                ledger=ledger,
                allow_paid=args.allow_paid,
                request_token_bound=None,
            )
            print(
                f"  -> status={rec['status']} init={rec.get('initial_build_status')} "
                f"rec={rec.get('recovery_status')} rb={rec.get('rebuilds')} "
                f"term={rec.get('termination_reason')} rdy={rec.get('readiness')} "
                f"strict={rec.get('strict_delivered')} "
                f"tok=({rec.get('prompt_tokens')},{rec.get('completion_tokens')}) "
                f"e1_rem={ledger.pool_available('e1')}",
                flush=True,
            )
            stopper.observe(rec, ledger=ledger)
    except BatchStopError as exc:
        stop_payload = {
            "stopped": True,
            "reason": exc.reason,
            "detail": exc.detail,
            "last_completed_key": exc.last_key,
            "timestamp": datetime.now(UTC).isoformat(),
            "ledger": ledger.summary(),
        }
        (batch_dir / "batch_status.json").write_text(
            json.dumps(stop_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        print(f"[BATCH STOP] {exc.reason}: {exc.detail}", file=sys.stderr)
        return 2

    (batch_dir / "batch_status.json").write_text(
        json.dumps(
            {
                "stopped": False,
                "completed_at": datetime.now(UTC).isoformat(),
                "last_completed_key": stopper.last_completed_key,
                "ledger": ledger.summary(),
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"[E1 v2.1 RETEST COMPLETED] spent={ledger.spent_total} rem={ledger.available}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
