"""RepoReady-Bench v2.0 batch scheduler: freeze, pooled budget, stop-batch, artifact binding, and resume."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from benchmarks.records import (  # noqa: E402
    TRANSIENT_ERROR_CLASSES,
    PooledTokenLedger,
    allocate_attempt_dir,
    authorized_limit,
    classify_error_class,
    compute_pool_caps,
    cross_batch_v2_usage,
    full_digest,
    load_config,
    run_identity,
    select_attempts,
)
from benchmarks.runner import _ensure_git_proxy, _runner_code_version  # noqa: E402
from repoready.analyst import analyze_static  # noqa: E402
from repoready.builder import build_environment  # noqa: E402
from repoready.environment import BuildResult, EnvironmentPlan, snapshot_digest  # noqa: E402
from repoready.failure import classify_failure  # noqa: E402
from repoready.handoff import export_workspace, validate_workspace  # noqa: E402
from repoready.model_config import load_model_environment  # noqa: E402
from repoready.planner import plan_environment  # noqa: E402
from repoready.recovery import RecoveryLimits, run_recovery  # noqa: E402
from repoready.repository import RepositoryLoader, RepositorySnapshot  # noqa: E402
from repoready.runtime import AgentRuntime, ModelConfig, RuntimeLimits  # noqa: E402
from repoready.schemas import DeliveryStatus, RepositoryProfile, VerificationConfig  # noqa: E402
from repoready.verifier import (  # noqa: E402
    IndependentVerifier,
    build_verification_config,
    environment_plan_hash,
    verification_config_hash,
)

BENCH_ROOT = _REPO_ROOT / "benchmarks"
DEFAULT_CONFIG = BENCH_ROOT / "configs/v2.0.json"
RAW_V2_ROOT = BENCH_ROOT / "results/raw/v2.0"
E1_MANIFEST = BENCH_ROOT / "datasets/v2.0/e1/manifest.jsonl"
E2_MANIFEST = BENCH_ROOT / "datasets/v2.0/e2/manifest.jsonl"
E3_SUMMARY = BENCH_ROOT / "results/processed/v2.0/e3a1/summary.json"
E3_CASES = BENCH_ROOT / "results/processed/v2.0/e3a1/cases.csv"
DEV_MANIFEST = BENCH_ROOT / "datasets/envbench_python/manifest.jsonl"
KNOWLEDGE_PATH = _REPO_ROOT / "repoready/knowledge.json"

E2_BASE_GROUPS = ("rule", "agent", "agent_injected", "hybrid")
MODEL_CAPABLE_GROUPS = frozenset({"agent", "agent_injected", "hybrid"})
FORMAL_SUITES = frozenset({"e1", "e2"})
NON_RETRYABLE_REASONS = frozenset(
    {
        "INVALID_OUTPUT",
        "POLICY_DENIED",
        "MODEL_BUDGET",
        "REBUILD_BUDGET",
        "NOT_RUN_BUDGET",
        "PAID_DISABLED",
        "UNRECOVERABLE",
        "UNSUPPORTED_ACTION",
        "REPEATED_FAILURE",
        "NO_PROGRESS",
        "DIAGNOSTIC_FAILED",
        "DIAGNOSTIC_TIMEOUT",
    }
)


class BatchStopError(RuntimeError):
    """Raised when a batch-level safety or accounting guardrail halts execution."""

    def __init__(self, reason: str, detail: str, *, last_key: dict | None = None):
        super().__init__(f"{reason}: {detail}")
        self.reason = reason
        self.detail = detail
        self.last_key = last_key


@dataclass(frozen=True)
class ScheduledCell:
    experiment: str
    split: str
    sample: dict
    group: str
    pool: str
    manifest_digest: str
    order_index: int


def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _load_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _append_jsonl(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def _corecoder_status() -> tuple[str, bool]:
    sha = subprocess.check_output(
        ["git", "-C", str(_REPO_ROOT / "CoreCoder"), "rev-parse", "HEAD"], text=True
    ).strip()
    dirty = bool(
        subprocess.check_output(
            ["git", "-C", str(_REPO_ROOT / "CoreCoder"), "status", "--porcelain"], text=True
        ).strip()
    )
    return sha, dirty


def _docker_version() -> str | None:
    res = subprocess.run(
        ["docker", "version", "--format", "{{.Server.Version}}"],
        capture_output=True,
        text=True,
        check=False,
    )
    return res.stdout.strip() if res.returncode == 0 and res.stdout.strip() else None


def _rel_path(path: Path | None) -> str | None:
    if path is None:
        return None
    try:
        return str(Path(path).resolve().relative_to(_REPO_ROOT.resolve()))
    except ValueError:
        return str(path)


def load_dev_candidates(dev_manifest: Path = DEV_MANIFEST) -> list[dict]:
    """Return all split=='dev' candidates sorted strictly by ascending sample_id (never test repos)."""
    rows = _load_jsonl(dev_manifest)
    dev_rows = [r for r in rows if r.get("split") == "dev"]
    return sorted(dev_rows, key=lambda r: str(r["sample_id"]))


def select_first_failing_dev_sample(
    batch_dir: Path,
    cfg: dict,
    cfg_sha256: str,
    dev_samples: list[dict],
    manifest_digest: str,
    *,
    build_fn: Callable = build_environment,
) -> tuple[dict | None, list[dict]]:
    """Per rev2 §3.1: scan EB-DEV-* in ascending ID order and pick the first with a real initial failure
    eligible for model diagnosis (0 model calls). Never touches formal test repos."""
    screening: list[dict] = []
    for sample in sorted(dev_samples, key=lambda r: str(r["sample_id"])):
        if sample.get("split") != "dev":
            raise BatchStopError(
                "DEV_SELECTION_CONTAMINATION", f"Non-dev sample refused: {sample.get('sample_id')}"
            )
        probe_cell = ScheduledCell(
            experiment="dev_pilot",
            split="dev",
            sample=sample,
            group="static",
            pool="dev",
            manifest_digest=manifest_digest,
            order_index=0,
        )
        try:
            init_dir, art_id, _snap, _prof, plan, init_res, _vcfg, _durs, reused = (
                load_or_run_shared_initial_build(batch_dir, cfg, cfg_sha256, probe_cell, build_fn=build_fn)
            )
        except Exception as exc:
            screening.append({"sample_id": sample["sample_id"], "status": "INIT_ERROR", "reason": str(exc)})
            continue
        if init_res.status == "SUCCESS":
            screening.append(
                {
                    "sample_id": sample["sample_id"],
                    "status": "INITIAL_SUCCESS",
                    "artifact_id": art_id,
                    "reused": reused,
                }
            )
            continue
        if init_res.status == "UNKNOWN_OUTCOME" or init_res.cleanup_pending:
            screening.append(
                {
                    "sample_id": sample["sample_id"],
                    "status": "SKIPPED_UNKNOWN_OUTCOME",
                    "artifact_id": art_id,
                }
            )
            continue
        failure = classify_failure(init_res, init_dir, plan)
        if failure.category in {"SOURCE_CODE", "EXTERNAL_SERVICE"}:
            screening.append(
                {
                    "sample_id": sample["sample_id"],
                    "status": f"SKIPPED_{failure.category}",
                    "artifact_id": art_id,
                }
            )
            continue
        screening.append(
            {
                "sample_id": sample["sample_id"],
                "repository": sample.get("repository"),
                "commit_sha": sample["commit_sha"],
                "status": "SELECTED_FOR_DEV_PILOT",
                "failure_category": failure.category,
                "initial_failure_stage": init_res.failure_stage,
                "initial_artifact_id": art_id,
                "reused": reused,
            }
        )
        return sample, screening
    return None, screening


def build_schedule(
    suites: list[str],
    *,
    split: str = "test",
    e1_manifest: Path = E1_MANIFEST,
    e2_manifest: Path = E2_MANIFEST,
    dev_manifest: Path = DEV_MANIFEST,
    sample_id_filter: str | None = None,
    dev_selected_sample: dict | None = None,
    dev_groups: tuple[str, ...] = ("agent", "agent_injected"),
) -> tuple[list[ScheduledCell], dict[str, str]]:
    """Build deterministic v2 execution schedule without modifying or re-selecting formal E1 samples."""
    cells: list[ScheduledCell] = []
    manifest_digests: dict[str, str] = {}
    idx = 0

    for suite in suites:
        if suite == "e1":
            if split != "test":
                raise ValueError("E1 formal manifest is split='test' only")
            m_digest = file_sha256(e1_manifest)
            manifest_digests["e1"] = m_digest
            samples = sorted(_load_jsonl(e1_manifest), key=lambda r: int(r["execution_order"]))
            for sample in samples:
                if sample_id_filter and sample["sample_id"] != sample_id_filter:
                    continue
                order_num = int(sample["execution_order"])
                groups = ("static", "rule", "hybrid") if order_num % 2 == 1 else ("static", "hybrid", "rule")
                for grp in groups:
                    idx += 1
                    cells.append(
                        ScheduledCell(
                            experiment="e1",
                            split="test",
                            sample=sample,
                            group=grp,
                            pool="e1",
                            manifest_digest=m_digest,
                            order_index=idx,
                        )
                    )
        elif suite == "e2":
            m_digest = file_sha256(e2_manifest)
            manifest_digests["e2"] = m_digest
            samples = _load_jsonl(e2_manifest)
            for pos, sample in enumerate(samples):
                if sample_id_filter and sample["sample_id"] != sample_id_filter:
                    continue
                shift = pos % len(E2_BASE_GROUPS)
                rotated = E2_BASE_GROUPS[shift:] + E2_BASE_GROUPS[:shift]
                for grp in rotated:
                    idx += 1
                    cells.append(
                        ScheduledCell(
                            experiment="e2",
                            split=split,
                            sample=sample,
                            group=grp,
                            pool="e2",
                            manifest_digest=m_digest,
                            order_index=idx,
                        )
                    )
        elif suite == "dev_pilot":
            if split != "dev":
                raise ValueError("dev_pilot requires --split dev")
            m_digest = file_sha256(dev_manifest)
            manifest_digests["dev_pilot"] = m_digest
            if dev_selected_sample is not None:
                if dev_selected_sample.get("split") != "dev":
                    raise ValueError("dev_selected_sample must have split=='dev'")
                chosen = [dev_selected_sample]
            else:
                dev_samples = load_dev_candidates(dev_manifest)
                if sample_id_filter:
                    chosen = [r for r in dev_samples if r["sample_id"] == sample_id_filter]
                    if not chosen:
                        raise ValueError(f"sample_id {sample_id_filter!r} not found in split=='dev' manifest")
                else:
                    # Preserve full ascending candidate list when no selection has occurred yet
                    chosen = dev_samples
            for sample in chosen:
                for grp in dev_groups:
                    idx += 1
                    cells.append(
                        ScheduledCell(
                            experiment="dev_pilot",
                            split="dev",
                            sample=sample,
                            group=grp,
                            pool="dev",
                            manifest_digest=m_digest,
                            order_index=idx,
                        )
                    )
        else:
            raise ValueError(f"Unsupported v2 suite: {suite}")

    return cells, manifest_digests


def _cell_identity_payload(
    cfg: dict,
    cfg_digest: str,
    cfg_sha256: str,
    code_version: str,
    cell: ScheduledCell,
) -> dict:
    uses_model = cell.group in MODEL_CAPABLE_GROUPS
    return {
        "protocol_version": cfg["protocol_version"],
        "config_digest": cfg_digest,
        "config_sha256": cfg_sha256,
        "code_version": code_version,
        "data_version": cfg["data_version"],
        "experiment": cell.experiment,
        "sample_id": cell.sample["sample_id"],
        "group": cell.group,
        "model": cfg["main_model"]["model_name"] if uses_model else None,
        "prompt_version": cfg["main_model"]["prompt_version"] if uses_model else None,
        "repeat": 1,
        "manifest_digest": cell.manifest_digest,
        "split": cell.split,
        "commit_sha": cell.sample["commit_sha"],
    }


def evaluate_paid_gate(
    cfg: dict,
    *,
    allow_paid: bool,
    authorized_tokens: int | None,
    balance_tokens: int | None,
    accounted_tokens: int | None,
    request_token_bound_override: int | None = None,
    budget_mode: str = "formal",
    auth_grant_id: str = "default",
    suites: list[str] | None = None,
    split: str = "test",
    raw_v2_root: Path | None = None,
    current_batch: str | None = None,
) -> tuple[bool, int, int | None, str, dict]:
    """Fail-closed paid gate returning (paid_ok, global_cap, req_bound, reason, cross_batch_info)."""
    if budget_mode not in {"formal", "dev_only"}:
        return False, 0, None, f"PAID_DISABLED: invalid budget_mode={budget_mode!r}", {}
    suite_set = set(suites or [])
    if budget_mode == "dev_only" and (split != "dev" or bool(suite_set & FORMAL_SUITES)):
        return (
            False,
            0,
            None,
            "PAID_DISABLED: dev_only budget mode forbids formal suites (e1/e2) and split='test'",
            {},
        )

    cross_info = (
        cross_batch_v2_usage(raw_v2_root, exclude_batch=current_batch)
        if raw_v2_root is not None
        else {
            "prior_spent_tokens": 0,
            "prior_spent_by_pool": {"dev": 0, "e1": 0, "e2": 0, "retry": 0},
            "prior_spent_by_grant": {},
            "pending_batches": [],
            "corrupt_batches": [],
            "batch_spent": {},
        }
    )
    if cross_info["pending_batches"]:
        return (
            False,
            0,
            None,
            f"PAID_DISABLED: unresolved pending ledger in prior batch(es): {cross_info['pending_batches']}",
            cross_info,
        )
    if cross_info.get("overrun_batches"):
        return (
            False,
            0,
            None,
            f"PAID_DISABLED: prior v2 batch halted on reserve overrun: {cross_info['overrun_batches']}",
            cross_info,
        )
    if cross_info["corrupt_batches"]:
        return (
            False,
            0,
            None,
            f"PAID_DISABLED: corrupt ledger in prior batch(es): {cross_info['corrupt_batches']}",
            cross_info,
        )

    if not allow_paid:
        return False, 0, None, "PAID_DISABLED: --allow-paid flag not set", cross_info
    if not cfg.get("paid_enabled", False):
        return False, 0, None, "PAID_DISABLED: config paid_enabled is false", cross_info

    dyn_cfg = cfg.get("dynamic_reservation") or {}
    dyn_enabled = bool(dyn_cfg.get("enabled", False))
    cfg_bound = cfg.get("request_token_bound")
    if dyn_enabled:
        if request_token_bound_override is not None or cfg_bound is not None:
            return (
                False,
                0,
                None,
                "PAID_DISABLED: dynamic_reservation must keep request_token_bound=null "
                "(do not conflate request_reserve_cap with provider request_token_bound)",
                cross_info,
            )
        reserve_cap = dyn_cfg.get("request_reserve_cap")
        if type(reserve_cap) is not int or reserve_cap <= 0:
            return (
                False,
                0,
                None,
                "PAID_DISABLED: dynamic_reservation.request_reserve_cap must be a positive integer",
                cross_info,
            )
        req_bound = None
    else:
        if (
            cfg_bound is not None
            and request_token_bound_override is not None
            and cfg_bound != request_token_bound_override
        ):
            return (
                False,
                0,
                None,
                f"PAID_DISABLED: CLI request_token_bound ({request_token_bound_override}) "
                f"disagrees with config ({cfg_bound})",
                cross_info,
            )
        req_bound = request_token_bound_override if request_token_bound_override is not None else cfg_bound
        if type(req_bound) is not int or req_bound <= 0:
            return (
                False,
                0,
                None,
                "PAID_DISABLED: request_token_bound must be a verified positive integer",
                cross_info,
            )

    if any(type(x) is not int or x < 0 for x in (authorized_tokens, balance_tokens, accounted_tokens)):
        return (
            False,
            0,
            req_bound,
            "PAID_DISABLED: authorized_limit returned 0 (missing or invalid balance/auth/accounted)",
            cross_info,
        )

    # Prevent cross-batch double-authorization / double-spending across grant scope, pools, and 2M/7M caps.
    prior_spent = int(cross_info["prior_spent_tokens"])
    prior_by_pool = cross_info.get("prior_spent_by_pool") or {}
    prior_for_grant = int((cross_info.get("prior_spent_by_grant") or {}).get(auth_grant_id, 0))
    grant_remaining = max(0, int(authorized_tokens) - prior_for_grant)
    effective_accounted = int(accounted_tokens) + prior_spent
    effective_additional_remaining = max(
        0, int(cfg.get("budget", {}).get("additional_limit", 2_000_000)) - prior_spent
    )
    eff_auth = min(grant_remaining, effective_additional_remaining)
    raw_cap = authorized_limit(
        authorized=eff_auth,
        balance=balance_tokens,
        accounted=effective_accounted,
    )
    if budget_mode == "dev_only":
        dev_pool_base = int(cfg.get("budget", {}).get("dev", 120_000))
        dev_prior_used = (
            max(prior_for_grant, int(prior_by_pool.get("dev", 0)))
            if auth_grant_id == "default"
            else prior_for_grant
        )
        dev_remaining = max(0, dev_pool_base - dev_prior_used)
        global_cap = min(raw_cap, dev_remaining)
    else:
        budget_cfg = cfg.get("budget") or {}
        if any(int(budget_cfg.get(p, 0)) > 0 for p in ("e1", "e2", "retry")):
            pool_caps_check = compute_pool_caps(
                budget_cfg,
                raw_cap,
                budget_mode="formal",
                prior_spent_by_pool=prior_by_pool,
            )
            global_cap = min(raw_cap, sum(pool_caps_check.values()))
        else:
            global_cap = raw_cap

    if global_cap <= 0:
        return (
            False,
            0,
            req_bound,
            "PAID_DISABLED: authorized_limit/pool remaining returned 0 after cross-batch accounting",
            cross_info,
        )
    return True, global_cap, req_bound, "OK", cross_info


def write_or_verify_freeze(
    batch_dir: Path,
    cfg: dict,
    cfg_digest: str,
    cfg_sha256: str,
    *,
    suites: list[str],
    split: str,
    cells: list[ScheduledCell],
    manifest_digests: dict[str, str],
    global_cap: int,
    pool_caps: dict[str, int],
    budget_mode: str = "formal",
    auth_grant_id: str = "default",
    request_token_bound: int | None = None,
    prior_v2_spent_tokens: int = 0,
    dev_rollover_to_e1: int = 0,
    dev_selection: dict | None = None,
    allow_dirty_code: bool = False,
) -> dict:
    """Write immutable freeze.json once, or verify an existing freeze.json matches current state."""
    code_version = _runner_code_version()
    if not allow_dirty_code and code_version.endswith("-dirty"):
        raise BatchStopError("DIRTY_WORKTREE", f"Cannot freeze dirty code tree: {code_version}")
    cc_sha, cc_dirty = _corecoder_status()
    if cc_dirty:
        raise BatchStopError("CORECODER_DIRTY", "CoreCoder submodule has uncommitted changes")

    kb_digest = file_sha256(KNOWLEDGE_PATH)
    e3_refs = {}
    if E3_SUMMARY.is_file():
        e3_refs["e3a1_summary_sha256"] = file_sha256(E3_SUMMARY)
    if E3_CASES.is_file():
        e3_refs["e3a1_cases_sha256"] = file_sha256(E3_CASES)

    freeze_path = batch_dir / "freeze.json"
    expected_core = {
        "protocol_version": cfg["protocol_version"],
        "data_version": cfg["data_version"],
        "config_digest": cfg_digest,
        "config_sha256": cfg_sha256,
        "code_version": code_version,
        "corecoder_sha": cc_sha,
        "knowledge_sha256": kb_digest,
        "suites": list(suites),
        "split": split,
        "manifest_digests": manifest_digests,
        "e3_refs": e3_refs,
        "budget_mode": budget_mode,
        "auth_grant_id": auth_grant_id,
        "request_token_bound": request_token_bound,
        "dynamic_reservation": cfg.get("dynamic_reservation"),
        "global_cap": global_cap,
        "pool_caps": pool_caps,
        "prior_v2_spent_tokens": prior_v2_spent_tokens,
        "dev_rollover_to_e1": dev_rollover_to_e1,
        "dev_selection": dev_selection,
        "scheduled_cells": len(cells),
    }

    if freeze_path.is_file():
        existing = json.loads(freeze_path.read_text(encoding="utf-8"))
        for key, val in expected_core.items():
            if existing.get(key) != val:
                raise BatchStopError(
                    "FREEZE_MISMATCH",
                    f"Existing freeze.json field '{key}' ({existing.get(key)!r}) != current ({val!r})",
                )
        return existing

    batch_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        **expected_core,
        "created_at": datetime.now(UTC).isoformat(),
        "docker_version": _docker_version(),
        "download": cfg.get("download", {}),
        "schedule_order": [
            {
                "order_index": c.order_index,
                "experiment": c.experiment,
                "sample_id": c.sample["sample_id"],
                "group": c.group,
                "commit_sha": c.sample["commit_sha"],
            }
            for c in cells
        ],
    }
    freeze_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return payload


class StopController:
    """Tracks batch-level abort conditions: service errors, cleanup_pending, ledger, unknown usage."""

    def __init__(self, *, max_consecutive_service_errors: int = 2):
        self.max_consecutive_service_errors = max_consecutive_service_errors
        self.consecutive_service_errors = 0
        self.last_completed_key: dict | None = None

    def observe(self, record: dict, *, ledger: PooledTokenLedger | None = None) -> None:
        status = record.get("status")
        err_cls = record.get("error_class")
        cleanup_pending = record.get("cleanup_pending") or []
        if cleanup_pending:
            raise BatchStopError(
                "UNCONFIRMED_CONTAINER_CLEANUP",
                f"Unconfirmed container cleanup: {cleanup_pending}",
                last_key=self.last_completed_key,
            )
        if ledger is not None and getattr(ledger, "overrun_halted", False):
            raise BatchStopError(
                "RESERVE_OVERRUN",
                f"Ledger halted on reserve overrun: {ledger.overrun_events}",
                last_key=self.last_completed_key,
            )
        if record.get("termination_reason") == "RESERVE_OVERRUN":
            raise BatchStopError(
                "RESERVE_OVERRUN",
                "Actual token usage exceeded dynamic reservation",
                last_key=self.last_completed_key,
            )
        if ledger is not None and ledger.pending is not None:
            raise BatchStopError(
                "LEDGER_UNRESOLVED",
                f"Unresolved pending lease in ledger: {ledger.pending}",
                last_key=self.last_completed_key,
            )
        if int(record.get("model_calls") or 0) > 0 and (
            record.get("prompt_tokens") is None or record.get("completion_tokens") is None
        ):
            raise BatchStopError(
                "UNKNOWN_TOKEN_USAGE",
                f"Model called ({record.get('model_calls')}) with incomplete usage",
                last_key=self.last_completed_key,
            )
        run_dir = record.get("run_dir")
        if run_dir and not Path(run_dir).is_dir():
            raise BatchStopError(
                "EVIDENCE_DIR_INVALID",
                f"Missing evidence directory: {run_dir}",
                last_key=self.last_completed_key,
            )
        is_transient_service = (status == "INFRA_ERROR" and err_cls in TRANSIENT_ERROR_CLASSES) or (
            err_cls == "TRANSIENT_API"
        )
        if is_transient_service:
            self.consecutive_service_errors += 1
            if self.consecutive_service_errors >= self.max_consecutive_service_errors:
                raise BatchStopError(
                    "CONSECUTIVE_SERVICE_ERRORS",
                    f"{self.consecutive_service_errors} consecutive transient service/infra errors",
                    last_key=self.last_completed_key,
                )
        else:
            self.consecutive_service_errors = 0
            if status == "COMPLETED":
                self.last_completed_key = {
                    "experiment": record.get("experiment"),
                    "sample_id": record.get("sample_id"),
                    "group": record.get("group"),
                    "attempt": record.get("attempt"),
                }


def decide_resume_action(
    existing_attempts: list[dict],
    probe_payload: dict,
    *,
    max_infra_retries: int = 1,
    ledger: PooledTokenLedger | None = None,
) -> tuple[str, str]:
    """Return ('SKIP' | 'RUN' | 'STOP', reason) for a scheduled cell on resume."""
    if ledger is not None and getattr(ledger, "overrun_halted", False):
        return "STOP", f"ledger_overrun_halted ({ledger.overrun_events})"
    if ledger is not None and ledger.pending is not None:
        return "STOP", f"unresolved_ledger_lease ({ledger.pending})"

    probe_id = run_identity(probe_payload)
    matching = [r for r in existing_attempts if run_identity(r) == probe_id]
    if not matching:
        return "RUN", "no_prior_attempt"

    selected = select_attempts(
        matching,
        protocol_version=probe_payload["protocol_version"],
        config_digest_filter=probe_payload["config_digest"],
        max_infra_retries=max_infra_retries,
    )
    cur = selected[0] if selected else matching[-1]
    status = cur.get("status")
    term = cur.get("termination_reason")

    if status in {"COMPLETED", "BENCHMARK_ERROR"}:
        return "SKIP", f"already_{status.lower()} (attempt={cur.get('attempt')}, term={term})"
    if term in NON_RETRYABLE_REASONS:
        return "SKIP", f"non_retryable_{term}"
    if cur.get("error_class") not in TRANSIENT_ERROR_CLASSES:
        return "SKIP", f"non_transient_{cur.get('error_class')}"
    if int(cur.get("attempt", 1)) > max_infra_retries:
        return "SKIP", f"max_infra_retries_reached (attempt={cur.get('attempt')})"
    return "RUN", f"retry_transient_{cur.get('error_class')}"


def _initial_artifact_id(protocol_version: str, cfg_sha256: str, sample_id: str, commit_sha: str) -> str:
    raw = f"{protocol_version}:{cfg_sha256}:{sample_id}:{commit_sha}".encode()
    return hashlib.sha256(raw).hexdigest()[:16]


def _find_completed_initial_dir(init_base: Path, art_id: str) -> Path | None:
    """Locate a completed initial_meta.json in init_base or any immutable retry directory."""
    candidates: list[Path] = [init_base]
    retry_root = init_base.parent / f"{art_id}_retry"
    if retry_root.is_dir():
        retry_dirs = sorted(
            (p for p in retry_root.iterdir() if p.is_dir() and p.name.startswith("a")),
            key=lambda p: int(p.name[1:]) if p.name[1:].isdigit() else 10**9,
        )
        candidates.extend(retry_dirs)
    for cand in candidates:
        if (cand / "initial_meta.json").is_file():
            return cand
    return None


def load_or_run_shared_initial_build(
    batch_dir: Path,
    cfg: dict,
    cfg_sha256: str,
    cell: ScheduledCell,
    *,
    fixture_index: dict | None = None,
    build_fn: Callable = build_environment,
) -> tuple[
    Path,
    str,
    RepositorySnapshot,
    RepositoryProfile,
    EnvironmentPlan,
    BuildResult,
    VerificationConfig,
    dict,
    bool,
]:
    """Run or reuse immutable shared initial build with strict SHA/plan/vcfg/image binding."""
    pv = cfg["protocol_version"]
    sid = cell.sample["sample_id"]
    commit_sha = cell.sample["commit_sha"]
    art_id = _initial_artifact_id(pv, cfg_sha256, sid, commit_sha)
    init_base = batch_dir / "initial_builds" / cell.experiment / sid / art_id

    existing_dir = _find_completed_initial_dir(init_base, art_id)
    if existing_dir is not None:
        meta = json.loads((existing_dir / "initial_meta.json").read_text(encoding="utf-8"))
        profile = RepositoryProfile.model_validate_json(
            (existing_dir / "repository_profile.json").read_text()
        )
        plan = EnvironmentPlan.model_validate_json((existing_dir / "environment_plan.json").read_text())
        result = BuildResult.model_validate_json((existing_dir / "build_result.json").read_text())
        v_cfg = VerificationConfig.model_validate_json(
            (existing_dir / "verification_config.json").read_text()
        )
        manifest_raw = json.loads((existing_dir / "source_manifest.json").read_text())
        files = tuple(manifest_raw.keys()) if isinstance(manifest_raw, dict) else tuple(manifest_raw)
        snap = RepositorySnapshot(
            Path(profile.work_dir),
            profile.repository_source,
            profile.repository_url,
            profile.commit_sha,
            profile.requested_ref,
            files,
        )
        if (
            meta.get("artifact_id") == art_id
            and meta.get("commit_sha") == commit_sha
            and meta.get("snapshot_digest") == snapshot_digest(snap)
            and meta.get("plan_hash") == environment_plan_hash(plan)
            and meta.get("vcfg_hash") == verification_config_hash(v_cfg)
            and meta.get("image_id") == result.image_id
        ):
            return (
                existing_dir,
                art_id,
                snap,
                profile,
                plan,
                result,
                v_cfg,
                meta.get("stage_durations_s", {}),
                True,
            )
        raise BatchStopError("ARTIFACT_BINDING_MISMATCH", f"Initial build binding failed at {existing_dir}")

    # Never rmtree partial directories; allocate a fresh sibling attempt dir if init_base exists partially
    init_dir = init_base
    if init_dir.exists():
        init_dir, _ = allocate_attempt_dir(
            batch_dir / "initial_builds" / cell.experiment / sid / f"{art_id}_retry"
        )
    else:
        init_dir.mkdir(parents=True, exist_ok=False)

    rec_cfg = cfg["recovery"]
    stage_durs: dict[str, float] = {}
    t0 = time.monotonic()
    plan_override = cell.sample.get("plan_override")
    initial_network = bool(cell.sample.get("initial_network", True))
    disable_cache = bool(cell.sample.get("disable_cache", False))

    if cell.experiment == "e1":
        from benchmarks.select_v2 import cached

        snap, fetch_s = cached(cell.sample["url"], commit_sha)
        stage_durs["clone"] = round(float(fetch_s), 3)
        stage_durs["cache_reused"] = True
        install_timeout = float(rec_cfg["envbench_install_timeout_s"])
        proj_timeout = float(rec_cfg["envbench_project_build_timeout_s"])
    elif cell.experiment == "e2":
        info = (fixture_index or {})[sid]
        source = info["path"]
        ref = info["commit_sha"]
        if ref != commit_sha:
            raise BatchStopError("FIXTURE_SHA_MISMATCH", f"{sid}: manifest {commit_sha} != built {ref}")
        plan_override = info.get("plan_override")
        initial_network = bool(info.get("initial_network", True))
        disable_cache = bool(info.get("disable_cache", False))
        roots = [Path(source).resolve().parent]
        snap = RepositoryLoader(init_dir / "snapshots", allowed_roots=roots, timeout=90).load(source, ref)
        stage_durs["clone"] = round(time.monotonic() - t0, 3)
        install_timeout = float(rec_cfg["fixture_install_timeout_s"])
        proj_timeout = float(rec_cfg["fixture_project_build_timeout_s"])
    else:
        source = cell.sample.get("path") or cell.sample["url"]
        roots = [Path(source).resolve().parent] if "://" not in source else None
        snap = RepositoryLoader(init_dir / "snapshots", allowed_roots=roots, timeout=90).load(
            source, commit_sha
        )
        stage_durs["clone"] = round(time.monotonic() - t0, 3)
        install_timeout = float(rec_cfg["envbench_install_timeout_s"])
        proj_timeout = float(rec_cfg["envbench_project_build_timeout_s"])

    t0 = time.monotonic()
    profile = analyze_static(snap)
    stage_durs["analyze"] = round(time.monotonic() - t0, 3)

    t0 = time.monotonic()
    plan = plan_environment(profile, snap, None)
    plan.pip_index_url = cfg["download"]["pip_index_url"]
    cache_path = _REPO_ROOT / cfg["download"]["pip_cache_dir"]
    if not disable_cache and cache_path.is_dir():
        plan.pip_cache_dir = str(cache_path.resolve())
    else:
        plan.pip_cache_dir = None
    if plan_override:
        for k, v in plan_override.items():
            setattr(plan, k, v)
    v_cfg = build_verification_config(profile, plan, snap, test_timeout_s=int(rec_cfg["verify_timeout_s"]))
    stage_durs["plan"] = round(time.monotonic() - t0, 3)

    t0 = time.monotonic()
    result = build_fn(
        profile,
        snap,
        plan,
        init_dir,
        network=initial_network,
        timeout=install_timeout,
        smoke_timeout=float(rec_cfg["smoke_timeout_s"]),
        install_timeout=install_timeout,
        project_build_timeout=proj_timeout,
        verification_config=v_cfg,
    )
    stage_durs["initial_build"] = round(time.monotonic() - t0, 3)

    (init_dir / "repository_profile.json").write_text(
        profile.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )
    (init_dir / "environment_plan.json").write_text(plan.model_dump_json(indent=2) + "\n", encoding="utf-8")
    (init_dir / "build_result.json").write_text(result.model_dump_json(indent=2) + "\n", encoding="utf-8")
    (init_dir / "verification_config.json").write_text(
        v_cfg.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )
    meta = {
        "artifact_id": art_id,
        "commit_sha": snap.commit_sha,
        "snapshot_digest": snapshot_digest(snap),
        "plan_hash": environment_plan_hash(plan),
        "vcfg_hash": verification_config_hash(v_cfg),
        "image_id": result.image_id,
        "build_status": result.status,
        "stage_durations_s": stage_durs,
        "created_at": datetime.now(UTC).isoformat(),
    }
    (init_dir / "initial_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return init_dir, art_id, snap, profile, plan, result, v_cfg, stage_durs, False


def _verify_and_deliver_candidate(
    target_dir: Path,
    *,
    profile: RepositoryProfile,
    snapshot: RepositorySnapshot,
    plan: EnvironmentPlan,
    build_result: BuildResult,
    v_cfg: VerificationConfig,
    verify_timeout_s: int,
    do_deliver: bool,
    build_artifact_dir: Path | None = None,
) -> dict:
    """Run IndependentVerifier + optional Workspace Handoff & validation; compute strict_delivered."""
    t_ver = time.monotonic()
    verifier = IndependentVerifier()
    v_report = verifier.verify(
        profile,
        plan,
        build_result,
        v_cfg,
        output_dir=target_dir,
    )
    ver_dur = round(time.monotonic() - t_ver, 3)
    (target_dir / "verification_report.json").write_text(
        v_report.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )

    readiness = v_report.readiness
    delivery_status: DeliveryStatus = "NOT_DELIVERED"
    workspace_validated = False
    ws_dir: Path | None = None
    ws_manifest_sha: str | None = None
    deliver_dur = 0.0
    validate_dur = 0.0
    ws_validation_detail: dict | None = None

    if do_deliver and readiness in {"READY", "PARTIAL"}:
        t_del = time.monotonic()
        ws_dir = target_dir / "workspace"
        provisional: DeliveryStatus = "DELIVERED" if readiness == "READY" else "DELIVERED_UNVERIFIED"
        dockerfile_text = None
        if build_artifact_dir is not None and (build_artifact_dir / "Dockerfile").is_file():
            dockerfile_text = (build_artifact_dir / "Dockerfile").read_text(encoding="utf-8")
        export_workspace(
            snapshot,
            profile,
            plan,
            v_report,
            ws_dir,
            delivery_status=provisional,
            run_dir=target_dir,
            dockerfile_text=dockerfile_text,
        )
        deliver_dur = round(time.monotonic() - t_del, 3)
        if readiness == "PARTIAL":
            delivery_status = "DELIVERED_UNVERIFIED"
        else:
            t_val = time.monotonic()
            val_ok, val_errors = validate_workspace(
                ws_dir,
                expected_task_id=build_result.task_id,
                log_dir=target_dir / "logs" / "workspace_validation",
                timeout_s=verify_timeout_s,
            )
            validate_dur = round(time.monotonic() - t_val, 3)
            workspace_validated = bool(val_ok)
            ws_validation_detail = {"ok": val_ok, "errors": val_errors}
            delivery_status = "DELIVERED" if val_ok else "NOT_DELIVERED"
            if not val_ok:
                manifest_p = ws_dir / ".repoready" / "manifest.json"
                if manifest_p.is_file():
                    m = json.loads(manifest_p.read_text(encoding="utf-8"))
                    m["delivery_status"] = "NOT_DELIVERED"
                    m["limitations"] = [*m.get("limitations", []), *val_errors]
                    manifest_p.write_text(
                        json.dumps(m, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
                    )
        manifest_p = ws_dir / ".repoready" / "manifest.json"
        if manifest_p.is_file():
            ws_manifest_sha = file_sha256(manifest_p)

    strict_delivered = readiness == "READY" and delivery_status == "DELIVERED" and workspace_validated
    return {
        "readiness": readiness,
        "delivery_status": delivery_status,
        "workspace_validated": workspace_validated,
        "strict_delivered": strict_delivered,
        "workspace_dir": _rel_path(ws_dir),
        "workspace_manifest_sha256": ws_manifest_sha,
        "verification_report_path": _rel_path(target_dir / "verification_report.json"),
        "ws_validation": ws_validation_detail,
        "test_summary": dict(v_report.test_summary or {}),
        "durations": {
            "verification": ver_dur,
            "deliver": deliver_dur,
            "workspace_validate": validate_dur,
        },
    }


def _shared_terminal_verify_deliver(
    batch_dir: Path,
    cell: ScheduledCell,
    *,
    profile: RepositoryProfile,
    snapshot: RepositorySnapshot,
    plan: EnvironmentPlan,
    build_result: BuildResult,
    v_cfg: VerificationConfig,
    verify_timeout_s: int,
    do_deliver: bool,
    build_artifact_dir: Path | None = None,
) -> tuple[dict, str]:
    """Execute or reuse bound verification+delivery for identical initial-success candidates."""
    key_raw = (
        f"{snapshot.commit_sha}:{snapshot_digest(snapshot)}:"
        f"{build_result.image_id}:{environment_plan_hash(plan)}:{verification_config_hash(v_cfg)}:{do_deliver}"
    )
    term_key = hashlib.sha256(key_raw.encode()).hexdigest()[:16]
    term_dir = batch_dir / "shared_terminals" / cell.experiment / cell.sample["sample_id"] / term_key
    meta_path = term_dir / "shared_terminal.json"
    if meta_path.is_file():
        saved = json.loads(meta_path.read_text(encoding="utf-8"))
        outcome = saved.get("outcome") or {}
        ws_ok = True
        if outcome.get("workspace_manifest_sha256"):
            ws_manifest = term_dir / "workspace/.repoready/manifest.json"
            ws_ok = ws_manifest.is_file() and file_sha256(ws_manifest) == outcome["workspace_manifest_sha256"]
        if (
            saved.get("binding_key") == key_raw
            and saved.get("image_id") == build_result.image_id
            and saved.get("commit_sha") == snapshot.commit_sha
            and ws_ok
        ):
            return outcome, _rel_path(meta_path) or str(meta_path)
        raise BatchStopError("SHARED_TERMINAL_MISMATCH", f"Shared terminal mismatch at {meta_path}")

    term_dir.mkdir(parents=True, exist_ok=True)
    outcome = _verify_and_deliver_candidate(
        term_dir,
        profile=profile,
        snapshot=snapshot,
        plan=plan,
        build_result=build_result,
        v_cfg=v_cfg,
        verify_timeout_s=verify_timeout_s,
        do_deliver=do_deliver,
        build_artifact_dir=build_artifact_dir,
    )
    meta_path.write_text(
        json.dumps(
            {
                "binding_key": key_raw,
                "commit_sha": snapshot.commit_sha,
                "image_id": build_result.image_id,
                "outcome": outcome,
                "created_at": datetime.now(UTC).isoformat(),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return outcome, _rel_path(meta_path) or str(meta_path)


def execute_cell(
    batch_dir: Path,
    cfg: dict,
    cfg_digest: str,
    cfg_sha256: str,
    code_version: str,
    cell: ScheduledCell,
    *,
    ledger: PooledTokenLedger | None,
    allow_paid: bool,
    request_token_bound: int | None,
    fixture_index: dict | None = None,
    deliver_override: bool | None = None,
) -> dict:
    """Execute one physical attempt for a scheduled v2 cell and persist immutable result."""
    sid = cell.sample["sample_id"]
    attempt_base = batch_dir / cell.split / cell.experiment / sid / cell.group / "r1"
    run_dir, attempt_num = allocate_attempt_dir(attempt_base)
    started_iso = datetime.now(UTC).isoformat()
    ident = _cell_identity_payload(cfg, cfg_digest, cfg_sha256, code_version, cell)
    rec_cfg = cfg["recovery"]
    do_deliver = deliver_override if deliver_override is not None else (cell.experiment == "e1")

    try:
        (
            init_dir,
            art_id,
            snapshot,
            profile,
            plan,
            init_result,
            v_cfg,
            init_stages,
            reused_init,
        ) = load_or_run_shared_initial_build(batch_dir, cfg, cfg_sha256, cell, fixture_index=fixture_index)
    except BatchStopError:
        raise
    except Exception as exc:
        status, err_cls = classify_error_class(str(exc))
        record = {
            **ident,
            "attempt": attempt_num,
            "started_at": started_iso,
            "timestamp": datetime.now(UTC).isoformat(),
            "run_dir": str(run_dir),
            "status": status,
            "error_class": err_cls,
            "initial_artifact_id": None,
            "snapshot_digest": None,
            "plan_digest": None,
            "verification_config_hash": None,
            "image_id": None,
            "build_status": "ERROR",
            "initial_build_status": "ERROR",
            "recovery_status": None,
            "termination_reason": err_cls,
            "readiness": "NOT_VERIFIED",
            "delivery_status": "NOT_DELIVERED",
            "workspace_validated": False,
            "strict_delivered": False,
            "runnable": False,
            "shared_result_ref": None,
            "cleanup_pending": [],
            "model_calls": 0,
            "tokenizer_calls": 0,
            "tool_calls": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "stage_durations_s": {},
            "evidence_refs": {"run_dir": _rel_path(run_dir)},
            "error": str(exc),
        }
        (run_dir / "result.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        _append_jsonl(batch_dir / "attempts.jsonl", record)
        return record

    final_plan = plan
    final_build = init_result
    final_build_dir = init_dir
    rec_status = "INITIAL_SUCCESS" if init_result.status == "SUCCESS" else "NOT_RECOVERED"
    rebuilds = 0
    term_reason = (
        "BUILD_SUCCESS" if init_result.status == "SUCCESS" else (init_result.failure_stage or "FAILED")
    )
    model_calls = 0
    tokenizer_calls = 0
    tool_calls = 0
    prompt_tokens: int | None = 0
    completion_tokens: int | None = 0
    rec_dur = 0.0
    shared_result_ref: str | None = None
    recovery_dir: Path | None = None
    error_class: str | None = None
    rec_error: str | None = None

    if init_result.status != "SUCCESS" and cell.group != "static":
        recovery_dir = run_dir / "recovery"
        is_model_group = cell.group in MODEL_CAPABLE_GROUPS
        rule_first = cell.group == "hybrid"
        inject_knowledge = cell.group == "agent_injected"
        diag_v3 = is_model_group

        runtime = None
        pool_view = None
        if is_model_group:
            pool_view = ledger.pool_view(cell.pool) if ledger is not None else None
            key = os.environ.get("OPENAI_API_KEY") or ""
            if allow_paid and not key:
                raise BatchStopError("MISSING_API_KEY", "OPENAI_API_KEY required when allow_paid=True")
            mc = ModelConfig(
                cfg["main_model"]["model_name"],
                key or "disabled",
                os.environ.get("OPENAI_BASE_URL"),
                float(rec_cfg["round_timeout_s"]),
                False,
                temperature=cfg["main_model"]["temperature"],
            )
            pool_avail = pool_view.available if pool_view is not None else 0
            dyn_cfg = cfg.get("dynamic_reservation") or {}
            dyn_enabled = bool(dyn_cfg.get("enabled", False))
            runtime = AgentRuntime(
                mc,
                RuntimeLimits(
                    max_model_calls=int(rec_cfg["round_max_model_calls"]),
                    max_tool_calls=int(rec_cfg["round_max_tool_calls"]),
                    timeout=float(rec_cfg["round_timeout_s"]),
                    max_context_tokens=int(cfg["main_model"]["max_context_tokens"]),
                    max_output_tokens=int(cfg["main_model"]["max_output_tokens"]),
                    token_budget_cap=pool_avail,
                    request_token_bound=None if dyn_enabled else request_token_bound,
                    tokenizer_dynamic_reserve=dyn_enabled,
                    request_reserve_cap=int(dyn_cfg["request_reserve_cap"]) if dyn_enabled else None,
                    safety_margin_ratio=float(dyn_cfg.get("safety_margin_ratio", 0.10)),
                    safety_margin_min=int(dyn_cfg.get("safety_margin_min", 512)),
                    tokenizer_timeout=float(dyn_cfg.get("tokenizer_timeout_s", 10.0)),
                ),
            )

        rec_limits = RecoveryLimits(
            max_rebuilds=int(rec_cfg["max_rebuilds"]),
            total_timeout=float(rec_cfg["recovery_total_timeout_s"]),
            max_model_calls=int(rec_cfg["total_max_model_calls"]) if is_model_group else 0,
            max_tool_calls=int(rec_cfg["total_max_tool_calls"]) if is_model_group else 0,
        )
        t_rec = time.monotonic()
        rep = run_recovery(
            profile,
            snapshot,
            plan,
            recovery_dir,
            mode="rule_based" if cell.group == "rule" else "agent",
            rule_first=rule_first,
            inject_knowledge=inject_knowledge,
            diagnostic_v3=diag_v3,
            token_ledger=pool_view,
            allow_paid=allow_paid,
            limits=rec_limits,
            runtime=runtime,
            initial_result=init_result,
            initial_artifact=init_dir,
            network=True,
            build_timeout=float(
                rec_cfg["fixture_install_timeout_s"]
                if cell.experiment == "e2"
                else rec_cfg["envbench_install_timeout_s"]
            ),
            smoke_timeout=float(rec_cfg["smoke_timeout_s"]),
            install_timeout=float(
                rec_cfg["fixture_install_timeout_s"]
                if cell.experiment == "e2"
                else rec_cfg["envbench_install_timeout_s"]
            ),
            project_build_timeout=float(
                rec_cfg["fixture_project_build_timeout_s"]
                if cell.experiment == "e2"
                else rec_cfg["envbench_project_build_timeout_s"]
            ),
            verification_config=v_cfg,
        )
        rec_dur = round(time.monotonic() - t_rec, 3)
        rec_status = rep.get("status", "NOT_RECOVERED")
        rebuilds = int(rep.get("rebuilds", 0))
        term_reason = rep.get("termination_reason") or term_reason
        model_calls = int(rep.get("model_calls", 0))
        tokenizer_calls = int(rep.get("tokenizer_calls") or 0)
        tool_calls = int(rep.get("tool_calls", 0))
        prompt_tokens = rep.get("prompt_tokens")
        completion_tokens = rep.get("completion_tokens")
        rec_error = rep.get("error")
        if rep.get("final_artifact"):
            final_build_dir = Path(rep["final_artifact"])
        if (recovery_dir / "environment_plan.json").is_file():
            final_plan = EnvironmentPlan.model_validate_json(
                (recovery_dir / "environment_plan.json").read_text()
            )
        if (recovery_dir / "build_result.json").is_file():
            final_build = BuildResult.model_validate_json((recovery_dir / "build_result.json").read_text())
        # Surface model/service transport errors cleanly for StopController
        if term_reason in {"DIAGNOSTIC_FAILED", "DIAGNOSTIC_TIMEOUT"}:
            hist_p = recovery_dir / "recovery_history.json"
            if hist_p.is_file():
                hist = json.loads(hist_p.read_text(encoding="utf-8"))
                if hist:
                    ar = (hist[-1].get("diagnostic") or {}).get("agent_result") or {}
                    if ar.get("status") in {"model_error", "timeout"}:
                        error_class = "TRANSIENT_API"

    # Verification & Delivery
    ver_outcome = {
        "readiness": "NOT_VERIFIED",
        "delivery_status": "NOT_DELIVERED",
        "workspace_validated": False,
        "strict_delivered": False,
        "workspace_dir": None,
        "workspace_manifest_sha256": None,
        "verification_report_path": None,
        "ws_validation": None,
        "test_summary": {},
        "durations": {"verification": 0.0, "deliver": 0.0, "workspace_validate": 0.0},
    }
    if final_build.status == "SUCCESS" and final_build.image_id:
        if init_result.status == "SUCCESS":
            ver_outcome, shared_result_ref = _shared_terminal_verify_deliver(
                batch_dir,
                cell,
                profile=profile,
                snapshot=snapshot,
                plan=final_plan,
                build_result=final_build,
                v_cfg=v_cfg,
                verify_timeout_s=int(rec_cfg["verify_timeout_s"]),
                do_deliver=do_deliver,
                build_artifact_dir=final_build_dir,
            )
        else:
            ver_outcome = _verify_and_deliver_candidate(
                run_dir,
                profile=profile,
                snapshot=snapshot,
                plan=final_plan,
                build_result=final_build,
                v_cfg=v_cfg,
                verify_timeout_s=int(rec_cfg["verify_timeout_s"]),
                do_deliver=do_deliver,
                build_artifact_dir=final_build_dir,
            )

    cell_status = "COMPLETED"
    if term_reason in {"NOT_RUN_BUDGET", "PAID_DISABLED"}:
        cell_status = term_reason
    elif error_class == "TRANSIENT_API":
        cell_status = "INFRA_ERROR"

    stage_durs = {
        **init_stages,
        "initial_reused": reused_init,
        "recovery": rec_dur,
        **ver_outcome["durations"],
    }
    record = {
        **ident,
        "attempt": attempt_num,
        "started_at": started_iso,
        "timestamp": datetime.now(UTC).isoformat(),
        "run_dir": str(run_dir),
        "status": cell_status,
        "error_class": error_class,
        "initial_artifact_id": art_id,
        "snapshot_digest": snapshot_digest(snapshot),
        "plan_digest": environment_plan_hash(final_plan),
        "verification_config_hash": verification_config_hash(v_cfg),
        "image_id": final_build.image_id,
        "build_status": final_build.status,
        "initial_build_status": init_result.status,
        "initial_failure_stage": init_result.failure_stage,
        "recovery_status": rec_status,
        "rebuilds": rebuilds,
        "termination_reason": term_reason,
        "readiness": ver_outcome["readiness"],
        "delivery_status": ver_outcome["delivery_status"],
        "workspace_validated": ver_outcome["workspace_validated"],
        "strict_delivered": ver_outcome["strict_delivered"],
        "runnable": ver_outcome["readiness"] in {"READY", "PARTIAL"},
        "shared_result_ref": shared_result_ref,
        "cleanup_pending": list(final_build.cleanup_pending or []),
        "model_calls": model_calls,
        "tokenizer_calls": tokenizer_calls,
        "tool_calls": tool_calls,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "test_summary": ver_outcome["test_summary"],
        "stage_durations_s": stage_durs,
        "evidence_refs": {
            "initial_dir": _rel_path(init_dir),
            "run_dir": _rel_path(run_dir),
            "recovery_dir": _rel_path(recovery_dir),
            "verification_report": ver_outcome["verification_report_path"],
            "workspace_dir": ver_outcome["workspace_dir"],
        },
        "error": rec_error,
    }
    (run_dir / "result.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    _append_jsonl(batch_dir / "attempts.jsonl", record)
    return record


def main(argv: list[str] | None = None) -> int:
    load_model_environment()
    _ensure_git_proxy()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--batch", required=True, help="Isolated batch ID under benchmarks/results/raw/v2.0/")
    parser.add_argument("--split", choices=["dev", "test"], default="test")
    parser.add_argument("--suite", default="e1,e2", help="Comma-separated suites: e1, e2, dev_pilot")
    parser.add_argument("--stage", choices=["offline", "paid", "all"], default="offline")
    parser.add_argument("--sample-id", default=None, help="Optional single sample_id filter")
    parser.add_argument("--dev-manifest", type=Path, default=DEV_MANIFEST, help="Dev-only manifest path")
    parser.add_argument("--dry-run", action="store_true", help="Print schedule, digests, and caps only")
    parser.add_argument(
        "--freeze", action="store_true", help="Write/verify freeze.json without running cells"
    )
    parser.add_argument("--allow-paid", action="store_true", help="Explicit paid model authorization flag")
    parser.add_argument("--budget-mode", choices=["formal", "dev_only"], default="formal")
    parser.add_argument(
        "--auth-grant-id",
        default="default",
        help="Authorization scope ID; reuse shares cumulative cap, new ID marks explicit additional grant",
    )
    parser.add_argument("--authorized-tokens", type=int, default=None)
    parser.add_argument("--balance-tokens", type=int, default=None)
    parser.add_argument("--accounted-tokens", type=int, default=None)
    parser.add_argument("--request-token-bound", type=int, default=None)
    parser.add_argument("--dev-rollover-to-e1", type=int, default=0)
    args = parser.parse_args(argv)

    cfg, cfg_digest = load_config(args.config)
    if cfg.get("protocol_version") != "v2.0":
        parser.error("v2_runner requires protocol_version == 'v2.0'")
    cfg_sha256 = full_digest(cfg)
    suites = [s.strip() for s in args.suite.split(",") if s.strip()]

    if args.budget_mode == "dev_only" and (args.split != "dev" or bool(set(suites) & FORMAL_SUITES)):
        raise SystemExit("[REFUSED] dev_only budget mode forbids formal suites (e1/e2) and split='test'")

    paid_ok, global_cap, req_bound, paid_reason, cross_info = evaluate_paid_gate(
        cfg,
        allow_paid=args.allow_paid,
        authorized_tokens=args.authorized_tokens,
        balance_tokens=args.balance_tokens,
        accounted_tokens=args.accounted_tokens,
        request_token_bound_override=args.request_token_bound,
        budget_mode=args.budget_mode,
        auth_grant_id=args.auth_grant_id,
        suites=suites,
        split=args.split,
        raw_v2_root=RAW_V2_ROOT,
        current_batch=args.batch,
    )
    pool_prior = (
        {"dev": int((cross_info.get("prior_spent_by_grant") or {}).get(args.auth_grant_id, 0))}
        if args.budget_mode == "dev_only" and args.auth_grant_id != "default"
        else cross_info.get("prior_spent_by_pool")
    )
    pool_caps = compute_pool_caps(
        cfg["budget"],
        global_cap if paid_ok else 0,
        budget_mode=args.budget_mode,
        dev_rollover_to_e1=args.dev_rollover_to_e1 if paid_ok else 0,
        prior_spent_by_pool=pool_prior,
    )
    batch_dir = RAW_V2_ROOT / args.batch
    code_version = _runner_code_version()

    # Never create an erroneous zero-budget freeze.json when paid authorization/budget gate fails.
    if not args.dry_run and (args.allow_paid or args.stage == "paid") and not paid_ok:
        raise SystemExit(f"[REFUSED] {paid_reason}")

    dev_selected_sample = None
    dev_selection: dict | None = None
    dev_screening: list[dict] = []
    dev_candidate_count: int | None = None
    if suites == ["dev_pilot"]:
        dev_cands = load_dev_candidates(args.dev_manifest)
        dev_candidate_count = len(dev_cands)
        freeze_path = batch_dir / "freeze.json"
        if freeze_path.is_file():
            saved_freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
            saved_sel = saved_freeze.get("dev_selection")
            if isinstance(saved_sel, dict) and saved_sel.get("sample_id"):
                matched = [s for s in dev_cands if s["sample_id"] == saved_sel["sample_id"]]
                if not matched:
                    raise SystemExit(
                        f"[FREEZE_MISMATCH] Frozen dev sample {saved_sel['sample_id']} "
                        f"not in {args.dev_manifest}"
                    )
                if saved_sel.get("commit_sha") and matched[0].get("commit_sha") != saved_sel["commit_sha"]:
                    raise SystemExit(
                        f"[FREEZE_MISMATCH] Frozen dev commit mismatch for {saved_sel['sample_id']}"
                    )
                dev_selected_sample = matched[0]
                dev_selection = saved_sel
        if dev_selected_sample is None and args.sample_id:
            matched = [s for s in dev_cands if s["sample_id"] == args.sample_id]
            if not matched:
                raise SystemExit(
                    f"[INVALID_SAMPLE] dev sample {args.sample_id} not found in {args.dev_manifest}"
                )
            dev_selected_sample = matched[0]
            dev_selection = {
                "sample_id": dev_selected_sample["sample_id"],
                "repository": dev_selected_sample.get("repository"),
                "commit_sha": dev_selected_sample.get("commit_sha"),
                "initial_artifact_id": None,
                "failure_category": None,
                "initial_failure_stage": None,
                "scheduled_cells": 2,
                "selection_mode": "explicit_sample_id",
            }
        elif dev_selected_sample is None and not args.dry_run:
            dev_selected_sample, dev_screening = select_first_failing_dev_sample(
                batch_dir, cfg, cfg_sha256, dev_cands, file_sha256(args.dev_manifest)
            )
            if dev_selected_sample is None:
                raise SystemExit(
                    f"[NO_QUALIFYING_DEV_FAILURE] Checked {len(dev_screening)} "
                    f"dev candidates: {dev_screening}"
                )
            winner = next(
                (r for r in dev_screening if r.get("sample_id") == dev_selected_sample["sample_id"]),
                {},
            )
            dev_selection = {
                "sample_id": dev_selected_sample["sample_id"],
                "repository": dev_selected_sample.get("repository"),
                "commit_sha": dev_selected_sample.get("commit_sha"),
                "initial_artifact_id": winner.get("initial_artifact_id"),
                "failure_category": winner.get("failure_category"),
                "initial_failure_stage": winner.get("initial_failure_stage"),
                "scheduled_cells": 2,
                "selection_mode": "first_qualifying_failure",
            }

    cells, manifest_digests = build_schedule(
        suites,
        split=args.split,
        dev_manifest=args.dev_manifest,
        sample_id_filter=args.sample_id,
        dev_selected_sample=dev_selected_sample,
    )

    summary = {
        "batch": args.batch,
        "batch_dir": _rel_path(batch_dir),
        "protocol_version": cfg["protocol_version"],
        "config_digest": cfg_digest,
        "config_sha256": cfg_sha256,
        "code_version": code_version,
        "suites": suites,
        "split": args.split,
        "stage": args.stage,
        "budget_mode": args.budget_mode,
        "auth_grant_id": args.auth_grant_id,
        "total_cells": len(cells),
        "offline_cells": sum(1 for c in cells if c.group not in MODEL_CAPABLE_GROUPS),
        "model_capable_cells": sum(1 for c in cells if c.group in MODEL_CAPABLE_GROUPS),
        "dev_candidate_count": dev_candidate_count,
        "dev_selection": dev_selection,
        "expected_execution_cells": 2 if suites == ["dev_pilot"] else len(cells),
        "manifest_digests": manifest_digests,
        "paid_gate": {
            "paid_ok": paid_ok,
            "reason": paid_reason,
            "global_cap": global_cap,
            "request_token_bound": req_bound,
            "pool_caps": pool_caps,
            "cross_batch": cross_info,
        },
    }

    if args.dry_run:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0

    if dev_selection is not None:
        print(
            "[DEV SELECTION] "
            f"sample_id={dev_selection['sample_id']} "
            f"repo={dev_selection.get('repository')} "
            f"commit={dev_selection.get('commit_sha')} "
            f"initial_artifact_id={dev_selection.get('initial_artifact_id')} "
            f"failure={dev_selection.get('failure_category')}/{dev_selection.get('initial_failure_stage')} "
            f"scheduled_cells={len(cells)}"
        )

    freeze_info = write_or_verify_freeze(
        batch_dir,
        cfg,
        cfg_digest,
        cfg_sha256,
        suites=suites,
        split=args.split,
        cells=cells,
        manifest_digests=manifest_digests,
        global_cap=global_cap if paid_ok else 0,
        pool_caps=pool_caps,
        budget_mode=args.budget_mode,
        auth_grant_id=args.auth_grant_id,
        request_token_bound=req_bound if paid_ok else None,
        prior_v2_spent_tokens=int(cross_info.get("prior_spent_tokens", 0)),
        dev_rollover_to_e1=args.dev_rollover_to_e1 if paid_ok else 0,
        dev_selection=dev_selection,
        allow_dirty_code=(args.split == "dev"),
    )
    if args.freeze:
        print(json.dumps(freeze_info, ensure_ascii=False, indent=2))
        return 0

    if cfg.get("download", {}).get("apt_mirror"):
        os.environ.setdefault("REPOREADY_APT_MIRROR", cfg["download"]["apt_mirror"])

    ledger = (
        PooledTokenLedger(
            batch_dir / "requests.jsonl",
            global_cap,
            pool_caps,
            auth_grant_id=args.auth_grant_id,
        )
        if paid_ok
        else None
    )
    fixture_index = None
    if "e2" in suites:
        from benchmarks.fixtures.build_fixtures import build_all

        fixture_index = build_all()

    stopper = StopController(max_consecutive_service_errors=2)
    max_retries = int(cfg["recovery"]["max_infra_retries"])

    try:
        for cell in cells:
            is_model_cell = cell.group in MODEL_CAPABLE_GROUPS
            if args.stage == "offline" and is_model_cell:
                continue
            if args.stage == "paid" and not is_model_cell:
                continue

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

            print(f"[RUN] {cell.experiment} | {cell.sample['sample_id']} | {cell.group}")
            rec = execute_cell(
                batch_dir,
                cfg,
                cfg_digest,
                cfg_sha256,
                code_version,
                cell,
                ledger=ledger,
                allow_paid=paid_ok,
                request_token_bound=req_bound,
                fixture_index=fixture_index,
            )
            print(
                f"  -> status={rec['status']} init={rec.get('initial_build_status')} "
                f"rec={rec.get('recovery_status')} rdy={rec.get('readiness')} "
                f"strict={rec.get('strict_delivered')} "
                f"tok=({rec.get('prompt_tokens')},{rec.get('completion_tokens')})"
            )
            stopper.observe(rec, ledger=ledger)
    except BatchStopError as exc:
        stop_payload = {
            "stopped": True,
            "reason": exc.reason,
            "detail": exc.detail,
            "last_completed_key": exc.last_key,
            "timestamp": datetime.now(UTC).isoformat(),
            "ledger": ledger.summary() if ledger is not None else None,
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
                "dev_screening": dev_screening or None,
                "ledger": ledger.summary() if ledger is not None else None,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
