"""Program-controlled finite feedback loop, shared by all recovery modes."""

from __future__ import annotations

import hashlib
import json
import math
import time
import uuid
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from pathlib import Path

from .builder import _check_output, _json, build_environment
from .diagnostic import DiagnosisError, diagnose, rule_diagnosis
from .environment import EnvironmentPlan, validate_plan
from .failure import classify_failure, plan_fingerprint
from .paths import redact_text
from .recovery_policy import UnsupportedAction, apply_recovery
from .runtime import AgentRuntime, ModelConfig


@dataclass(frozen=True)
class RecoveryLimits:
    max_rebuilds: int = 2
    total_timeout: float = 900
    max_model_calls: int = 8
    max_tool_calls: int = 32

    def __post_init__(self):
        if (
            isinstance(self.total_timeout, bool)
            or not isinstance(self.total_timeout, (int, float))
            or not math.isfinite(self.total_timeout)
            or not 0 < self.total_timeout <= 86400
        ):
            raise ValueError("Recovery total timeout must be finite and positive")
        for field in ("max_rebuilds", "max_model_calls", "max_tool_calls"):
            value = getattr(self, field)
            if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= 100:
                raise ValueError("Recovery counters must be bounded nonnegative integers")


def run_recovery(
    profile,
    snapshot,
    initial_plan,
    output,
    *,
    mode="rule_based",
    rule_first=False,
    inject_knowledge=False,
    diagnostic_v3=False,
    token_ledger=None,
    allow_paid=False,
    limits=None,
    runtime=None,
    retriever=None,
    initial_result=None,
    initial_artifact=None,
    build_fn=None,
    network=True,
    build_timeout=600,
    smoke_timeout=120,
    install_timeout=None,
    project_build_timeout=None,
    verification_config=None,
):
    if (rule_first or inject_knowledge) and mode != "agent":
        raise ValueError("Experimental routing requires agent mode")
    if inject_knowledge and rule_first:
        raise ValueError("Injection requires an independent retriever")
    if mode not in {"rule_based", "agent", "agent_rag"}:
        raise ValueError("Unknown recovery mode")
    if mode != "rule_based" and runtime is None:
        raise ValueError("Agent recovery requires an actual configured runtime")
    limits = limits or RecoveryLimits()
    for value in (install_timeout, project_build_timeout):
        if value is not None and (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value <= 0
        ):
            raise ValueError("Stage timeouts must be finite positive numbers")
    output = Path(output)
    _check_output(output, snapshot)
    if any((output / name).exists() for name in ("recovery_history.json", "recovery_report.json")):
        raise ValueError("Recovery artifacts must not already exist")
    output.mkdir(parents=True, exist_ok=True)
    plan = EnvironmentPlan.model_validate(initial_plan.model_dump())
    validate_plan(plan, profile, snapshot)
    started = time.monotonic()
    deadline = started + limits.total_timeout
    task_id = str(uuid.uuid4())
    history = []
    seen_plans = {plan_fingerprint(plan)}
    seen_errors = set()
    model_calls = tokenizer_calls = tool_calls = prompt_tokens = completion_tokens = rebuilds = 0
    unknown_prompt = unknown_completion = False
    report = {
        "task_id": task_id,
        "mode": mode,
        "commit_sha": snapshot.commit_sha,
        "snapshot_digest": plan.snapshot_digest,
        "status": "NOT_RECOVERED",
        "termination_reason": None,
        "readiness": "NOT_VERIFIED",
        "verification_config_hash": None,
        "limits": asdict(limits),
        "build_network": network,
        "build_stage_timeout": build_timeout,
        "smoke_timeout": smoke_timeout,
    }
    build_fn = build_fn or build_environment
    result = None
    artifact = Path(initial_artifact) if initial_artifact else output / "attempt-000"

    def trace(operation, **details):
        with (output / "trace.jsonl").open("a") as stream:
            stream.write(
                json.dumps(
                    {
                        "task_id": task_id,
                        "event_id": str(uuid.uuid4()),
                        "commit_sha": snapshot.commit_sha,
                        "elapsed": time.monotonic() - started,
                        "timestamp": datetime.now(UTC).isoformat(),
                        "operation": operation,
                        **details,
                    }
                )
                + "\n"
            )

    def build(current, index):
        folder = output / f"attempt-{index:03d}"
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("Recovery wall budget exhausted before rebuild")
        actual = build_fn(
            profile,
            snapshot,
            current,
            folder,
            network=network,
            timeout=min(build_timeout, remaining),
            smoke_timeout=min(smoke_timeout, remaining),
            deadline=deadline,
            install_timeout=min(install_timeout, remaining) if install_timeout else None,
            project_build_timeout=min(project_build_timeout, remaining) if project_build_timeout else None,
            **({"verification_config": verification_config} if verification_config is not None else {}),
        )
        return actual, folder

    try:
        _json(output / "initial_environment_plan.json", plan.model_dump(mode="json"))
        if verification_config is not None:
            from .verifier import verification_config_hash

            report["verification_config_hash"] = verification_config_hash(verification_config)
            _json(output / "verification_config.json", verification_config.model_dump(mode="json"))
        if initial_result is None:
            result, artifact = build(plan, 0)
        else:
            candidate = initial_result
            # Resume only from the exact committed source and its saved plan/result binding.
            if (
                candidate.commit_sha != snapshot.commit_sha
                or candidate.snapshot_digest != plan.snapshot_digest
            ):
                raise ValueError("Initial build evidence belongs to a different snapshot")
            raw = json.loads((artifact / "environment_plan.json").read_text())
            saved = EnvironmentPlan.model_validate(raw)
            digest = hashlib.sha256(
                json.dumps(raw, ensure_ascii=False, separators=(",", ":")).encode()
            ).hexdigest()
            from .environment import BuildResult

            actual_saved = BuildResult.model_validate_json((artifact / "build_result.json").read_text())
            if (
                actual_saved != candidate
                or candidate.plan_digest != digest
                or plan_fingerprint(saved) != plan_fingerprint(plan)
            ):
                raise ValueError("Initial plan differs from the bound build evidence")
            result = candidate
        while True:
            trace("build_result", status=result.status, artifact=str(artifact), image_id=result.image_id)
            if result.status == "UNKNOWN_OUTCOME" or result.cleanup_pending:
                report["termination_reason"] = "UNKNOWN_OUTCOME"
                break
            if result.status == "SUCCESS":
                report["status"] = "RECOVERED" if rebuilds else "INITIAL_SUCCESS"
                report["termination_reason"] = "BUILD_SUCCESS"
                break
            if time.monotonic() >= deadline:
                report["termination_reason"] = "TIME_BUDGET"
                break
            if rebuilds >= limits.max_rebuilds:
                report["termination_reason"] = "REBUILD_BUDGET"
                break
            failure = classify_failure(result, artifact, plan)
            if failure.error_fingerprint in seen_errors and failure.category != "NETWORK":
                report["termination_reason"] = "REPEATED_FAILURE"
                break
            seen_errors.add(failure.error_fingerprint)
            entry = {
                "attempt": rebuilds + 1,
                "failure": failure.model_dump(),
                "fingerprint": failure.fingerprint,
                "error_fingerprint": failure.error_fingerprint,
                "before_plan": plan.model_dump(mode="json"),
                "input_artifact": str(artifact),
            }
            history.append(entry)
            audit = {}
            try:
                if rule_first:
                    entry["remaining_budget"] = dict(
                        rebuilds=limits.max_rebuilds - rebuilds,
                        model_calls=limits.max_model_calls - model_calls,
                        tool_calls=limits.max_tool_calls - tool_calls,
                        seconds=max(0, deadline - time.monotonic()),
                    )
                proposal = None
                if mode == "rule_based" or (rule_first and len(history) == 1):
                    proposal = rule_diagnosis(profile, snapshot, plan, failure)
                    if rule_first:
                        entry["rule_proposal"] = proposal.model_dump(mode="json")
                        if not proposal.recoverable and failure.category not in {
                            "SOURCE_CODE",
                            "EXTERNAL_SERVICE",
                        }:
                            entry["fallback_reason"] = "rule_unmatched"
                            proposal = None
                if rule_first:
                    entry["router_decision"] = "rule" if proposal else "agent"
                    if len(history) > 1:
                        entry["fallback_reason"] = "rule_rebuild_failed"
                if proposal is None:
                    remaining_models = limits.max_model_calls - model_calls
                    remaining_tools = limits.max_tool_calls - tool_calls
                    if remaining_models <= 0 or remaining_tools <= 0:
                        report["termination_reason"] = "MODEL_BUDGET"
                        break
                    bounded = AgentRuntime(
                        runtime.model_factory,
                        replace(
                            runtime.limits,
                            token_budget_cap=(
                                max(0, runtime.limits.token_budget_cap - prompt_tokens - completion_tokens)
                                if runtime.limits.token_budget_cap is not None
                                else None
                            ),
                            max_model_calls=min(runtime.limits.max_model_calls, remaining_models),
                            max_tool_calls=min(runtime.limits.max_tool_calls, remaining_tools),
                            timeout=min(runtime.limits.timeout, max(0.01, deadline - time.monotonic())),
                        ),
                    )
                    experimental = diagnostic_v3 or rule_first or inject_knowledge
                    if (
                        experimental
                        and isinstance(runtime.model_factory, ModelConfig)
                        and (not allow_paid or token_ledger is None)
                    ):
                        report["termination_reason"] = "PAID_DISABLED"
                        break
                    lease_key = f"{task_id}/{len(history)}"
                    if token_ledger is not None:
                        cap = bounded.limits.token_budget_cap
                        if getattr(token_ledger, "overrun_halted", False):
                            report["termination_reason"] = "RESERVE_OVERRUN"
                            break
                        if bounded.limits.tokenizer_dynamic_reserve:
                            per_req_cap = bounded.limits.request_reserve_cap
                            min_reserve = (
                                bounded.limits.max_output_tokens + bounded.limits.safety_margin_min + 1
                            )
                            if not cap or not per_req_cap or min(cap, token_ledger.available) < min_reserve:
                                report["termination_reason"] = "NOT_RUN_BUDGET"
                                break
                            grant = min(
                                cap,
                                token_ledger.available,
                                per_req_cap * bounded.limits.max_model_calls,
                            )
                        else:
                            bound = bounded.limits.request_token_bound
                            if not cap or not bound or min(cap, token_ledger.available) < bound:
                                report["termination_reason"] = "NOT_RUN_BUDGET"
                                break
                            grant = min(cap, token_ledger.available, bound * bounded.limits.max_model_calls)
                        bounded = AgentRuntime(
                            runtime.model_factory, replace(bounded.limits, token_budget_cap=grant)
                        )
                        token_ledger.reserve(lease_key, grant)
                        entry["lease"] = lease_key
                    if inject_knowledge:
                        from .retrieval import KnowledgeRetriever

                        retriever = KnowledgeRetriever(python_version=plan.python_version, platform="linux")
                    try:
                        proposal, audit = diagnose(
                            profile,
                            snapshot,
                            plan,
                            result,
                            artifact,
                            failure,
                            history[:-1],
                            {
                                "model_calls": remaining_models,
                                "tool_calls": remaining_tools,
                                "seconds": deadline - time.monotonic(),
                            },
                            runtime=bounded,
                            retriever=retriever if mode == "agent_rag" or inject_knowledge else None,
                            inject_knowledge=inject_knowledge,
                            diagnostic_v3=diagnostic_v3 or rule_first or inject_knowledge,
                        )
                    except DiagnosisError as exc:
                        audit = exc.audit
                        raise
                    finally:
                        entry["diagnostic"] = audit
                        metadata = audit.get("agent_result", {}).get("model_metadata", {})
                        if metadata:
                            report["model_metadata"] = metadata
                        for tok_ev in audit.get("agent_result", {}).get("tokenizer_events", []):
                            report.setdefault("tokenizer_events", []).append(tok_ev)
                            trace("tokenizer_request", **tok_ev)
                        for request in audit.get("agent_result", {}).get("request_usage", []):
                            enriched = {
                                **metadata,
                                "prompt_version": audit.get("prompt_version")
                                or metadata.get("prompt_version"),
                                **request,
                            }
                            report.setdefault("request_usage", []).append(enriched)
                            trace("model_request", **enriched)
                        usage = audit.get("agent_result", {})
                        model_calls += usage.get("model_calls", 0)
                        tokenizer_calls += usage.get("tokenizer_calls", 0)
                        tool_calls += usage.get("tool_calls", 0)
                        prompt_tokens += usage.get("prompt_tokens") or 0
                        completion_tokens += usage.get("completion_tokens") or 0
                        if usage.get("model_calls", 0):
                            unknown_prompt |= usage.get("prompt_tokens") is None
                            unknown_completion |= usage.get("completion_tokens") is None
                        if token_ledger is not None:
                            requests = usage.get("request_usage", [])
                            confirmed = (
                                usage.get("status") in ("completed", "invalid_output", "budget_exceeded")
                                and usage.get("model_calls") == len(requests)
                                and all(
                                    (usage.get(field) or 0) == sum(r.get(field) or 0 for r in requests)
                                    for field in ("prompt_tokens", "completion_tokens")
                                )
                                and all(
                                    type(r.get("prompt_tokens")) is int
                                    and type(r.get("completion_tokens")) is int
                                    for r in requests
                                )
                            )
                            if confirmed:
                                total_actual = sum(
                                    r["prompt_tokens"] + r["completion_tokens"] for r in requests
                                )
                                if bounded.limits.tokenizer_dynamic_reserve:
                                    any_overrun = total_actual > grant or any(
                                        (r.get("reserve_overrun") or 0) > 0
                                        or r.get("settlement_status") == "RESERVE_OVERRUN"
                                        for r in requests
                                    )
                                else:
                                    any_overrun = total_actual > grant or any(
                                        r["prompt_tokens"] + r["completion_tokens"]
                                        > bounded.limits.request_token_bound
                                        for r in requests
                                    )
                                _json(output / "recovery_history.json", history)
                                if any_overrun:
                                    entry["reserve_overrun"] = True
                                    if hasattr(token_ledger, "record_overrun"):
                                        token_ledger.record_overrun(lease_key, requests)
                                    else:
                                        entry["unsettled_lease"] = lease_key
                                else:
                                    token_ledger.settle(lease_key, requests)
                            else:
                                entry["unsettled_lease"] = lease_key
                    if "reserve_overrun" in entry:
                        report["termination_reason"] = "RESERVE_OVERRUN"
                        break
                    if "unsettled_lease" in entry:
                        report["termination_reason"] = "UNSETTLED_USAGE"
                        break
                entry["recovery_plan"] = proposal.model_dump(mode="json")
                known = {
                    "build_result",
                    *(f"execution:{i}" for i in range(len(result.executions))),
                    *(f"file:{p}" for p in snapshot.files),
                    *failure.evidence_refs,
                }
                knowledge = {
                    hit["id"]
                    for query in audit.get("retrievals", [])
                    for hit in query.get("results", [])
                    if isinstance(hit, dict) and "id" in hit
                }
                changed, diff = apply_recovery(
                    proposal,
                    plan,
                    profile,
                    snapshot,
                    known_evidence=known,
                    known_knowledge=knowledge,
                    transient=failure.category == "NETWORK" and result.status in {"FAILED", "TIMEOUT"},
                    verification_config=verification_config,
                )
                entry["diff"] = diff
                entry["after_plan"] = changed.model_dump(mode="json")
                if not proposal.recoverable or any(a.type == "STOP" for a in proposal.actions):
                    report["termination_reason"] = "UNRECOVERABLE"
                    break
                retry = proposal.actions[0].type == "RETRY"
                fingerprint = plan_fingerprint(changed)
                if not retry and (not diff or fingerprint in seen_plans):
                    report["termination_reason"] = "NO_PROGRESS"
                    break
                seen_plans.add(fingerprint)
                if time.monotonic() >= deadline:
                    report["termination_reason"] = "TIME_BUDGET"
                    break
                # Update only after the next actual build has been attempted, never point at a stale success.
                rebuilt, location = build(changed, rebuilds + 1)
                plan, result, artifact = changed, rebuilt, location
                rebuilds += 1
                entry["build_result"] = result.model_dump(mode="json")
                entry["output_artifact"] = str(artifact)
            except UnsupportedAction as exc:
                entry["error"] = str(exc)
                report["termination_reason"] = "UNSUPPORTED_ACTION"
                break
            except DiagnosisError as exc:
                entry["error"] = str(exc)
                status = audit.get("agent_result", {}).get("status")
                if "reserve_overrun" in entry:
                    report["termination_reason"] = "RESERVE_OVERRUN"
                elif "unsettled_lease" in entry:
                    report["termination_reason"] = "UNSETTLED_USAGE"
                else:
                    agent_err = str(audit.get("agent_result", {}).get("error") or "")
                    if status == "budget_exceeded":
                        if "[TOKENIZER_SERVICE_ERROR]" in agent_err:
                            report["termination_reason"] = "TOKENIZER_SERVICE_ERROR"
                        elif "[TOKENIZER_COUNT_INVALID]" in agent_err:
                            report["termination_reason"] = "TOKENIZER_COUNT_INVALID"
                        elif "[TOKENIZER_CONTEXT_EXCEEDED]" in agent_err:
                            report["termination_reason"] = "TOKENIZER_CONTEXT_EXCEEDED"
                        else:
                            report["termination_reason"] = "MODEL_BUDGET"
                    else:
                        report["termination_reason"] = {
                            "timeout": "DIAGNOSTIC_TIMEOUT",
                        }.get(status, "DIAGNOSTIC_FAILED")
                break
            except ValueError as exc:
                entry["error"] = redact_text(str(exc))
                report["termination_reason"] = "POLICY_DENIED"
                break
            finally:
                _json(output / "recovery_history.json", history)
    except TimeoutError as exc:
        report["termination_reason"] = "TIME_BUDGET"
        report["error"] = str(exc)
    except (ValueError, OSError) as exc:
        report["termination_reason"] = "INVALID_INPUT"
        report["error"] = redact_text(str(exc))
    finally:
        report.update(
            rebuilds=rebuilds,
            model_calls=model_calls,
            tokenizer_calls=tokenizer_calls,
            tool_calls=tool_calls,
            prompt_tokens=None if unknown_prompt else prompt_tokens,
            completion_tokens=None if unknown_completion else completion_tokens,
            duration=time.monotonic() - started,
            final_artifact=str(artifact),
            image_id=result.image_id if result else None,
        )
        _json(output / "recovery_history.json", history)
        _json(output / "environment_plan.json", plan.model_dump(mode="json"))
        if result:
            _json(output / "build_result.json", result.model_dump(mode="json"))
            if (artifact / "build.log").is_file():
                # Logs remain in attempt dirs; root file is an index, not a fabricated execution transcript.
                (output / "build.log").write_text(f"Final build log: {artifact / 'build.log'}\n")
        trace("recovery_finished", **report)
        _json(output / "recovery_report.json", report)
    return report
