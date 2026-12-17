# ruff: noqa: E501
"""Deterministic offline audit & corrected statistics generator for Phase 06B/07B v2.0 results.

Reads ONLY frozen manifests, raw v2.0 artifacts (dev01, main01), e3a1 summary, and
fresh_pytest_comparison.json. Makes ZERO network or model calls.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
E1_MANIFEST = REPO_ROOT / "benchmarks/datasets/v2.0/e1/manifest.jsonl"
E2_MANIFEST = REPO_ROOT / "benchmarks/datasets/v2.0/e2/manifest.jsonl"
DEV01_DIR = REPO_ROOT / "benchmarks/results/raw/v2.0/dev01"
MAIN01_DIR = REPO_ROOT / "benchmarks/results/raw/v2.0/main01"
E3A1_SUMMARY = REPO_ROOT / "benchmarks/results/processed/v2.0/e3a1/summary.json"
FRESH_PYTEST_PATH = REPO_ROOT / "benchmarks/results/processed/v2.0/main01/fresh_pytest_comparison.json"
DEFAULT_OUT = REPO_ROOT / "benchmarks/results/processed/v2.0/main01/audit_v2_summary.json"

# Audited root-cause classification for all 15 frozen E1 repositories (from raw logs & recovery histories)
E1_ROOT_CAUSES: dict[str, dict[str, str]] = {
    "E-01": {
        "primary_category": "Infrastructure",
        "secondary_category": "None",
        "detail": "Docker container.commit() ReadTimeout on large PyTorch/sbi layer -> UNKNOWN_OUTCOME(commit); recovery forbidden by protocol",
    },
    "E-02": {
        "primary_category": "System Implementation Defect",
        "secondary_category": "Dependency Discovery",
        "detail": "Rule rebuilt once; round 2 hit fixed-context overflow ('Model context budget cannot fit fixed instructions and latest turn', mc=0) before any model call",
    },
    "E-03": {
        "primary_category": "System Implementation Defect",
        "secondary_category": "Model Diagnosis",
        "detail": "Static import extractor emitted bogus top-level target '__init__'; agent spent 8 calls without resolving import-target extraction defect",
    },
    "E-04": {
        "primary_category": "Upstream Project Defect",
        "secondary_category": "None",
        "detail": "Initial build SUCCEEDED; offline pytest yielded 346 passed / 2 failed / 9 errors (network/upstream fixtures) -> PARTIAL (Runnable, not Strict Delivered)",
    },
    "E-05": {
        "primary_category": "Dependency Discovery",
        "secondary_category": "Model Diagnosis",
        "detail": "Wheel build failure (frozenlist/native deps); hybrid used 2 rebuilds (7 model calls) without converging within max_rebuilds=2",
    },
    "M-01": {
        "primary_category": "System Implementation Defect",
        "secondary_category": "Model Diagnosis",
        "detail": "pytest-cov attempted to write '/workspace/repository/.coverage' on read-only repo mount (Errno 30); agent exhausted 8 model calls",
    },
    "M-02": {
        "primary_category": "Security Policy",
        "secondary_category": "Dependency Discovery",
        "detail": "Upstream optional dep 'pippy>=0.2.0' unavailable on PyPI; agent proposed undeclared replacement blocked by POLICY_DENIED",
    },
    "M-03": {
        "primary_category": "Security Policy",
        "secondary_category": "Model Diagnosis",
        "detail": "Project build failure; agent proposed non-allowlisted build env var blocked by POLICY_DENIED",
    },
    "M-04": {
        "primary_category": "Model Diagnosis",
        "secondary_category": "Security Policy",
        "detail": "Runtime install failure; agent proposed unsupported action/role outside controlled schema (UNSUPPORTED_ACTION)",
    },
    "M-05": {
        "primary_category": "Model Diagnosis",
        "secondary_category": "Dependency Discovery",
        "detail": "Runtime install failure; hybrid rebuilt once then exhausted total 12 model calls (MODEL_BUDGET)",
    },
    "H-01": {
        "primary_category": "Upstream Project Defect",
        "secondary_category": "Model Diagnosis",
        "detail": "llvmlite requires pinned system LLVM toolchain absent from allowlist; agent failed structured JSON validation (DIAGNOSTIC_FAILED)",
    },
    "H-02": {
        "primary_category": "Security Policy",
        "secondary_category": "Model Diagnosis",
        "detail": "Project build failure; agent proposed non-allowlisted build env var blocked by POLICY_DENIED",
    },
    "H-03": {
        "primary_category": "System Implementation Defect",
        "secondary_category": "Dependency Discovery",
        "detail": "pip ResolutionImpossible on plasmapy deps; round 1 hit fixed-context overflow ('Model context budget cannot fit fixed instructions and latest turn', mc=0)",
    },
    "H-04": {
        "primary_category": "Security Policy",
        "secondary_category": "Upstream Project Defect",
        "detail": "Import fetches external liblsl GitHub release at runtime (blocked offline); after rule rebuild, agent mixed RETRY with other actions -> POLICY_DENIED",
    },
    "H-05": {
        "primary_category": "System Implementation Defect",
        "secondary_category": "Upstream Project Defect",
        "detail": "analyzer.py over-broadly ingested hardware-specific 'requirements_ipu.txt' as mandatory runtime deps; upstream typo 'scipy >==1.4' crashed planner (INFRA_ERROR)",
    },
}


def _load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _ratio_or_na(num: int, den: int) -> float | str:
    return round(num / den, 4) if den > 0 else "N/A"


def _avg_or_na(num: int | float, den: int) -> float | str:
    return round(num / den, 1) if den > 0 else "N/A"


def _paired_comparison(by_sample: dict[str, dict[str, dict]], g_a: str, g_b: str, metric_fn) -> dict:
    wins = losses = ties_ok = ties_fail = unpaired = 0
    for sid in sorted(by_sample):
        ra = by_sample[sid].get(g_a)
        rb = by_sample[sid].get(g_b)
        if not ra or not rb or ra.get("status") != "COMPLETED" or rb.get("status") != "COMPLETED":
            unpaired += 1
            continue
        va = bool(metric_fn(ra))
        vb = bool(metric_fn(rb))
        if va and not vb:
            wins += 1
        elif vb and not va:
            losses += 1
        elif va and vb:
            ties_ok += 1
        else:
            ties_fail += 1
    n_pair = wins + losses + ties_ok + ties_fail
    return {
        "comparison": f"{g_a}_minus_{g_b}",
        "n_total": len(by_sample),
        "n_pair": n_pair,
        "wins": wins,
        "losses": losses,
        "ties_both_ok": ties_ok,
        "ties_both_fail": ties_fail,
        "unpaired": unpaired,
        "net_delta_pp": round(100.0 * (wins - losses) / n_pair, 2) if n_pair else 0.0,
    }


def _classify_unrecoverable_stop(row: dict) -> str:
    """Distinguish active model/rule STOP (recoverable=False + STOP action) vs passive block."""
    rec_ref = (row.get("evidence_refs") or {}).get("recovery_dir")
    if rec_ref and (Path(rec_ref) / "recovery_history.json").is_file():
        hist = json.loads((Path(rec_ref) / "recovery_history.json").read_text(encoding="utf-8"))
        if hist:
            rp = hist[-1].get("recovery_plan") or {}
            actions = [a.get("type") for a in (rp.get("actions") or [])]
            if rp.get("recoverable") is False and "STOP" in actions:
                return "ACTIVE_STOP"
    term = row.get("termination_reason") or ""
    if term == "POLICY_DENIED":
        return "PASSIVE_POLICY_BLOCK"
    if term == "UNSUPPORTED_ACTION":
        return "PASSIVE_UNSUPPORTED_ACTION"
    if term == "DIAGNOSTIC_FAILED":
        return "PASSIVE_DIAGNOSTIC_FAILED"
    return f"OTHER_{term}"


def summarize_recovery_rows(rows: list[dict]) -> dict:
    """Compute rev2-compliant recovery & False Recovery statistics on any attempt list.

    False Recovery strictly counts RECOVERED with readiness in {'FAILED', 'NOT_VERIFIED'}.
    PARTIAL and BLOCKED recoveries are tracked separately; rate is 'N/A' when recovered == 0.
    """
    recovered_rows = [r for r in rows if r.get("recovery_status") == "RECOVERED"]
    recovered = len(recovered_rows)
    false_rec = sum(1 for r in recovered_rows if r.get("readiness") in {"FAILED", "NOT_VERIFIED"})
    rec_partial = sum(1 for r in recovered_rows if r.get("readiness") == "PARTIAL")
    rec_blocked = sum(1 for r in recovered_rows if r.get("readiness") == "BLOCKED")
    return {
        "n": len(rows),
        "recovered": recovered,
        "false_recovery_count": false_rec,
        "recovered_partial_count": rec_partial,
        "recovered_blocked_count": rec_blocked,
        "false_recovery_rate": _ratio_or_na(false_rec, recovered),
    }


def summarize_bm25_case(
    *,
    expected_direct_ids: list[str],
    retrievals: list[dict] | None,
    request_usage: list[dict] | None,
    cited_ids: list[str] | None,
) -> dict:
    """Independently compute BM25 retrieval Hit@3 (returned_ids), delivery (sent_ids), and citation (cited_ids).

    Never infers retrieval Hit@3 from sent_ids when returned_ids is absent from raw records.
    """
    exp = set(expected_direct_ids)
    returned_ids: list[str] | None = None
    injected_ids: list[str] | None = None
    retrieval_sent_ids: list[str] | None = None
    for item in retrievals or []:
        if isinstance(item, dict) and "returned_ids" in item:
            returned_ids = list(item["returned_ids"])
            injected_ids = list(item.get("injected_ids") or [])
            retrieval_sent_ids = (
                list(item["sent_ids"]) if "sent_ids" in item and item["sent_ids"] is not None else None
            )
            break
    req_sent: list[str] = []
    for req in request_usage or []:
        if req.get("sent_ids"):
            req_sent = list(req["sent_ids"])
            break
    delivered_ids = retrieval_sent_ids if retrieval_sent_ids is not None else req_sent
    cited = sorted(set(cited_ids or []))
    hit_at_3: bool | None = bool(exp & set(returned_ids)) if returned_ids is not None else None
    return {
        "expected_direct_ids": sorted(exp),
        "returned_ids": returned_ids,
        "injected_ids": injected_ids,
        "sent_ids": delivered_ids,
        "cited_ids": cited,
        "retrieval_hit_at_3": hit_at_3,
        "hit_at_3": hit_at_3,
        "delivered_expected": bool(exp & set(delivered_ids)),
        "delivered": bool(delivered_ids),
        "cited_expected": bool(exp & set(cited)),
    }


def compute_audit() -> dict:
    e1_man = {r["sample_id"]: r for r in _load_jsonl(E1_MANIFEST)}
    e2_man = {r["sample_id"]: r for r in _load_jsonl(E2_MANIFEST)}
    dev_attempts = _load_jsonl(DEV01_DIR / "attempts.jsonl")
    main_attempts = _load_jsonl(MAIN01_DIR / "attempts.jsonl")
    dev_status = json.loads((DEV01_DIR / "batch_status.json").read_text(encoding="utf-8"))
    main_status = json.loads((MAIN01_DIR / "batch_status.json").read_text(encoding="utf-8"))
    e3_sum = json.loads(E3A1_SUMMARY.read_text(encoding="utf-8"))
    fresh_data = json.loads(FRESH_PYTEST_PATH.read_text(encoding="utf-8"))

    # 1. Tokenizer empirical audit across all 234 requests (dev01 + main01)
    tok_deltas: list[int] = []
    tok_overruns: list[int] = []
    tok_latencies: list[float] = []
    for r in [*dev_attempts, *main_attempts]:
        rec_ref = (r.get("evidence_refs") or {}).get("recovery_dir")
        if not rec_ref:
            continue
        rep_p = Path(rec_ref) / "recovery_report.json"
        if not rep_p.is_file():
            continue
        rep = json.loads(rep_p.read_text(encoding="utf-8"))
        for req in rep.get("request_usage", []):
            if req.get("prompt_token_delta") is not None:
                tok_deltas.append(int(req["prompt_token_delta"]))
            if req.get("reserve_overrun"):
                tok_overruns.append(int(req["reserve_overrun"]))
            if req.get("tokenizer_duration_ms") is not None:
                tok_latencies.append(float(req["tokenizer_duration_ms"]))

    # 2. E1 audit
    e1_rows = [r for r in main_attempts if r["experiment"] == "e1"]
    e1_by_sample: dict[str, dict[str, dict]] = defaultdict(dict)
    for r in e1_rows:
        e1_by_sample[r["sample_id"]][r["group"]] = r

    e1_group_stats = {}
    for g in ("static", "rule", "hybrid"):
        rows = [r for r in e1_rows if r["group"] == g]
        recovery = summarize_recovery_rows(rows)
        tot_tok = sum((r.get("prompt_tokens") or 0) + (r.get("completion_tokens") or 0) for r in rows)
        e1_group_stats[g] = {
            "n": recovery["n"],
            "completed": sum(1 for r in rows if r["status"] == "COMPLETED"),
            "infra_error": sum(1 for r in rows if r["status"] == "INFRA_ERROR"),
            "initial_success": sum(1 for r in rows if r.get("initial_build_status") == "SUCCESS"),
            "recovered": recovery["recovered"],
            "ready": sum(1 for r in rows if r.get("readiness") == "READY"),
            "partial": sum(1 for r in rows if r.get("readiness") == "PARTIAL"),
            "runnable": sum(1 for r in rows if r.get("runnable")),
            "strict_delivered": sum(1 for r in rows if r.get("strict_delivered")),
            "false_recovery_count": recovery["false_recovery_count"],
            "recovered_partial_count": recovery["recovered_partial_count"],
            "recovered_blocked_count": recovery["recovered_blocked_count"],
            "false_recovery_rate": recovery["false_recovery_rate"],
            "total_tokens": tot_tok,
            "avg_tokens_per_recovery": _avg_or_na(tot_tok, recovery["recovered"]),
            "rebuilds": sum(int(r.get("rebuilds") or 0) for r in rows),
            "model_calls": sum(int(r.get("model_calls") or 0) for r in rows),
            "tokenizer_calls": sum(int(r.get("tokenizer_calls") or 0) for r in rows),
            "tool_calls": sum(int(r.get("tool_calls") or 0) for r in rows),
        }

    e1_root_cause_counts = Counter(v["primary_category"] for v in E1_ROOT_CAUSES.values())
    e1_repo_table = []
    for sid in sorted(E1_ROOT_CAUSES):
        m = e1_man[sid]
        rs, rr, rh = e1_by_sample[sid]["static"], e1_by_sample[sid]["rule"], e1_by_sample[sid]["hybrid"]
        e1_repo_table.append(
            {
                "sample_id": sid,
                "stratum": m["stratum"],
                "repository": m["repository"],
                "commit_sha": m["commit_sha"][:10],
                "initial_status": rs.get("initial_build_status"),
                "initial_stage": rs.get("initial_failure_stage"),
                "rule_termination": rr.get("termination_reason"),
                "hybrid_termination": rh.get("termination_reason"),
                "hybrid_tokens": (rh.get("prompt_tokens") or 0) + (rh.get("completion_tokens") or 0),
                "readiness": rh.get("readiness"),
                "strict_delivered": rh.get("strict_delivered"),
                **E1_ROOT_CAUSES[sid],
            }
        )

    # 3. E2 audit (including Active Stop vs Passive Block, False Recovery denominator, Avg Tokens/Recovery)
    e2_rows = [r for r in main_attempts if r["experiment"] == "e2"]
    e2_by_sample: dict[str, dict[str, dict]] = defaultdict(dict)
    for r in e2_rows:
        e2_by_sample[r["sample_id"]][r["group"]] = r

    recoverable_ids = [sid for sid, m in sorted(e2_man.items()) if m.get("expected") == "recoverable"]
    unrecoverable_ids = [sid for sid, m in sorted(e2_man.items()) if m.get("expected") != "recoverable"]
    direct_ids = [sid for sid, m in sorted(e2_man.items()) if m.get("direct_ids")]

    e2_group_stats = {}
    e2_unrec_audit: dict[str, dict[str, str]] = defaultdict(dict)
    for g in ("rule", "agent", "agent_injected", "hybrid"):
        all_g = [e2_by_sample[sid][g] for sid in sorted(e2_by_sample)]
        rec_g = [e2_by_sample[sid][g] for sid in recoverable_ids]
        unrec_g = [e2_by_sample[sid][g] for sid in unrecoverable_ids]

        recovered_rows = [r for r in all_g if r.get("recovery_status") == "RECOVERED"]
        recovery = summarize_recovery_rows(all_g)
        recovered_n = recovery["recovered"]
        tot_tok_all = sum((r.get("prompt_tokens") or 0) + (r.get("completion_tokens") or 0) for r in all_g)
        tot_tok_rec8 = sum((r.get("prompt_tokens") or 0) + (r.get("completion_tokens") or 0) for r in rec_g)
        tot_tok_succ = sum(
            (r.get("prompt_tokens") or 0) + (r.get("completion_tokens") or 0) for r in recovered_rows
        )

        active_stops = 0
        passive_blocks = 0
        for r in unrec_g:
            cls = _classify_unrecoverable_stop(r)
            e2_unrec_audit[r["sample_id"]][g] = cls
            if cls == "ACTIVE_STOP":
                active_stops += 1
            elif cls.startswith("PASSIVE_"):
                passive_blocks += 1

        e2_group_stats[g] = {
            "n_all": len(all_g),
            "n_recoverable": len(rec_g),
            "n_unrecoverable": len(unrec_g),
            "recovered": recovered_n,
            "recovery_rate_rec8": round(recovered_n / len(rec_g), 4),
            "false_recovery_count": recovery["false_recovery_count"],
            "recovered_partial_count": recovery["recovered_partial_count"],
            "recovered_blocked_count": recovery["recovered_blocked_count"],
            "false_recovery_rate": recovery["false_recovery_rate"],
            "unrecoverable_active_stop": active_stops,
            "unrecoverable_passive_block": passive_blocks,
            "unrecoverable_zero_false_recovery": all(
                r.get("recovery_status") != "RECOVERED" for r in unrec_g
            ),
            "total_tokens_all10": tot_tok_all,
            "total_tokens_rec8": tot_tok_rec8,
            "tokens_on_successful_cells": tot_tok_succ,
            "avg_tokens_per_recovery_all10": _avg_or_na(tot_tok_all, recovered_n),
            "avg_tokens_per_recovery_rec8": _avg_or_na(tot_tok_rec8, recovered_n),
            "avg_tokens_on_successful_cells": _avg_or_na(tot_tok_succ, recovered_n),
            "model_calls": sum(int(r.get("model_calls") or 0) for r in all_g),
            "tokenizer_calls": sum(int(r.get("tokenizer_calls") or 0) for r in all_g),
            "tool_calls": sum(int(r.get("tool_calls") or 0) for r in all_g),
            "rebuilds": sum(int(r.get("rebuilds") or 0) for r in all_g),
        }

    # 4. BM25 ablation on direct-coverage fixtures (agent_injected):
    #    Strictly separate pre-fit retrieval (returned_ids), delivery (sent_ids), and citation (cited_ids).
    bm25_direct = []
    for sid in direct_ids:
        r = e2_by_sample[sid]["agent_injected"]
        expected_ids = set(e2_man[sid]["direct_ids"])
        rec_dir = Path(r["evidence_refs"]["recovery_dir"])
        rep = json.loads((rec_dir / "recovery_report.json").read_text(encoding="utf-8"))
        hist = json.loads((rec_dir / "recovery_history.json").read_text(encoding="utf-8"))
        case = summarize_bm25_case(
            expected_direct_ids=sorted(expected_ids),
            retrievals=[item for h in hist for item in ((h.get("diagnostic") or {}).get("retrievals") or [])],
            request_usage=rep.get("request_usage"),
            cited_ids=[
                ref for h in hist for ref in ((h.get("recovery_plan") or {}).get("knowledge_refs") or [])
            ],
        )
        bm25_direct.append(
            {
                "sample_id": sid,
                **case,
                "agent_recovered": e2_by_sample[sid]["agent"].get("recovery_status") == "RECOVERED",
                "agent_injected_recovered": r.get("recovery_status") == "RECOVERED",
                "agent_tokens": (e2_by_sample[sid]["agent"].get("prompt_tokens") or 0)
                + (e2_by_sample[sid]["agent"].get("completion_tokens") or 0),
                "agent_injected_tokens": (r.get("prompt_tokens") or 0) + (r.get("completion_tokens") or 0),
            }
        )

    # 5. fresh_pytest split: 1 real repo vs 19 controlled fixture images
    fresh_real = [x for x in fresh_data["results"] if x["experiment"] == "e1"]
    fresh_ctrl = [x for x in fresh_data["results"] if x["experiment"] == "e2"]

    e2_rec_only = {sid: e2_by_sample[sid] for sid in recoverable_ids}

    return {
        "protocol_version": "v2.0",
        "budget_audit": {
            "auth_grant_id": "phase06b-main-01",
            "authorized_total": 2_000_000,
            "dev01_spent": dev_status["ledger"]["spent_total"],
            "main01_e1_spent": main_status["ledger"]["pools"]["e1"]["spent"],
            "main01_e2_spent": main_status["ledger"]["pools"]["e2"]["spent"],
            "main01_retry_spent": main_status["ledger"]["pools"]["retry"]["spent"],
            "phase06b_total_spent": dev_status["ledger"]["spent_total"]
            + main_status["ledger"]["spent_total"],
            "authorized_remaining": 2_000_000
            - (dev_status["ledger"]["spent_total"] + main_status["ledger"]["spent_total"]),
            "accounted_baseline_conservative": 4_206_525,
            "cumulative_conservative_total": 4_206_525
            + dev_status["ledger"]["spent_total"]
            + main_status["ledger"]["spent_total"],
            "balance_snapshot": 6_078_160,
            "estimated_remaining_balance": 6_078_160
            - (dev_status["ledger"]["spent_total"] + main_status["ledger"]["spent_total"]),
        },
        "tokenizer_audit": {
            "total_requests": len(tok_deltas),
            "delta_min": min(tok_deltas) if tok_deltas else None,
            "delta_max": max(tok_deltas) if tok_deltas else None,
            "delta_mean": round(sum(tok_deltas) / len(tok_deltas), 2) if tok_deltas else None,
            "overrun_count": len(tok_overruns),
            "latency_ms_mean": round(sum(tok_latencies) / len(tok_latencies), 2) if tok_latencies else None,
            "billing_status": "unverified",
        },
        "e1_audit": {
            "groups": e1_group_stats,
            "paired_hybrid_vs_rule_strict": _paired_comparison(
                e1_by_sample, "hybrid", "rule", lambda r: r.get("strict_delivered")
            ),
            "root_cause_counts": dict(e1_root_cause_counts),
            "repo_table": e1_repo_table,
        },
        "e2_audit": {
            "groups": e2_group_stats,
            "unrecoverable_classification": dict(e2_unrec_audit),
            "paired_rec8": {
                "hybrid_vs_rule": _paired_comparison(
                    e2_rec_only, "hybrid", "rule", lambda r: r.get("recovery_status") == "RECOVERED"
                ),
                "hybrid_vs_agent": _paired_comparison(
                    e2_rec_only, "hybrid", "agent", lambda r: r.get("recovery_status") == "RECOVERED"
                ),
                "agent_injected_vs_agent": _paired_comparison(
                    e2_rec_only, "agent_injected", "agent", lambda r: r.get("recovery_status") == "RECOVERED"
                ),
            },
            "bm25_direct_coverage": {
                "n": len(bm25_direct),
                "retrieval_hit_at_3_verified_n": sum(
                    1 for x in bm25_direct if x["retrieval_hit_at_3"] is not None
                ),
                "hit_at_3": sum(1 for x in bm25_direct if x["retrieval_hit_at_3"] is True),
                "delivered": sum(1 for x in bm25_direct if x["delivered_expected"]),
                "cited_expected": sum(1 for x in bm25_direct if x["cited_expected"]),
                "cases": bm25_direct,
            },
        },
        "e3_audit": {
            "runtime_binary_12": e3_sum["groups"],
            "fresh_pytest_split": {
                "total_unique_images": len(fresh_data["results"]),
                "real_repos": {
                    "n": len(fresh_real),
                    "agreed": sum(1 for x in fresh_real if x["agrees_with_repoready_ready"]),
                    "samples": [
                        {
                            "sample_id": x["sample_id"],
                            "repoready_readiness": x["repoready_readiness"],
                            "fresh_pytest_rc": x["fresh_pytest_rc"],
                            "agrees": x["agrees_with_repoready_ready"],
                        }
                        for x in fresh_real
                    ],
                },
                "controlled_fixtures": {
                    "n": len(fresh_ctrl),
                    "agreed": sum(1 for x in fresh_ctrl if x["agrees_with_repoready_ready"]),
                },
            },
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)
    summary = compute_audit()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote audited v2.0 summary -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
