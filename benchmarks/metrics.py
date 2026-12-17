"""Read-only version-isolated metrics aggregator for RepoReady-Bench v1.1."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from benchmarks.records import load_config, select_attempts, summarize_budget  # noqa: E402

ROOT = _REPO_ROOT
RUNS_JSONL = ROOT / "benchmarks/results/runs.jsonl"
PROCESSED = ROOT / "benchmarks/results/processed"
DEFAULT_CONFIG = ROOT / "benchmarks/configs/v1.1.json"


def load_runs(path: Path = RUNS_JSONL) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def voluntary_stop(row):
    return row.get("termination_reason") == "UNRECOVERABLE" and not row.get("runnable")


def compute_metrics(
    all_runs: list[dict],
    out_dir: Path = PROCESSED,
    *,
    protocol_version: str | None = "v1.1",
    config_digest_filter: str | None = None,
    split_filter: str | None = "test",
    config_path: Path | None = DEFAULT_CONFIG,
) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    selected = select_attempts(
        all_runs,
        protocol_version=protocol_version,
        config_digest_filter=config_digest_filter,
    )
    extra_hist = 0
    ack_dirs: set[str] = set()
    max_paid = 7_000_000
    if config_path is not None and Path(config_path).is_file():
        cfg, _ = load_config(Path(config_path))
        bcfg = cfg.get("budget", {})
        extra_hist = int(bcfg.get("extra_historical_tokens", 0))
        ack_dirs = set(bcfg.get("acknowledged_unknown_run_dirs", []))
        max_paid = int(bcfg.get("paid_cap_tokens", 7_000_000))
    budget = summarize_budget(
        all_runs,
        max_paid_tokens=max_paid,
        extra_historical_tokens=extra_hist,
        acknowledged_unknown_run_dirs=ack_dirs,
    )

    md: list[str] = [
        f"# RepoReady-Bench Processed Metrics ({protocol_version or 'all'})",
        "",
        f"- **Selected canonical records**: `{len(selected)}` (from `{len(all_runs)}` total raw rows)",
        f"- **Accounted paid tokens (all raw runs)**: `{budget['known_total_tokens']}` "
        f"(unknown usage runs: `{budget['unknown_usage_runs']}`)",
        "",
    ]

    result: dict = {
        "protocol_version": protocol_version,
        "budget": budget,
        "exp2_verifier": [],
        "exp1_summary": [],
        "exp2_natural": {},
    }

    # --- Experiment 2: Verifier Reliability (runtime vs guard separated) ---
    exp2 = [r for r in selected if r.get("experiment") == "exp2_verifier"]
    if exp2:
        by_gk = defaultdict(list)
        for r in exp2:
            kind = r.get("case_kind", "runtime")
            by_gk[(r["group"], kind)].append(r)

        md.extend(
            [
                "## Experiment 2: Independent Verifier Reliability",
                "",
                "| Group | Kind | N | TP | FP (False READY) | TN | FN | Bin Acc | Multi | Med (s) |",
                "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        exp2_rows = []
        for grp in ("baseline", "verifier"):
            for kind in ("runtime", "guard"):
                items = by_gk.get((grp, kind), [])
                if not items:
                    continue
                n = len(items)
                tp = sum(1 for x in items if x.get("expected_ready") and x.get("predicted_ready"))
                fp = sum(1 for x in items if (not x.get("expected_ready")) and x.get("predicted_ready"))
                tn = sum(1 for x in items if (not x.get("expected_ready")) and (not x.get("predicted_ready")))
                fn = sum(1 for x in items if x.get("expected_ready") and (not x.get("predicted_ready")))
                acc = round((tp + tn) / n, 4)
                multi = sum(1 for x in items if x.get("multi_state_match"))
                med_t = round(statistics.median(float(x.get("duration_s", 0.0)) for x in items), 3)
                row = {
                    "group": grp,
                    "case_kind": kind,
                    "n": n,
                    "tp": tp,
                    "fp_false_ready": fp,
                    "tn": tn,
                    "fn_false_block": fn,
                    "binary_accuracy": acc,
                    "multi_state_match": f"{multi}/{n}",
                    "median_duration_s": med_t,
                }
                exp2_rows.append(row)
                md.append(
                    f"| `{grp}` | `{kind}` | {n} | {tp} | {fp} | {tn} | {fn} | "
                    f"{acc:.1%} | {multi}/{n} | {med_t:.3f} |"
                )
        result["exp2_verifier"] = exp2_rows
        if exp2_rows:
            write_csv(out_dir / "exp2_verifier.csv", list(exp2_rows[0].keys()), exp2_rows)
        md.append("")

    # --- Experiment 1: Build & Recovery ---
    exp1_raw = [r for r in selected if str(r.get("experiment", "")).startswith("exp1_")]
    if split_filter is not None:
        exp1_raw = [r for r in exp1_raw if r.get("split", "test") == split_filter]
    # Keep the latest canonical record per (experiment, sample_id, group, model, repeat)
    # when an infrastructure fix produced a newer code_version/config_digest.
    latest_exp1: dict[tuple, dict] = {}
    for r in exp1_raw:
        k = (r["experiment"], r["sample_id"], r["group"], r.get("model"), r.get("repeat", 1))
        prev = latest_exp1.get(k)
        if prev is None or str(r.get("timestamp", "")) >= str(prev.get("timestamp", "")):
            latest_exp1[k] = r
    exp1 = sorted(
        latest_exp1.values(),
        key=lambda x: (x["experiment"], x["sample_id"], x["group"], int(x.get("repeat", 1))),
    )
    if exp1:
        by_eg = defaultdict(list)
        for r in exp1:
            by_eg[(r["experiment"], r["group"])].append(r)

        md.extend(
            [
                "## Experiment 1: Environment Build & Recovery",
                "",
                "| Exp | Group | N | Infra | Init | R | P | Run | RecOK | FRec | Stop | Med(s) | Tok |",
                "|---|---|---:|---:|---:|---:|---:|---|---|---:|---|---:|---:|",
            ]
        )
        summary_rows = []
        for (exp_name, grp), items in sorted(by_eg.items()):
            n = len(items)
            infra_failed = sum(1 for x in items if x.get("status") != "COMPLETED")
            valid = [x for x in items if x.get("status") == "COMPLETED"]
            init_ok = sum(1 for x in valid if x.get("initial_build_status") == "SUCCESS")
            ready = sum(1 for x in valid if x.get("readiness") == "READY")
            partial = sum(1 for x in valid if x.get("readiness") == "PARTIAL")
            runnable = ready + partial
            failed_init_rec = [
                x for x in valid if x.get("initial_build_status") != "SUCCESS" and x.get("expected") != "stop"
            ]
            rec_ok = sum(1 for x in failed_init_rec if x.get("runnable"))
            false_rec = sum(1 for x in valid if x.get("false_recovery"))
            stop_cases = [x for x in valid if x.get("expected") == "stop"]
            correct_stop = sum(1 for x in stop_cases if voluntary_stop(x))
            rec_times = [
                float(
                    x.get(
                        "recovery_duration_s",
                        (x.get("stage_durations_s") or {}).get("recovery", x.get("duration_s", 0.0)),
                    )
                )
                for x in valid
            ]
            med_rec_t = round(statistics.median(rec_times), 2) if rec_times else 0.0
            tok_sum = sum(
                int(x.get("prompt_tokens") or 0) + int(x.get("completion_tokens") or 0) for x in valid
            )
            row = {
                "experiment": exp_name,
                "group": grp,
                "n": n,
                "infra_failed": infra_failed,
                "initial_build_ok": init_ok,
                "ready": ready,
                "partial": partial,
                "runnable": runnable,
                "recovery_ok": rec_ok,
                "failed_init_recoverable": len(failed_init_rec),
                "false_recovery": false_rec,
                "correct_stop": correct_stop,
                "stop_total": len(stop_cases),
                "median_recovery_s": med_rec_t,
                "total_tokens": tok_sum,
            }
            summary_rows.append(row)
            stop_str = f"{correct_stop}/{len(stop_cases)}" if stop_cases else "-"
            md.append(
                f"| `{exp_name}` | `{grp}` | {n} | {infra_failed} | {init_ok}/{n} | {ready} | {partial} | "
                f"{runnable}/{n} | {rec_ok}/{len(failed_init_rec)} | {false_rec} | {stop_str} | "
                f"{med_rec_t:.1f} | {tok_sum} |"
            )
        result["exp1_summary"] = summary_rows
        if summary_rows:
            write_csv(out_dir / "exp1_summary.csv", list(summary_rows[0].keys()), summary_rows)

        matrix_rows = [
            {
                "experiment": r["experiment"],
                "sample_id": r["sample_id"],
                "repository": r.get("repository", ""),
                "group": r["group"],
                "model": r.get("model"),
                "repeat": r.get("repeat", 1),
                "attempt": r.get("attempt", 1),
                "status": r.get("status"),
                "error_class": r.get("error_class"),
                "initial_build_status": r.get("initial_build_status"),
                "initial_failure_stage": r.get("initial_failure_stage"),
                "recovery_status": r.get("recovery_status"),
                "readiness": r.get("readiness"),
                "rebuilds": r.get("rebuilds"),
                "termination_reason": r.get("termination_reason"),
                "recovery_duration_s": r.get("recovery_duration_s"),
                "prompt_tokens": r.get("prompt_tokens"),
                "completion_tokens": r.get("completion_tokens"),
            }
            for r in exp1
        ]
        write_csv(out_dir / "exp1_matrix.csv", list(matrix_rows[0].keys()), matrix_rows)
        md.append("")

        # Natural Part of Experiment 2 (deduplicated by commit_sha + image_id + verification_config_hash)
        succeeded_runs = [
            r
            for r in exp1
            if r.get("status") == "COMPLETED"
            and (r.get("initial_build_status") == "SUCCESS" or r.get("recovery_status") == "RECOVERED")
        ]
        unique_cands: dict[tuple, dict] = {}
        for r in succeeded_runs:
            ckey = (r.get("commit_sha"), r.get("image_id"), r.get("verification_config_hash"))
            unique_cands.setdefault(ckey, r)
        unique_non_ready = sum(1 for r in unique_cands.values() if r.get("readiness") != "READY")
        strict_false_ready = sum(
            1
            for r in unique_cands.values()
            if r.get("readiness") != "READY" and r.get("baseline_pytest_exit") == 0
        )
        evidence_n = sum(r.get("baseline_pytest_exit") is not None for r in unique_cands.values())
        if not evidence_n:
            strict_false_ready = None
        result["exp2_natural"] = {
            "baseline_evidence_n": evidence_n,
            "fixture_candidates": sum(r["experiment"] == "exp1_fixtures" for r in unique_cands.values()),
            "total_runs_succeeded": len(succeeded_runs),
            "unique_candidates": len(unique_cands),
            "unique_non_ready": unique_non_ready,
            "strict_false_ready_with_baseline_zero": strict_false_ready,
        }
        md.extend(
            [
                "## Experiment 2 (All candidates including fixtures, deduplicated)",
                "",
                f"- Build/recovery-succeeded runs: **{len(succeeded_runs)}**",
                f"- Unique candidate environments: **{len(unique_cands)}**",
                f"- Fixture candidates: {result['exp2_natural']['fixture_candidates']}",
                f"- Downgraded or rejected by Independent Verifier (non-READY): **{unique_non_ready}**",
                f"- Strict False READY **{strict_false_ready if strict_false_ready is not None else 'N/A'}**",
                "",
            ]
        )

    summary_md = "\n".join(md).rstrip() + "\n"
    (out_dir / "summary.md").write_text(summary_md, encoding="utf-8")
    result["summary_md"] = summary_md
    return result


def compute_v2_metrics(
    batch_dir: Path,
    out_dir: Path,
    *,
    e1_manifest: Path = ROOT / "benchmarks/datasets/v2.0/e1/manifest.jsonl",
    e2_manifest: Path = ROOT / "benchmarks/datasets/v2.0/e2/manifest.jsonl",
    e3_summary_path: Path = ROOT / "benchmarks/results/processed/v2.0/e3a1/summary.json",
) -> dict:
    """Read-only deterministic aggregator for a v2.0 batch (zero Docker/LLM calls)."""
    batch_dir = Path(batch_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    attempts = load_runs(batch_dir / "attempts.jsonl")
    freeze = (
        json.loads((batch_dir / "freeze.json").read_text(encoding="utf-8"))
        if (batch_dir / "freeze.json").is_file()
        else {}
    )
    selected = select_attempts(attempts, protocol_version="v2.0")
    by_key = {(r.get("experiment"), r.get("sample_id"), r.get("group")): r for r in selected}

    # --- Coverage & E1 left-join from frozen manifest ---
    e1_samples = sorted(load_runs(e1_manifest), key=lambda r: int(r["execution_order"]))
    e1_rows = []
    for sample in e1_samples:
        sid = sample["sample_id"]
        for grp in ("static", "rule", "hybrid"):
            rec = by_key.get(("e1", sid, grp))
            e1_rows.append(
                {
                    "execution_order": int(sample["execution_order"]),
                    "stratum": sample["stratum"],
                    "sample_id": sid,
                    "repository": sample["repository"],
                    "commit_sha": sample["commit_sha"],
                    "group": grp,
                    "status": rec.get("status") if rec else "NOT_RUN",
                    "initial_build_status": rec.get("initial_build_status") if rec else None,
                    "recovery_status": rec.get("recovery_status") if rec else None,
                    "termination_reason": rec.get("termination_reason") if rec else None,
                    "readiness": rec.get("readiness") if rec else "NOT_VERIFIED",
                    "delivery_status": rec.get("delivery_status") if rec else "NOT_DELIVERED",
                    "workspace_validated": bool(rec.get("workspace_validated")) if rec else False,
                    "strict_delivered": bool(rec.get("strict_delivered")) if rec else False,
                    "runnable": bool(rec.get("runnable")) if rec else False,
                    "model_calls": int(rec.get("model_calls") or 0) if rec else 0,
                    "prompt_tokens": rec.get("prompt_tokens") if rec else 0,
                    "completion_tokens": rec.get("completion_tokens") if rec else 0,
                }
            )
    if e1_rows:
        write_csv(out_dir / "e1_matrix.csv", list(e1_rows[0].keys()), e1_rows)

    # E1 by stratum & total
    e1_strat_rows = []
    for strat in ("Easy", "Medium", "Hard", "ALL"):
        for grp in ("static", "rule", "hybrid"):
            sub = [r for r in e1_rows if r["group"] == grp and (strat == "ALL" or r["stratum"] == strat)]
            n = len(sub)
            strict_n = sum(1 for r in sub if r["strict_delivered"])
            ready_n = sum(1 for r in sub if r["readiness"] == "READY")
            partial_n = sum(1 for r in sub if r["readiness"] == "PARTIAL")
            infra_n = sum(1 for r in sub if r["status"] == "INFRA_ERROR")
            not_run_n = sum(1 for r in sub if r["status"] in {"NOT_RUN", "NOT_RUN_BUDGET", "PAID_DISABLED"})
            e1_strat_rows.append(
                {
                    "stratum": strat,
                    "group": grp,
                    "n": n,
                    "strict_delivered": strict_n,
                    "ready": ready_n,
                    "partial": partial_n,
                    "runnable": ready_n + partial_n,
                    "infra_error": infra_n,
                    "not_run": not_run_n,
                }
            )
    if e1_strat_rows:
        write_csv(out_dir / "e1_by_stratum.csv", list(e1_strat_rows[0].keys()), e1_strat_rows)

    # E1 paired deltas (hybrid vs rule, with missing-cell bounds [(D-R)/N, (D+U-R)/N])
    n_e1 = len(e1_samples)
    w_cnt = l_cnt = both_ok = both_fail = unpaired = 0
    d_known = r_known = d_unknown = r_unknown = 0
    for sample in e1_samples:
        sid = sample["sample_id"]
        r_rec = by_key.get(("e1", sid, "rule"))
        h_rec = by_key.get(("e1", sid, "hybrid"))
        r_valid = r_rec is not None and r_rec.get("status") == "COMPLETED"
        h_valid = h_rec is not None and h_rec.get("status") == "COMPLETED"
        if r_valid:
            r_known += int(bool(r_rec.get("strict_delivered")))
        else:
            r_unknown += 1
        if h_valid:
            d_known += int(bool(h_rec.get("strict_delivered")))
        else:
            d_unknown += 1
        if r_valid and h_valid:
            rs, hs = bool(r_rec.get("strict_delivered")), bool(h_rec.get("strict_delivered"))
            if hs and not rs:
                w_cnt += 1
            elif rs and not hs:
                l_cnt += 1
            elif hs and rs:
                both_ok += 1
            else:
                both_fail += 1
        else:
            unpaired += 1

    n_pair = w_cnt + l_cnt + both_ok + both_fail
    lo_bound = round((d_known - (r_known + r_unknown)) / n_e1, 4) if n_e1 else 0.0
    hi_bound = round(((d_known + d_unknown) - r_known) / n_e1, 4) if n_e1 else 0.0
    paired_rows = [
        {
            "comparison": "e1_hybrid_minus_rule_strict_delivered",
            "n_total": n_e1,
            "n_pair": n_pair,
            "wins": w_cnt,
            "losses": l_cnt,
            "both_ok": both_ok,
            "both_fail": both_fail,
            "unpaired": unpaired,
            "paired_delta": round((w_cnt - l_cnt) / n_pair, 4) if n_pair else None,
            "missing_bound_low": lo_bound,
            "missing_bound_high": hi_bound,
        }
    ]
    write_csv(out_dir / "paired_deltas.csv", list(paired_rows[0].keys()), paired_rows)

    # --- E2 left-join from frozen manifest (with direct knowledge coverage stratum) ---
    e2_samples = load_runs(e2_manifest)
    e2_rows = []
    for sample in e2_samples:
        sid = sample["sample_id"]
        direct_ids = list(sample.get("direct_ids") or [])
        tier = (
            "stop"
            if sample.get("expected") == "stop"
            else ("direct_covered" if direct_ids else "uncovered_recoverable")
        )
        for grp in ("rule", "agent", "agent_injected", "hybrid"):
            rec = by_key.get(("e2", sid, grp))
            e2_rows.append(
                {
                    "sample_id": sid,
                    "category": sample.get("category", ""),
                    "expected": sample.get("expected", ""),
                    "knowledge_tier": tier,
                    "direct_ids": ",".join(direct_ids),
                    "group": grp,
                    "status": rec.get("status") if rec else "NOT_RUN",
                    "recovery_status": rec.get("recovery_status") if rec else None,
                    "termination_reason": rec.get("termination_reason") if rec else None,
                    "readiness": rec.get("readiness") if rec else "NOT_VERIFIED",
                    "runnable": bool(rec.get("runnable")) if rec else False,
                    "voluntary_stop": voluntary_stop(rec) if rec else False,
                    "model_calls": int(rec.get("model_calls") or 0) if rec else 0,
                    "prompt_tokens": rec.get("prompt_tokens") if rec else 0,
                    "completion_tokens": rec.get("completion_tokens") if rec else 0,
                }
            )
    if e2_rows:
        write_csv(out_dir / "e2_matrix.csv", list(e2_rows[0].keys()), e2_rows)

    # --- Dev batch records (if present in attempts.jsonl) ---
    dev_recs = sorted(
        [r for r in selected if r.get("experiment") == "dev_pilot" or r.get("split") == "dev"],
        key=lambda r: (str(r.get("sample_id", "")), str(r.get("group", ""))),
    )
    dev_rows = [
        {
            "experiment": r.get("experiment"),
            "sample_id": r.get("sample_id"),
            "repository": r.get("repository", ""),
            "group": r.get("group"),
            "status": r.get("status"),
            "initial_build_status": r.get("initial_build_status"),
            "recovery_status": r.get("recovery_status"),
            "rebuilds": int(r.get("rebuilds") or 0),
            "termination_reason": r.get("termination_reason"),
            "readiness": r.get("readiness"),
            "delivery_status": r.get("delivery_status"),
            "workspace_validated": bool(r.get("workspace_validated")),
            "strict_delivered": bool(r.get("strict_delivered")),
            "runnable": bool(r.get("runnable")),
            "shared_result_ref": r.get("shared_result_ref") or "",
            "initial_artifact_id": r.get("initial_artifact_id") or "",
        }
        for r in dev_recs
    ]
    if dev_rows:
        write_csv(out_dir / "dev_matrix.csv", list(dev_rows[0].keys()), dev_rows)

    # Coverage & Budget JSON
    coverage_rows = [
        {
            "experiment": "e1",
            "expected_cells": len(e1_rows),
            "completed": sum(1 for r in e1_rows if r["status"] == "COMPLETED"),
            "infra_error": sum(1 for r in e1_rows if r["status"] == "INFRA_ERROR"),
            "not_run": sum(
                1 for r in e1_rows if r["status"] in {"NOT_RUN", "NOT_RUN_BUDGET", "PAID_DISABLED"}
            ),
        },
        {
            "experiment": "e2",
            "expected_cells": len(e2_rows),
            "completed": sum(1 for r in e2_rows if r["status"] == "COMPLETED"),
            "infra_error": sum(1 for r in e2_rows if r["status"] == "INFRA_ERROR"),
            "not_run": sum(
                1 for r in e2_rows if r["status"] in {"NOT_RUN", "NOT_RUN_BUDGET", "PAID_DISABLED"}
            ),
        },
    ]
    if dev_rows:
        coverage_rows.append(
            {
                "experiment": "dev_pilot",
                "expected_cells": len(dev_rows),
                "completed": sum(1 for r in dev_rows if r["status"] == "COMPLETED"),
                "infra_error": sum(1 for r in dev_rows if r["status"] == "INFRA_ERROR"),
                "not_run": sum(
                    1 for r in dev_rows if r["status"] in {"NOT_RUN", "NOT_RUN_BUDGET", "PAID_DISABLED"}
                ),
            }
        )
    write_csv(out_dir / "coverage.csv", list(coverage_rows[0].keys()), coverage_rows)

    req_events = load_runs(batch_dir / "requests.jsonl")
    budget_payload = {
        "protocol_version": "v2.0",
        "batch": batch_dir.name,
        "freeze_global_cap": freeze.get("global_cap", 0),
        "freeze_pool_caps": freeze.get("pool_caps", {}),
        "request_ledger_events": len(req_events),
        "physical_attempts": len(attempts),
        "canonical_cells": len(selected),
        "e3a1_ref": (
            json.loads(e3_summary_path.read_text(encoding="utf-8")) if e3_summary_path.is_file() else None
        ),
    }
    (out_dir / "budget.json").write_text(
        json.dumps(budget_payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    md = [
        f"# RepoReady-Bench v2.0 Batch Summary (`{batch_dir.name}`)",
        "",
        f"- **Code Version**: `{freeze.get('code_version', 'unfrozen')}`",
        f"- **Config SHA-256**: `{freeze.get('config_sha256', 'unknown')}`",
        f"- **Physical Attempts**: `{len(attempts)}` | **Canonical Cells**: `{len(selected)}`",
        f"- **E1 Paired (`hybrid - rule`)**: `W={w_cnt}, L={l_cnt}, n_pair={n_pair}/{n_e1}`, "
        f"missing-cell bound `[{lo_bound:.4f}, {hi_bound:.4f}]`",
        "",
    ]
    summary_md = "\n".join(md)
    (out_dir / "summary.md").write_text(summary_md, encoding="utf-8")
    return {
        "e1_by_stratum": e1_strat_rows,
        "paired_deltas": paired_rows,
        "coverage": coverage_rows,
        "budget": budget_payload,
        "summary_md": summary_md,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--protocol", default="v1.1", help="Protocol version filter ('v1.1', 'v2.0', or 'all')"
    )
    parser.add_argument("--batch", default=None, help="v2.0 batch ID under benchmarks/results/raw/v2.0/")
    parser.add_argument("--output", "--out", dest="output", type=Path, default=None)
    args = parser.parse_args()
    if args.protocol == "v2.0":
        if not args.batch:
            parser.error("--batch is required when --protocol v2.0")
        out_dir = args.output or (PROCESSED / "v2.0" / args.batch)
        res = compute_v2_metrics(ROOT / "benchmarks/results/raw/v2.0" / args.batch, out_dir)
        print(res["summary_md"])
        return
    pv = None if args.protocol == "all" else args.protocol
    res = compute_metrics(load_runs(), args.output or PROCESSED, protocol_version=pv)
    print(res["summary_md"])


if __name__ == "__main__":
    main()
