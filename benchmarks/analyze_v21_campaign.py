"""Reproducible offline analyzer for RepoReady v2.1 E1 retest + Downstream Coding Agent campaign.

Reads strictly from:
  - benchmarks/results/raw/v2.0/main01/attempts.jsonl (historical v2.0 E1 baseline, read-only)
  - benchmarks/results/raw/v2.1/e1_v21_retest_20261214/attempts.jsonl (v2.1 E1 retest)
  - benchmarks/results/raw/v2.1/downstream_*/results.jsonl (pilot, formal main, repeats, ablation)
  - benchmarks/results/raw/v2.1/downstream_ledger.jsonl & e1_v21_retest_20261214/requests.jsonl

Writes structured JSON/CSV summaries to benchmarks/results/processed/v2.1/.
"""

from __future__ import annotations

import csv
import json
import math
import statistics
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
RAW_V20 = REPO_ROOT / "benchmarks" / "results" / "raw" / "v2.0" / "main01"
RAW_V21 = REPO_ROOT / "benchmarks" / "results" / "raw" / "v2.1"
OUT_DIR = REPO_ROOT / "benchmarks" / "results" / "processed" / "v2.1"


def _read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _dedup_e1(records: list[dict]) -> dict[tuple[str, str], dict]:
    """Latest attempt per (sample_id, group) for E1."""
    out: dict[tuple[str, str], dict] = {}
    for r in records:
        if r.get("experiment") != "e1":
            continue
        out[(r["sample_id"], r["group"])] = r
    return out


def _safe_mean(vals: list[float | int]) -> float | None:
    return round(statistics.mean(vals), 2) if vals else None


def _safe_median(vals: list[float | int]) -> float | None:
    return round(statistics.median(vals), 2) if vals else None


def elapsed(row):
    if not row.get("started_at") or not row.get("timestamp"):
        return None
    duration = (
        datetime.fromisoformat(row["timestamp"]) - datetime.fromisoformat(row["started_at"])
    ).total_seconds()
    if duration < 0:
        raise ValueError("Negative attempt duration")
    return round(duration, 6)


def paired_p(wins, losses):
    n = wins + losses
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(wins, losses) + 1)) / 2**n)


def analyze_e1() -> dict:
    v20 = _dedup_e1(_read_jsonl(RAW_V20 / "attempts.jsonl"))
    v21_dir = RAW_V21 / "e1_v21_retest_20261214"
    v21 = _dedup_e1(_read_jsonl(v21_dir / "attempts.jsonl"))

    manifest = {
        r["sample_id"]: r for r in _read_jsonl(REPO_ROOT / "benchmarks/datasets/v2.0/e1/manifest.jsonl")
    }
    samples = sorted(manifest)
    expected = {(s, g) for s in samples for g in ("static", "rule", "hybrid")}
    for records in (v20, v21):
        if len(samples) != 15 or set(records) != expected:
            raise ValueError("Incomplete E1 cohort")
        for (sid, _), row in records.items():
            if row["commit_sha"] != manifest[sid]["commit_sha"]:
                raise ValueError(f"Commit mismatch {sid}")
    groups = ["static", "rule", "hybrid"]

    summary: dict = {
        "samples": len(samples),
        "v20_cells": len(v20),
        "v21_cells": len(v21),
        "by_group": {},
        "paired_rows": [],
    }

    for g in groups:
        g20 = [v20[(s, g)] for s in samples if (s, g) in v20]
        g21 = [v21[(s, g)] for s in samples if (s, g) in v21]

        def _agg(rows: list[dict]) -> dict:
            n = len(rows)
            strict = sum(1 for r in rows if r.get("strict_delivered"))
            ready = sum(1 for r in rows if r.get("readiness") == "READY")
            runnable = sum(1 for r in rows if r.get("readiness") in {"READY", "PARTIAL"})
            init_ok = sum(1 for r in rows if r.get("initial_build_status") == "SUCCESS")
            rec_ok = sum(1 for r in rows if r.get("recovery_status") == "RECOVERED")
            infra = sum(1 for r in rows if r.get("status") == "INFRA_ERROR")
            toks = [int(r.get("prompt_tokens") or 0) + int(r.get("completion_tokens") or 0) for r in rows]
            durs = [d for r in rows if (d := elapsed(r)) is not None]
            mcalls = [int(r.get("model_calls") or 0) for r in rows]
            rbs = [int(r.get("rebuilds") or 0) for r in rows]
            terms = Counter(str(r.get("termination_reason") or r.get("status")) for r in rows)
            return {
                "n": n,
                "strict_delivered": strict,
                "strict_rate_pct": round(100.0 * strict / n, 2) if n else 0.0,
                "ready": ready,
                "runnable": runnable,
                "runnable_rate_pct": round(100.0 * runnable / n, 2) if n else 0.0,
                "initial_build_success": init_ok,
                "recovered": rec_ok,
                "infra_error": infra,
                "total_tokens": sum(toks),
                "mean_tokens": _safe_mean(toks),
                "total_model_calls": sum(mcalls),
                "total_rebuilds": sum(rbs),
                "duration_n": len(durs),
                "mean_duration_s": _safe_mean(durs),
                "median_duration_s": _safe_median(durs),
                "termination_counts": dict(terms),
            }

        summary["by_group"][g] = {"v20": _agg(g20), "v21": _agg(g21)}

    for s in samples:
        for g in groups:
            r20 = v20.get((s, g), {})
            r21 = v21.get((s, g), {})
            if not r20 and not r21:
                continue
            s20 = bool(r20.get("strict_delivered"))
            s21 = bool(r21.get("strict_delivered"))
            rdy20 = r20.get("readiness")
            rdy21 = r21.get("readiness")
            if not s20 and s21:
                delta_cls = "GAIN_STRICT"
            elif s20 and not s21:
                delta_cls = "REGRESSION_STRICT"
            elif rdy20 not in {"READY", "PARTIAL"} and rdy21 in {"READY", "PARTIAL"}:
                delta_cls = "GAIN_RUNNABLE"
            elif rdy20 in {"READY", "PARTIAL"} and rdy21 not in {"READY", "PARTIAL"}:
                delta_cls = "REGRESSION_RUNNABLE"
            elif s20 and s21:
                delta_cls = "MAINTAINED_STRICT"
            elif rdy21 in {"READY", "PARTIAL"}:
                delta_cls = "MAINTAINED_RUNNABLE"
            else:
                delta_cls = "PERSISTENT_FAIL"

            summary["paired_rows"].append(
                {
                    "sample_id": s,
                    "repository": manifest[s]["repository"],
                    "commit_sha": manifest[s]["commit_sha"],
                    "group": g,
                    "v20_init": r20.get("initial_build_status"),
                    "v21_init": r21.get("initial_build_status"),
                    "v20_readiness": rdy20,
                    "v21_readiness": rdy21,
                    "v20_strict": s20,
                    "v21_strict": s21,
                    "v20_term": r20.get("termination_reason"),
                    "v21_term": r21.get("termination_reason"),
                    "v20_tokens": int(r20.get("prompt_tokens") or 0) + int(r20.get("completion_tokens") or 0),
                    "v21_tokens": int(r21.get("prompt_tokens") or 0) + int(r21.get("completion_tokens") or 0),
                    "v20_dur_s": elapsed(r20),
                    "v21_dur_s": elapsed(r21),
                    "delta_class": delta_cls,
                }
            )

    # E1 settled spend from requests.jsonl
    reqs = _read_jsonl(v21_dir / "requests.jsonl")
    settled_sum = 0
    for r in reqs:
        if isinstance(r.get("requests"), list):
            for item in r["requests"]:
                settled_sum += int(item.get("actual_prompt_tokens") or item.get("prompt_tokens") or 0)
                settled_sum += int(item.get("actual_completion_tokens") or item.get("completion_tokens") or 0)
    if settled_sum != sum(g["v21"]["total_tokens"] for g in summary["by_group"].values()):
        raise ValueError("E1 ledger mismatch")
    summary["model_cells"] = sum(bool(row["model_calls"]) for row in v21.values())
    summary["v21_settled_tokens"] = settled_sum
    return summary


def _agg_downstream_records(records: list[dict]) -> dict:
    by_group: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        by_group[r["group"]].append(r)

    group_stats = {}
    for g, rows in sorted(by_group.items()):
        n = len(rows)
        hid = sum(1 for r in rows if r.get("hidden_passed"))
        reg = sum(1 for r in rows if r.get("regression_passed"))
        res = sum(1 for r in rows if r.get("resolved"))
        toks = [int(r["total_tokens"]) for r in rows if r.get("total_tokens") is not None]
        e2e_toks = [int(r["e2e_total_tokens"]) for r in rows if r.get("e2e_total_tokens") is not None]
        durs = [float(r["duration_s"]) for r in rows if r.get("duration_s") is not None]
        e2e_durs = [float(r["e2e_duration_s"]) for r in rows if r.get("e2e_duration_s") is not None]
        mcalls = [int(r["model_calls"]) for r in rows]
        tcalls = [int(r["tool_calls"]) for r in rows]
        env_setups = [int(r.get("env_setup_calls") or 0) for r in rows]
        env_errs = [int(r.get("env_error_count") or 0) for r in rows]
        inv_cmds = [int(r.get("invalid_cmd_count") or 0) for r in rows]
        first_tests = [
            int(r["steps_to_first_test_run"]) for r in rows if r.get("steps_to_first_test_run") is not None
        ]
        first_test_times = [
            float(r["time_to_first_test_run_s"])
            for r in rows
            if r.get("time_to_first_test_run_s") is not None
        ]
        timeouts = sum(1 for r in rows if r.get("budget_hit") == "TIMEOUT")
        empty_patches = sum(1 for r in rows if not r.get("patch_nonempty"))

        # Amortized upstream prep cost per unique repo (if 3 tasks reuse same workspace, amortize /3)
        repos_seen = {}
        for r in rows:
            repos_seen[r["repo_key"]] = float(r.get("upstream_prep_duration_s") or 0.0)
        amort_dur_per_task = (sum(repos_seen.values()) / n) if (n and g != "raw") else 0.0

        group_stats[g] = {
            "n": n,
            "hidden_passed": hid,
            "hidden_pass_rate_pct": round(100.0 * hid / n, 2) if n else 0.0,
            "regression_passed": reg,
            "resolved": res,
            "resolution_rate_pct": round(100.0 * res / n, 2) if n else 0.0,
            "total_tokens": sum(toks),
            "mean_tokens": _safe_mean(toks),
            "median_tokens": _safe_median(toks),
            "mean_e2e_tokens": _safe_mean(e2e_toks),
            "mean_duration_s": _safe_mean(durs),
            "median_duration_s": _safe_median(durs),
            "mean_e2e_duration_s": _safe_mean(e2e_durs),
            "mean_amortized_e2e_duration_s": round(
                (statistics.mean(durs) if durs else 0.0) + amort_dur_per_task, 2
            ),
            "mean_model_calls": _safe_mean(mcalls),
            "mean_tool_calls": _safe_mean(tcalls),
            "total_env_setup_calls": sum(env_setups),
            "mean_env_setup_calls": _safe_mean(env_setups),
            "total_env_errors": sum(env_errs),
            "runs_with_env_errors": sum(x > 0 for x in env_errs),
            "mean_env_errors": _safe_mean(env_errs),
            "total_invalid_cmds": sum(inv_cmds),
            "first_test_reached_n": len(first_tests),
            "mean_steps_to_first_test": _safe_mean(first_tests),
            "mean_time_to_first_test_s": _safe_mean(first_test_times),
            "timeouts": timeouts,
            "empty_patches": empty_patches,
        }

    # Paired win/loss/tie for key pairs
    pairs = {}
    by_task_rep: dict[tuple[str, int], dict[str, dict]] = defaultdict(dict)
    for r in records:
        by_task_rep[(r["task_id"], int(r["repeat"]))][r["group"]] = r

    for a, b in [
        ("repoready_workspace", "raw"),
        ("env_ready", "raw"),
        ("repoready_workspace", "env_ready"),
        ("context_only", "raw"),
        ("repoready_workspace", "context_only"),
    ]:
        w = losses = t = 0
        for _, gmap in sorted(by_task_rep.items()):
            if a in gmap and b in gmap:
                ra = bool(gmap[a]["resolved"])
                rb = bool(gmap[b]["resolved"])
                if ra and not rb:
                    w += 1
                elif rb and not ra:
                    losses += 1
                else:
                    t += 1
        if w + losses + t > 0:
            pairs[f"{a}_vs_{b}"] = {
                "win": w,
                "loss": losses,
                "exact_p": paired_p(w, losses),
                "tie": t,
                "n_pairs": w + losses + t,
            }

    return {"group_stats": group_stats, "paired_wlt": pairs}


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    e1_summary = analyze_e1()
    (OUT_DIR / "e1_v21_summary.json").write_text(json.dumps(e1_summary, indent=2) + "\n", encoding="utf-8")

    # Export E1 paired CSV
    if e1_summary["paired_rows"]:
        with (OUT_DIR / "e1_v20_vs_v21_paired.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f, lineterminator="\n", fieldnames=list(e1_summary["paired_rows"][0].keys())
            )
            writer.writeheader()
            writer.writerows(e1_summary["paired_rows"])

    # Downstream batches
    ds_batches = {}
    all_ds_records = []
    costs = {}
    for label, n in {"pilot": 9, "main": 36, "ablation_ctx": 6, "repeats": 9}.items():
        res_file = RAW_V21 / f"downstream_{label}_20261214/results.jsonl"
        bname = res_file.parent.name
        recs = _read_jsonl(res_file)
        if len(recs) != n or len({(r["task_id"], r["group"], r["repeat"]) for r in recs}) != n:
            raise ValueError(f"Invalid cell count {label}")
        for r in recs:
            key = r["repo_key"]
            if key not in costs:
                root = REPO_ROOT / ".repoready/v21_downstream_prep" / key
                (result,) = root.glob("*/result.json")
                meta = json.loads(result.read_text())
                if meta["model_calls"] != 0:
                    raise ValueError("Unexpected upstream model usage")
                costs[key] = meta["total_duration_s"]
            prep = costs[key] if r["group"] != "raw" else 0
            r["upstream_prep_duration_s"] = prep
            r["e2e_duration_s"] = round(prep + r["duration_s"], 3)
        ds_batches[bname] = _agg_downstream_records(recs)
        all_ds_records.extend(recs)

    ledger_recs = _read_jsonl(RAW_V21 / "downstream_ledger.jsonl")
    ds_total_tokens = sum(int(r.get("total_tokens") or 0) for r in ledger_recs)

    def identity(r):
        if r["unknown_usage"] or r["total_tokens"] != r["prompt_tokens"] + r["completion_tokens"]:
            raise ValueError("Unknown or inconsistent usage")
        return tuple(r[k] for k in ("batch_id", "task_id", "group", "repeat", "total_tokens"))

    if Counter(map(identity, ledger_recs)) != Counter(map(identity, all_ds_records)):
        raise ValueError("Downstream ledger mismatch")
    subset = {r["task_id"] for r in all_ds_records if r["group"] == "context_only"}
    factorial = [r for r in all_ds_records if r["task_id"] in subset and r["repeat"] == 1]
    if len(factorial) != 24:
        raise ValueError("Incomplete ablation")
    ds_summary = {
        "factorial_subset": _agg_downstream_records(factorial),
        "historical_prep_s": costs,
        "campaign_model_cells": e1_summary["model_cells"]
        + sum(bool(r["model_calls"]) for r in all_ds_records),
        "batches": ds_batches,
        "downstream_ledger_tokens": ds_total_tokens,
        "downstream_ledger_entries": len(ledger_recs),
        "campaign_total_tokens": e1_summary["v21_settled_tokens"] + ds_total_tokens,
        "campaign_authorized_tokens": 4_500_000,
    }
    (OUT_DIR / "downstream_v21_summary.json").write_text(
        json.dumps(ds_summary, indent=2) + "\n", encoding="utf-8"
    )

    if all_ds_records:
        keys = [
            "batch_id",
            "task_id",
            "repo_key",
            "difficulty",
            "group",
            "repeat",
            "hidden_passed",
            "regression_passed",
            "resolved",
            "eval_status",
            "model_calls",
            "tool_calls",
            "prompt_tokens",
            "completion_tokens",
            "total_tokens",
            "duration_s",
            "upstream_prep_duration_s",
            "e2e_duration_s",
            "env_setup_calls",
            "env_error_count",
            "invalid_cmd_count",
            "steps_to_first_test_run",
            "patch_nonempty",
            "budget_hit",
        ]
        with (OUT_DIR / "downstream_v21_all_runs.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, lineterminator="\n", fieldnames=keys, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(all_ds_records)

    print(
        json.dumps(
            {
                "e1_v21_cells": e1_summary["v21_cells"],
                "e1_settled_tokens": e1_summary["v21_settled_tokens"],
                "downstream_batches": {
                    k: {
                        g: f"{v['resolved']}/{v['n']} ({v['resolution_rate_pct']}%)"
                        for g, v in d["group_stats"].items()
                    }
                    for k, d in ds_batches.items()
                },
                "downstream_ledger_tokens": ds_total_tokens,
                "campaign_total_tokens": ds_summary["campaign_total_tokens"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
