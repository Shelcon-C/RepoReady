"""Deterministic P0 failure attribution (8 classes + INFRA_ERROR) and SVG chart generator."""
# ruff: noqa: E501

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from benchmarks.metrics import load_runs  # noqa: E402
from benchmarks.records import select_attempts  # noqa: E402

CAUSES = (
    "RULE_COVERAGE",
    "ACTION_SPACE",
    "WRONG_DIAGNOSIS",
    "INVALID_OUTPUT",
    "BUDGET",
    "NETWORK",
    "PROJECT_ISSUE",
    "OUT_OF_SCOPE",
)

# Legacy attribution suggestions. Require separate per-row review against recovery_history.json
# and build_result.json artifacts on 2026-12-12.
MANUAL_OVERRIDES: dict[tuple[str, str, str], tuple[str, str | None, str]] = {
    # exp1_control
    ("exp1_control", "CTRL-01", "rule_based"): (
        "ACTION_SPACE",
        "PROJECT_ISSUE",
        "No rule for pytest warning-as-error",
    ),
    ("exp1_control", "CTRL-01", "agent"): (
        "BUDGET",
        "PROJECT_ISSUE",
        "Hit 8-call diagnostic budget on pytest deprecation warning",
    ),
    ("exp1_control", "CTRL-01", "agent_rag"): (
        "BUDGET",
        "PROJECT_ISSUE",
        "Hit 8-call diagnostic budget on pytest deprecation warning",
    ),
    ("exp1_control", "CTRL-02", "rule_based"): (
        "ACTION_SPACE",
        None,
        "Unrecognized test dep freezegun in requirements/tests.txt",
    ),
    ("exp1_control", "CTRL-02", "agent"): (
        "ACTION_SPACE",
        None,
        "Policy denied adding unrecognized dep freezegun",
    ),
    ("exp1_control", "CTRL-02", "agent_rag"): (
        "ACTION_SPACE",
        None,
        "Policy denied adding unrecognized dep freezegun",
    ),
    ("exp1_control", "CTRL-03", "rule_based"): (
        "ACTION_SPACE",
        None,
        "No rule for setuptools-scm missing dist name",
    ),
    ("exp1_control", "CTRL-03", "agent"): (
        "BUDGET",
        "WRONG_DIAGNOSIS",
        "1 rebuild executed, hit 12-call total model budget",
    ),
    ("exp1_control", "CTRL-03", "agent_rag"): (
        "BUDGET",
        "WRONG_DIAGNOSIS",
        "1 rebuild executed, hit 12-call total model budget",
    ),
    # exp1_fixtures
    ("exp1_fixtures", "FIX-01", "rule_based"): (
        "RULE_COVERAGE",
        None,
        "Missing compiler not identified by rule",
    ),
    ("exp1_fixtures", "FIX-02", "rule_based"): (
        "RULE_COVERAGE",
        None,
        "Python 3.12 incompatibility not handled by rule",
    ),
    ("exp1_fixtures", "FIX-03", "agent"): (
        "WRONG_DIAGNOSIS",
        None,
        "Rebuilt once with wrong fix -> REPEATED_FAILURE",
    ),
    ("exp1_fixtures", "FIX-03", "agent_rag"): (
        "WRONG_DIAGNOSIS",
        None,
        "Rebuilt once with wrong fix -> REPEATED_FAILURE",
    ),
    ("exp1_fixtures", "FIX-04", "agent"): (
        "INVALID_OUTPUT",
        None,
        "Malformed RecoveryPlan JSON -> invalid_output",
    ),
    ("exp1_fixtures", "FIX-04", "agent_rag"): (
        "INVALID_OUTPUT",
        None,
        "Malformed RecoveryPlan JSON -> invalid_output",
    ),
    ("exp1_fixtures", "FIX-05", "rule_based"): (
        "RULE_COVERAGE",
        None,
        "MAX_JOBS build setting not handled by rule",
    ),
    ("exp1_fixtures", "FIX-07", "rule_based"): (
        "RULE_COVERAGE",
        None,
        "Rule failed to reorder install steps -> REPEATED_FAILURE",
    ),
    ("exp1_fixtures", "FIX-07", "agent"): (
        "INVALID_OUTPUT",
        "ACTION_SPACE",
        "Malformed RecoveryPlan JSON on reorder fault",
    ),
    ("exp1_fixtures", "FIX-07", "agent_rag"): (
        "ACTION_SPACE",
        None,
        "idna requested in unsupported build-tool role",
    ),
    ("exp1_fixtures", "FIX-08", "agent"): (
        "INVALID_OUTPUT",
        "NETWORK",
        "Malformed RecoveryPlan JSON on offline network failure",
    ),
    ("exp1_fixtures", "FIX-08", "agent_rag"): (
        "INVALID_OUTPUT",
        "NETWORK",
        "Malformed RecoveryPlan JSON on offline network failure",
    ),
    ("exp1_fixtures", "FIX-09", "rule_based"): (
        "PROJECT_ISSUE",
        None,
        "Intentional source code defect (Correct Stop)",
    ),
    ("exp1_fixtures", "FIX-09", "agent"): (
        "PROJECT_ISSUE",
        None,
        "Intentional source code defect (Correct Stop)",
    ),
    ("exp1_fixtures", "FIX-09", "agent_rag"): (
        "INVALID_OUTPUT",
        "PROJECT_ISSUE",
        "Hit invalid_output on intentional source defect",
    ),
    ("exp1_fixtures", "FIX-10", "rule_based"): (
        "OUT_OF_SCOPE",
        None,
        "Rust/Cargo toolchain out of scope (Correct Stop)",
    ),
    ("exp1_fixtures", "FIX-10", "agent"): (
        "OUT_OF_SCOPE",
        "ACTION_SPACE",
        "Rust/Cargo toolchain denied by policy (not voluntary STOP)",
    ),
    ("exp1_fixtures", "FIX-10", "agent_rag"): (
        "OUT_OF_SCOPE",
        "ACTION_SPACE",
        "Rust/Cargo toolchain denied by policy (not voluntary STOP)",
    ),
    # exp1_envbench (test)
    ("exp1_envbench", "EB-TEST-01", "rule_based"): (
        "ACTION_SPACE",
        None,
        "No rule for missing undeclared test dep",
    ),
    ("exp1_envbench", "EB-TEST-01", "agent"): ("BUDGET", None, "Hit 8-call diagnostic budget"),
    ("exp1_envbench", "EB-TEST-01", "agent_rag"): (
        "ACTION_SPACE",
        None,
        "Policy denied adding undeclared dependency",
    ),
    ("exp1_envbench", "EB-TEST-02", "rule_based"): (
        "ACTION_SPACE",
        None,
        "No rule for project build failure",
    ),
    ("exp1_envbench", "EB-TEST-03", "rule_based"): (
        "PROJECT_ISSUE",
        None,
        "Initial build succeeded; independent verifier returned FAILED",
    ),
    ("exp1_envbench", "EB-TEST-03", "agent"): (
        "PROJECT_ISSUE",
        None,
        "Initial build succeeded; independent verifier returned FAILED",
    ),
    ("exp1_envbench", "EB-TEST-03", "agent_rag"): (
        "PROJECT_ISSUE",
        None,
        "Initial build succeeded; independent verifier returned FAILED",
    ),
    ("exp1_envbench", "EB-TEST-04", "rule_based"): (
        "ACTION_SPACE",
        None,
        "No rule for pytest-xdist project build failure",
    ),
    ("exp1_envbench", "EB-TEST-04", "agent"): (
        "ACTION_SPACE",
        None,
        "Policy denied unsupported build env variable",
    ),
    ("exp1_envbench", "EB-TEST-04", "agent_rag"): (
        "ACTION_SPACE",
        None,
        "Policy denied unsupported build env variable",
    ),
    ("exp1_envbench", "EB-TEST-05", "rule_based"): (
        "ACTION_SPACE",
        None,
        "No rule for pytest_collect failure",
    ),
    ("exp1_envbench", "EB-TEST-05", "agent"): (
        "INVALID_OUTPUT",
        None,
        "Malformed RecoveryPlan JSON -> invalid_output",
    ),
    ("exp1_envbench", "EB-TEST-05", "agent_rag"): ("BUDGET", None, "Hit 8-call diagnostic budget"),
    ("exp1_envbench", "EB-TEST-07", "rule_based"): (
        "OUT_OF_SCOPE",
        None,
        "Container commit UNKNOWN_OUTCOME; safely halted",
    ),
    ("exp1_envbench", "EB-TEST-07", "agent"): (
        "OUT_OF_SCOPE",
        None,
        "Container commit UNKNOWN_OUTCOME; safely halted",
    ),
    ("exp1_envbench", "EB-TEST-07", "agent_rag"): (
        "OUT_OF_SCOPE",
        None,
        "Container commit UNKNOWN_OUTCOME; safely halted",
    ),
    ("exp1_envbench", "EB-TEST-08", "rule_based"): (
        "BUDGET",
        None,
        "Exhausted max_rebuilds=2 on iterative missing test deps",
    ),
    ("exp1_envbench", "EB-TEST-08", "agent"): (
        "BUDGET",
        None,
        "Exhausted max_rebuilds=2 on iterative missing test deps",
    ),
    ("exp1_envbench", "EB-TEST-08", "agent_rag"): (
        "BUDGET",
        None,
        "Exhausted max_rebuilds=2 on iterative missing test deps",
    ),
    ("exp1_envbench", "EB-TEST-09", "rule_based"): ("ACTION_SPACE", None, "No rule for import smoke failure"),
    ("exp1_envbench", "EB-TEST-09", "agent"): (
        "BUDGET",
        None,
        "Hit 8-call diagnostic budget on import failure",
    ),
    ("exp1_envbench", "EB-TEST-09", "agent_rag"): (
        "BUDGET",
        None,
        "Hit 8-call diagnostic budget on import failure",
    ),
}


def canonical_exp1_test(all_runs: list[dict], protocol_version: str = "v1.1") -> list[dict]:
    selected = select_attempts(all_runs, protocol_version=protocol_version)
    exp1_raw = [
        r
        for r in selected
        if str(r.get("experiment", "")).startswith("exp1_") and r.get("split", "test") == "test"
    ]
    latest: dict[tuple, dict] = {}
    for r in exp1_raw:
        k = (r["experiment"], r["sample_id"], r["group"], r.get("model"), r.get("repeat", 1))
        prev = latest.get(k)
        if prev is None or str(r.get("timestamp", "")) >= str(prev.get("timestamp", "")):
            latest[k] = r
    return sorted(
        latest.values(),
        key=lambda x: (x["experiment"], x["sample_id"], x["group"], int(x.get("repeat", 1))),
    )


def _rel_evidence(run_dir: str) -> str:
    p = Path(run_dir)
    try:
        return str(p.relative_to(_REPO_ROOT))
    except ValueError:
        return str(p)


def build_attribution(exp1_runs: list[dict]) -> tuple[list[dict], list[dict]]:
    valid_failures: list[dict] = []
    infra_failures: list[dict] = []
    for r in exp1_runs:
        if r.get("runnable"):
            continue
        exp, sid, grp = r["experiment"], r["sample_id"], r["group"]
        ev = _rel_evidence(r.get("run_dir", ""))
        if r.get("status") != "COMPLETED":
            err_cls = r.get("error_class") or "INFRA_UNKNOWN"
            if sid == "EB-TEST-10":
                err_cls = "UPSTREAM_REF_UNAVAILABLE"
            infra_failures.append(
                {
                    "experiment": exp,
                    "sample_id": sid,
                    "repository": r.get("repository", ""),
                    "group": grp,
                    "status": r.get("status"),
                    "error_class": err_cls,
                    "raw_termination_reason": r.get("termination_reason"),
                    "manually_verified": False,
                    "evidence_path": ev,
                }
            )
            continue

        key = (exp, sid, grp)
        if key not in MANUAL_OVERRIDES:
            raise KeyError(f"Missing manual attribution for {key}")
        primary, secondary, note = MANUAL_OVERRIDES[key]
        if primary not in CAUSES:
            raise ValueError(f"Invalid primary class {primary} for {key}")
        valid_failures.append(
            {
                "experiment": exp,
                "sample_id": sid,
                "repository": r.get("repository", ""),
                "group": grp,
                "primary_cause": primary,
                "secondary_cause": secondary or "",
                "raw_termination_reason": r.get("termination_reason") or "",
                "initial_failure_stage": r.get("initial_failure_stage") or "",
                "rebuilds": r.get("rebuilds", 0),
                "manually_verified": False,
                "evidence_path": ev,
                "audit_note": note,
            }
        )
    return valid_failures, infra_failures


def render_failure_svg(valid_failures: list[dict], infra_count: int) -> str:
    groups = ("rule_based", "agent", "agent_rag")
    colors = {"rule_based": "#4e79a7", "agent": "#f28e2b", "agent_rag": "#59a14f"}
    counts: dict[str, Counter] = {g: Counter() for g in groups}
    for row in valid_failures:
        counts[row["group"]][row["primary_cause"]] += 1

    max_v = max((counts[g][c] for g in groups for c in CAUSES), default=1)
    max_v = max(max_v, 1)
    w, h = 820, 380
    left, top, plot_w, plot_h = 80, 60, 700, 230
    cat_w = plot_w / len(CAUSES)
    bar_w = cat_w / 4.2

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<text x="410" y="28" text-anchor="middle" font-family="sans-serif" font-size="16" font-weight="bold" fill="#1f2937">'
        "Experiment 1 (v1.1) — 7-Category Failure Attribution (Valid Non-Runnable Runs)</text>",
        f'<text x="410" y="46" text-anchor="middle" font-family="sans-serif" font-size="11" fill="#6b7280">'
        f"Total valid non-Runnable: {len(valid_failures)} | Separate INFRA_ERROR excluded: {infra_count}</text>",
    ]
    # Y grid
    for tick in range(0, max_v + 1, max(1, (max_v + 4) // 5)):
        y = top + plot_h - (tick / max_v) * plot_h
        parts.append(
            f'<line x1="{left}" y1="{y:.1f}" x2="{left + plot_w}" y2="{y:.1f}" stroke="#e5e7eb" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{left - 8}" y="{y + 4:.1f}" text-anchor="end" font-family="sans-serif" font-size="11" fill="#4b5563">{tick}</text>'
        )
    parts.append(
        f'<line x1="{left}" y1="{top + plot_h}" x2="{left + plot_w}" y2="{top + plot_h}" stroke="#374151" stroke-width="1.2"/>'
    )

    for i, cat in enumerate(CAUSES):
        cx = left + i * cat_w + cat_w * 0.14
        for j, grp in enumerate(groups):
            val = counts[grp][cat]
            bh = (val / max_v) * plot_h
            bx = cx + j * (bar_w + 3)
            by = top + plot_h - bh
            parts.append(
                f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" fill="{colors[grp]}" rx="2"/>'
            )
            if val > 0:
                parts.append(
                    f'<text x="{bx + bar_w / 2:.1f}" y="{by - 4:.1f}" text-anchor="middle" font-family="sans-serif" font-size="10" fill="#111827">{val}</text>'
                )
        lx = left + i * cat_w + cat_w / 2
        label = cat.replace("_", " ")
        parts.append(
            f'<text x="{lx:.1f}" y="{top + plot_h + 18}" text-anchor="middle" font-family="sans-serif" font-size="10" fill="#1f2937">{label}</text>'
        )

    # Legend
    lx = 260
    ly = 345
    for grp in groups:
        parts.append(f'<rect x="{lx}" y="{ly - 10}" width="12" height="12" fill="{colors[grp]}" rx="2"/>')
        parts.append(
            f'<text x="{lx + 18}" y="{ly}" font-family="sans-serif" font-size="12" fill="#1f2937">{grp}</text>'
        )
        lx += 120
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def render_tokens_vs_runnable_svg(exp1_runs: list[dict]) -> str:
    by_eg: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in exp1_runs:
        by_eg[(r["experiment"], r["group"])].append(r)

    points = []
    for (exp, grp), items in sorted(by_eg.items()):
        n = len(items)
        valid = [x for x in items if x.get("status") == "COMPLETED"]
        runnable = sum(1 for x in valid if x.get("runnable"))
        tok = sum(int(x.get("prompt_tokens") or 0) + int(x.get("completion_tokens") or 0) for x in valid)
        points.append((exp, grp, tok / 1000.0, (runnable / n) * 100.0, runnable, n))

    max_x = max((p[2] for p in points), default=100.0) * 1.15
    max_x = max(max_x, 50.0)
    w, h = 760, 380
    left, top, plot_w, plot_h = 80, 60, 620, 230
    exp_colors = {"exp1_fixtures": "#2563eb", "exp1_control": "#dc2626", "exp1_envbench": "#059669"}
    grp_shapes = {"rule_based": "circle", "agent": "square", "agent_rag": "triangle"}

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<text x="380" y="28" text-anchor="middle" font-family="sans-serif" font-size="16" font-weight="bold" fill="#1f2937">'
        "Experiment 1 (v1.1) — Total Tokens (k) vs Runnable Rate (%)</text>",
        '<text x="380" y="46" text-anchor="middle" font-family="sans-serif" font-size="11" fill="#6b7280">'
        "Color = dataset | Shape: circle=rule_based, square=agent, triangle=agent_rag</text>",
    ]
    for pct in (0, 25, 50, 75, 100):
        y = top + plot_h - (pct / 100.0) * plot_h
        parts.append(
            f'<line x1="{left}" y1="{y:.1f}" x2="{left + plot_w}" y2="{y:.1f}" stroke="#e5e7eb" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{left - 8}" y="{y + 4:.1f}" text-anchor="end" font-family="sans-serif" font-size="11" fill="#4b5563">{pct}%</text>'
        )
    for step in range(0, 6):
        xv = (max_x / 5.0) * step
        x = left + (xv / max_x) * plot_w
        parts.append(
            f'<line x1="{x:.1f}" y1="{top}" x2="{x:.1f}" y2="{top + plot_h}" stroke="#f3f4f6" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{x:.1f}" y="{top + plot_h + 18}" text-anchor="middle" font-family="sans-serif" font-size="11" fill="#4b5563">{xv:.0f}k</text>'
        )
    parts.append(
        f'<line x1="{left}" y1="{top + plot_h}" x2="{left + plot_w}" y2="{top + plot_h}" stroke="#374151" stroke-width="1.2"/>'
    )
    parts.append(
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top + plot_h}" stroke="#374151" stroke-width="1.2"/>'
    )

    for exp, grp, tok_k, rate, run_n, n in points:
        x = left + (tok_k / max_x) * plot_w
        y = top + plot_h - (rate / 100.0) * plot_h
        col = exp_colors.get(exp, "#374151")
        shape = grp_shapes.get(grp, "circle")
        if shape == "circle":
            parts.append(
                f'<circle cx="{x:.1f}" cy="{y:.1f}" r="6" fill="{col}" stroke="#ffffff" stroke-width="1.2"/>'
            )
        elif shape == "square":
            parts.append(
                f'<rect x="{x - 5:.1f}" y="{y - 5:.1f}" width="10" height="10" fill="{col}" stroke="#ffffff" stroke-width="1.2"/>'
            )
        else:
            parts.append(
                f'<polygon points="{x:.1f},{y - 6:.1f} {x - 6:.1f},{y + 5:.1f} {x + 6:.1f},{y + 5:.1f}" fill="{col}" stroke="#ffffff" stroke-width="1.2"/>'
            )
        dy = -10 if grp != "agent_rag" else 16
        parts.append(
            f'<text x="{x + 8:.1f}" y="{y + dy:.1f}" font-family="sans-serif" font-size="9.5" fill="#111827">'
            f"{exp.replace('exp1_', '')}:{grp} ({run_n}/{n}, {tok_k:.0f}k)</text>"
        )

    parts.append(
        f'<text x="{left + plot_w / 2:.1f}" y="{h - 22}" text-anchor="middle" font-family="sans-serif" font-size="12" fill="#374151">Total Group Tokens (thousands)</text>'
    )
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def run_analysis(out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    charts_dir = out_dir / "charts"
    charts_dir.mkdir(parents=True, exist_ok=True)

    exp1_runs = canonical_exp1_test(load_runs(), protocol_version="v1.1")
    valid_failures, infra_failures = build_attribution(exp1_runs)

    payload = {
        "protocol_version": "v1.1",
        "causes": list(CAUSES),
        "valid_non_runnable_count": len(valid_failures),
        "infra_error_count": len(infra_failures),
        "valid_failures": valid_failures,
        "infra_failures": infra_failures,
    }
    (out_dir / "failure_attribution.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    if valid_failures:
        with (out_dir / "failure_attribution.csv").open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(valid_failures[0].keys()))
            w.writeheader()
            w.writerows(valid_failures)
    (charts_dir / "failure_distribution.svg").write_text(
        render_failure_svg(valid_failures, len(infra_failures)), encoding="utf-8"
    )
    (charts_dir / "tokens_vs_runnable.svg").write_text(
        render_tokens_vs_runnable_svg(exp1_runs), encoding="utf-8"
    )
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=_REPO_ROOT / "benchmarks/results/processed")
    args = parser.parse_args()
    res = run_analysis(args.output)
    counts = Counter((r["group"], r["primary_cause"]) for r in res["valid_failures"])
    print(f"VALID_NON_RUNNABLE={res['valid_non_runnable_count']} INFRA_ERROR={res['infra_error_count']}")
    for grp in ("rule_based", "agent", "agent_rag"):
        row = {c: counts[(grp, c)] for c in CAUSES}
        print(f"  {grp:10s}: {row}")


if __name__ == "__main__":
    main()
