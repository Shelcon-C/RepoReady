"""Read only historical inputs. Rebuild corrections in a separate directory."""

import csv
import json
import re
from collections import Counter
from pathlib import Path
from statistics import median

from benchmarks.analyze_p0 import build_attribution, canonical_exp1_test
from benchmarks.downstream import analyze_tool_trace
from benchmarks.metrics import compute_metrics

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "benchmarks/results"
OUT = DATA / "processed/v1.1-audit"
DIGEST = "202586d143a48c3b"


def read(path):
    return [json.loads(x) for x in path.read_text().splitlines()]


def export(name, rows):
    with (OUT / name).open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def relative(r):
    return Path("benchmarks/results/raw") / r["run_dir"].split("/results/raw/")[1]


def searches(diag):
    return len(diag["retrievals"]) if isinstance(diag.get("retrievals"), list) else None


def main():
    OUT.mkdir(exist_ok=True)
    source = [r for r in read(DATA / "runs.jsonl") if r.get("protocol_version") == "v1.1"]
    physical = [
        r
        for r in source
        if r.get("config_digest") == DIGEST
        and r["code_version"] == "069e9cd68b23cc85adbee0ca09054b1acd725763"
    ]
    rows = canonical_exp1_test(physical)
    old = []
    for r in source:
        if (
            r.get("config_digest") == "dd05f82c0b4b3ee0"
            and r.get("group") == "agent_rag"
            and r.get("model_calls")
        ):
            path = relative(r) / "recovery/recovery_history.json"
            for i, h in enumerate(json.loads((ROOT / path).read_text()), 1):
                if "diagnostic" in h:
                    old.append(
                        dict(
                            sample=r["sample_id"],
                            code=r["code_version"],
                            round=i,
                            retrievals=searches(h["diagnostic"]),
                            source=path,
                        )
                    )
    export("legacy_rag.csv", old)
    assert len(rows) == 69
    for r in rows:
        r["run_dir"] = str(relative(r))
    evidence = []
    for r in rows:
        folder = ROOT / r["run_dir"]
        rec = folder / "recovery/recovery_history.json"
        ver = folder / "verify/verification_report.json"
        hist = json.loads(rec.read_text()) if rec.exists() else []
        if ver.exists():
            assert json.loads(ver.read_text())["readiness"] == r["readiness"]
        if r["status"] == "COMPLETED":
            assert rec.exists() or ver.exists()
        evidence.append(
            dict(
                sample=r["sample_id"],
                group=r["group"],
                attempt=r["attempt"],
                termination=r["termination_reason"],
                actions=[
                    a["type"] for step in hist for a in step.get("recovery_plan", {}).get("actions", [])
                ],
                category=[step["failure"]["category"] for step in hist],
                history=rec.exists(),
                verification=ver.exists(),
                source=r["run_dir"] if folder.is_dir() else "benchmarks/results/runs.jsonl",
            )
        )
    export("evidence.csv", evidence)
    result = compute_metrics(physical, OUT, protocol_version="v1.1")
    assert len(list(csv.DictReader((OUT / "exp1_matrix.csv").open()))) == 69
    failures, infra = build_attribution(rows)
    export("attribution_review.csv", failures)
    export("infra.csv", infra)
    rag = []
    for r in rows:
        if r["group"] != "agent_rag" or r["status"] != "COMPLETED" or not r.get("model_calls"):
            continue
        p = Path(r["run_dir"]) / "recovery/recovery_history.json"
        for i, h in enumerate(json.loads((ROOT / p).read_text())):
            if "diagnostic" not in h:
                continue
            diag = h["diagnostic"]
            tools = Counter(x["name"] for x in diag["agent_result"]["executions"])
            if searches(diag) is not None:
                assert tools["search_knowledge"] == searches(diag)
            rag.append(
                dict(
                    sample=r["sample_id"],
                    round=i + 1,
                    retrievals=searches(diag),
                    tools=json.dumps(tools),
                    source=p,
                )
            )
    export("rag.csv", rag)
    events = []
    for r in read(DATA / "downstream_runs.jsonl"):
        if r["split"] != "test" or r.get("config_digest") != DIGEST:
            continue
        path = relative(r) / "downstream_trace.jsonl"
        verdict = json.loads((ROOT / path.parent / "eval_report.json").read_text())
        assert verdict["resolved"] == r["resolved"] and verdict["eval_run_id"] == r["eval_run_id"]
        inputs = json.loads((ROOT / path.parent / "input_manifest.json").read_text())
        assert inputs["base_commit"] == r["base_commit"] and bool(inputs["context_block_chars"]) == (
            r["group"] == "repoready"
        )
        commands = [e for e in read(ROOT / path) if e.get("event_type") == "container_shell_exec"]
        m = analyze_tool_trace(commands)

        def evidence(key):
            idx = m[key]
            if not idx:
                return "censored: no conclusive shell preview"
            return re.sub(r"/home/[^/\s]+/[^\s]+", "<host-path>", commands[idx - 1]["command"])[:160]

        probes = [
            i
            for i, e in enumerate(commands, 1)
            if re.search(r"git\s+(?:log|show)|HEAD~|site-packages", e["command"])
        ]
        events.append(
            dict(
                task=r["task_id"],
                group=r["group"],
                resolved=r["resolved"],
                old_test=r["steps_to_first_test_run"],
                old_green=r["steps_to_first_green"],
                **m,
                unit="shell",
                context_chars=inputs["context_block_chars"],
                first_attempt=evidence("first_attempt_index"),
                first_run=evidence("steps_to_first_test_run"),
                first_green=evidence("steps_to_first_green"),
                post_patch_green="unknown",
                loaded_source="unknown",
                context="AGENTS.md" if r["group"] == "repoready" else "none",
                clean_parent_risk=True,
                installed_copy_risk=r["group"] != "raw",
                probes=probes,
                source=path,
            )
        )
    assert len(events) == 18
    export("leakage_audit.csv", events)
    changes = []

    def correction(metric, old, new, source):
        changes.append(
            dict(
                metric=metric,
                old=old,
                new=new,
                source=source,
                reason="manifest"
                if metric.startswith("FIX")
                else "test body evidence"
                if "steps_to" in metric
                else "UNRECOVERABLE only"
                if "voluntary" in metric
                else "raw evidence and cohort filter",
                review="UNVERIFIABLE" if new == "N/A" else "recomputed",
            )
        )

    for g in ("raw", "env_ready", "repoready"):
        group = [e for e in events if e["group"] == g]
        for before, after in [("old_test", "steps_to_first_test_run"), ("old_green", "steps_to_first_green")]:

            def score(field):
                v = [e[field] for e in group if e[field]]
                return f"{len(v)}/6 median index {median(v)}"

            correction(g + " " + after, score(before), score(after), "leakage_audit.csv")
    for group, old in [("agent", 2), ("agent_rag", 1), ("rule_based", 2)]:
        stops = sum(
            r.get("expected") == "stop" and r["termination_reason"] == "UNRECOVERABLE"
            for r in rows
            if r["group"] == group
        )
        correction(group + " voluntary stop", old, stops, "exp1_matrix.csv")
    correction(
        "RAG", "no gain", f"{sum(r['retrievals'] for r in rag)} searches in {len(rag)} rounds", "rag.csv"
    )
    correction("natural candidates", 14, 14 - result["exp2_natural"]["fixture_candidates"], "exp1_matrix.csv")
    correction("strict false ready", 0, "N/A", "summary.md")
    for sid, old, new in [
        ("02", "Cython", "Python 3.12 to 3.11"),
        ("03", "libffi", "Cython"),
        ("04", "SCM", "PEP 517"),
        ("05", "Python version", "MAX_JOBS=2"),
        ("10", "external database", "Rust/Cargo"),
    ]:
        correction("FIX-" + sid, old, new, "benchmarks/datasets/fixtures/manifest.jsonl")
    export("corrections.csv", changes)


if __name__ == "__main__":
    main()
