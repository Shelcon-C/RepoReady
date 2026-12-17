# RepoReady benchmarks

Read the [protocol](PROTOCOL.md), [evaluation](../docs/EVALUATION_REPORT.md) and [committed audit](results/processed/v2.0/main01/audit_v2_summary.json) first. Run commands from the repository root.

## Available in a clean checkout

[generate_figures.py](generate_figures.py) regenerates five SVG files under `docs/figures/` from the committed summary. This overwrites those figures.

```bash
python -m benchmarks.generate_figures
```

## Requires local experiment records

The [metrics](metrics.py) and [audit](audit_v2.py) commands need the original `dev01` and `main01` records and referenced recovery directories. Git excludes `benchmarks/results/raw/`. The audit also reads the saved [fresh pytest comparison](results/processed/v2.0/main01/fresh_pytest_comparison.json) and [E3 summary](results/processed/v2.0/e3a1/summary.json).

```bash
test -s benchmarks/results/raw/v2.0/dev01/attempts.jsonl &&
test -s benchmarks/results/raw/v2.0/main01/attempts.jsonl &&
out=$(mktemp -d) &&
python -m benchmarks.metrics --protocol v2.0 --batch main01 --out "$out/metrics" &&
python -m benchmarks.audit_v2 --out "$out/audit.json" &&
  cmp "$out/audit.json" benchmarks/results/processed/v2.0/main01/audit_v2_summary.json
```

## Execution boundaries

[v2_runner.py](v2_runner.py) freezes inputs, schedules cells and resumes attempts. [records.py](records.py) tracks spending by pool and authorization. The [reference configuration](configs/v2.0.json) disables paid calls. Treat the [paid configuration](configs/v2.0-phase06b-paid.json) as a historical record.

With dynamic reservation enabled, the runner budgets the tokenizer count, a safety margin and maximum output before generation. It settles using actual usage. See [runtime.py](../repoready/runtime.py) and the [budget rules](PROTOCOL.md).

## v2.1 audit

- From a clean checkout, inspect [processed data](results/processed/v2.1/) or run `python -m benchmarks.generate_figures`. The [report](../docs/reports/V21_DOWNSTREAM_REPORT.md) separates the main tasks, pilot, subset and repeats.
- With the private v2.0 and v2.1 logs and six local `.repoready/v21_downstream_prep/<repo>/*/result.json` records, `python -m benchmarks.analyze_v21_campaign` rebuilds the four derived tables. E1 times are elapsed per attempt including any shared-build reuse. Downstream `e2e` time adds historical preparation to agent time and excludes external scoring.
- With those workspaces and local images, `python -m benchmarks.downstream_v21 --verify-only` runs offline task checks under a fresh `.repoready/acceptance/` directory. The checked-in `task_checks.json` summarizes the post-run audit. The original single-task file remains intact.
- Both v2.1 campaign launchers require explicit paid opt-in. The downstream ledger uses a between-cell estimate. It cannot enforce a provider-side hard cap. The original scripts at `f190a27` predate these safeguards. Do not use archived launchers as offline checks.
