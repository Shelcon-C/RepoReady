# Scope and limitations

The [frozen evaluation](EVALUATION_REPORT.md) measured strict delivery on 15 real repositories. Each group delivered 0/15 and reached PARTIAL on one. Controlled recovery and verifier results describe separate test sets.

## What changed after the evaluation

| Observed failure | v2.1 mitigation |
| --- | --- |
| E-02, H-03 exceeded the fixed diagnostic context | [Compact dependency lists and history, page the full plan](../repoready/diagnostic.py). Long prompts still have a finite budget. |
| H-05 included malformed hardware-specific requirements | [Separate optional files and constraints](../repoready/analyzer.py). Filename conventions remain heuristic. |
| E-03 attempted to import `__init__` | [Validate import targets](../repoready/environment.py) in both static and model-assisted plans. |
| M-01 tried to write coverage data into a read-only mount | [Set COVERAGE_FILE under /tmp](../repoready/sandbox.py). Other tools may still require writable paths. |
| E-01 timed out committing a large image | [Isolate the commit timeout](../repoready/sandbox.py). An unknown outcome still stops recovery. |

[Regression tests](../tests/test_v21_improvements.py) exercise these changes. The [same-cohort retest](reports/V21_E1_RETEST_REPORT.md) added one PARTIAL (E-03) and no strict deliveries. E-02 still exceeded the context budget. Generalization remains unmeasured.

## Interpreting the numbers

- [Recovery and retrieval](EVALUATION_REPORT.md) use small controlled sets. A policy rejection does not count as an active model decision to stop.
- The [historical downstream audit](../benchmarks/results/processed/v1.1-audit/leakage_audit.csv) identified possible exposure through Git history and installed packages. The six controlled tasks cannot establish a SWE-bench score.
- [Token reservations](../benchmarks/README.md) are engineering estimates. The tokenizer's billing status remains unverified.

- The [v2.1 downstream study](reports/V21_DOWNSTREAM_REPORT.md) uses controlled faults in six repositories. Main results come from 12 tasks, with repeated tasks and an exploratory subset reported separately. The environment comparison has exact paired p = 0.125. It does not establish cross-model or unseen-task generalization.
- The workspace arm prepends AGENTS.md to the user message. It solved 5/12 versus 6/12 for the environment alone and used 19.1% more mean total tokens. Including historical preparation time removes the apparent end-to-end speed gain.
- The original downstream script only checked a soft threshold between cells. Its ledger records expenditure, without guaranteeing per-request budget enforcement. The v2.1 campaign stayed within its separate 4.5M allowance.
