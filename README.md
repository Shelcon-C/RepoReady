# RepoReady

RepoReady prepares a Python repository for a coding agent. It snapshots a Git commit, plans dependencies, builds a Docker image, and verifies it in a fresh offline container. A successful handoff includes the source, `AGENTS.md`, verified commands and a manifest referencing the local image.

## Try a recovery without a model

Use Python 3.11+, Git and a running Docker Engine. From the repository root, initialize the pinned [CoreCoder](CoreCoder) submodule before installing. Image and dependency downloads may need network access.

```bash
git submodule update --init --recursive
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
bash examples/demo/run_zero_paid_demo.sh
```

The [demo](examples/demo/README.md) starts with a missing Cython build dependency. A rule changes the plan, rebuilds once and runs pytest in the delivered workspace.

For your own repository, keep the output outside the source tree.

```bash
repoready onboard /path/to/repository --ref HEAD --mode static --recover rule_based --output runs
```

Check `runs/<task_id>/result.json`. Exit code 0 means the exported workspace passed validation. Code 2 means a partial workspace was exported without that guarantee. Model-backed analysis and recovery can incur API charges. Hybrid routing is a benchmark option.

## Evaluation

Across 12 controlled bug fixes in six repositories, the same coding agent solved **2/12** tasks from a base image, **6/12** with a prepared environment and **5/12** with the environment plus `AGENTS.md`. Preparing the environment added time even after reuse. See the [paired comparison](docs/reports/V21_DOWNSTREAM_REPORT.md).

| Scope | Observation |
| --- | --- |
| [15 real repositories](docs/reports/V21_E1_RETEST_REPORT.md) | Each strategy reached PARTIAL on 1/15 in v2.0 and 2/15 in the v2.1 retest. Strict delivery remained 0/15. |
| 10 controlled faults | Hybrid recovered 7/8 recoverable cases, compared with 4/8 for rules and 4/8 for the agent. Hybrid used 35% fewer tokens than the agent across all 10 cases. |
| 12 verifier cases | Independent verification reduced false passes from 4/7 to 0/7 and accepted all five positive cases. |

See the [evaluation](docs/EVALUATION_REPORT.md) for the BM25 ablation and [limitations](docs/KNOWN_LIMITATIONS.md) for changes since the freeze.

## Explore

- [Architecture and CoreCoder boundary](docs/ARCHITECTURE.md) · [中文源码导读](docs/CORE_CODE_GUIDE.md)
- [Benchmarks and reproduction](benchmarks/README.md) · [Protocol](benchmarks/PROTOCOL.md)
