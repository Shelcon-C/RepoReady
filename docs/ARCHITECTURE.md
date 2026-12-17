# RepoReady architecture

[中文源码导读](CORE_CODE_GUIDE.md) follows a real failure from the CLI to a mounted workspace, with source links and debugging checkpoints.

![Build, recovery and verification flow](figures/architecture_hybrid_flow.svg)

## What each stage owns

| Stage | Implementation | Boundary |
| --- | --- | --- |
| Snapshot and plan | [RepositoryLoader](../repoready/repository.py), [analyzer](../repoready/analyzer.py), [planner](../repoready/planner.py) | Inspect committed files without running project code. Freeze the original verification requirements before building. |
| Build | [builder](../repoready/builder.py), [sandbox](../repoready/sandbox.py) | Copy the snapshot into the image. Separate privileged OS package preparation from non-root installation. Run smoke checks in fresh read-only containers. |
| Recover | [controller](../repoready/recovery.py), [policy](../repoready/recovery_policy.py) | Rules or a read-only agent propose changes. Validate evidence, dependencies and test scope before rebuilding. Stop on unknown execution outcomes. |
| Verify | [IndependentVerifier](../repoready/verifier.py) | Check interpreter, dependencies, imports, file integrity and pytest results offline. A successful build alone cannot establish readiness. |
| Deliver | [handoff](../repoready/handoff.py), [ContainerShell](../repoready/container_shell.py) | Remount a READY export read-only and replay verified commands. Downstream editing uses a writable copy and requires access to the image. |

## Runtime and experiments

[CoreCoder](../CoreCoder) supplies the model adapter, conversation loop, tool interface and token estimator. RepoReady implements the stages above, the [bounded runtime](../repoready/runtime.py) and evaluation.

- [onboard](../repoready/pipeline.py) accepts `rule_based`, `agent` and `agent_rag` recovery. The latter exposes an optional search tool alongside five read-only diagnostic tools.
- The [v2 runner](../benchmarks/v2_runner.py) adds rule-first Hybrid and automatic BM25 injection as separate experimental groups. Its [budget controls](../benchmarks/PROTOCOL.md) apply to benchmark runs. E1 requests delivery by default, E2 evaluates recovery and verification.

## Downstream evaluation boundary

The [v2.1 harness](../benchmarks/downstream_v21.py) constructs a single-commit task repository, mounts it over the image source and runs CoreCoder with a shell. The context arms prepend `AGENTS.md` to the user message. A separate offline container applies the exported patch and checks import provenance, hidden tests and the selected regression command. [Results and limits](reports/V21_DOWNSTREAM_REPORT.md).
