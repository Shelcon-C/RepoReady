# RepoReady End-to-End Demos

Two reproducible real-Docker demos are provided:

## 1. Zero-Paid End-to-End Demo (Recommended Quickstart — 0 API Keys, 0 Tokens)

Uses controlled fixture `FIX-04` (missing `Cython` build prerequisite + PEP 517 isolation) to demonstrate the complete lifecycle with **zero paid model calls**:

1. Initial Docker build fails at `project` stage (`ModuleNotFoundError: No module named 'Cython'`).
2. `repoready onboard --mode static --recover rule_based` applies deterministic rule recovery (`ADD_BUILD_DEPENDENCY` + `CHANGE_BUILD_ISOLATION(False)`) and rebuilds (`rebuilds=1`).
3. `IndependentVerifier` verifies in a fresh offline container (`READY`).
4. Workspace handoff exports `AGENTS.md` + `.repoready/manifest.json` (`DELIVERED`) and runs offline `pytest -q` inside `ContainerShell.from_workspace(..., network=False)`.

```bash
bash examples/demo/run_zero_paid_demo.sh
```

## 2. Live LLM Recovery Demo (Optional — Requires `.env` API Key)

Uses controlled fixture `FIX-02` (Python 3.12 incompatibility, recovered on 3.11) with `--recover agent`. Typical cost: ~15k–20k tokens.

```bash
bash examples/demo/run_demo.sh
```
