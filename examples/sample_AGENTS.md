# Project Instructions

## Overview

Python repository `demo-pkg` at commit `42b9d0e28f5e`.

## Environment

- **Python**: `3.12` (constraint: `>=3.11`)
- **Base Image**: `python:3.12-slim-bookworm`
- **Readiness Status**: `READY`

## Repository Map

- **Source Directories**: `pkg`
- **Test Directories**: `tests`
- `pkg/__init__.py`
- `tests/test_pkg.py`

## Verified Commands

- **check dependency consistency** (`container`, evidence: `verification_report.json#checks/dependencies`):
  ```bash
  /workspace/state/venv/bin/python -I -m pip check
  ```
- **verify package imports** (`container`, evidence: `verification_report.json#checks/imports`):
  ```bash
  /workspace/state/venv/bin/python -I -c import importlib; names = ["pkg"]; [importlib.import_module(name) for name in names]; print(names)
  ```
- **collect tests** (`container`, evidence: `verification_report.json#checks/test_collection`):
  ```bash
  /workspace/state/venv/bin/python -I -m pytest --collect-only -q -p no:cacheprovider -- tests
  ```
- **run tests** (`container`, evidence: `verification_report.json#checks/test_execution`):
  ```bash
  /workspace/state/venv/bin/python -I -m pytest -p no:cacheprovider -- tests
  ```

## Testing

- Collected: `2`, Passed: `2`, Failures: `0`, Errors: `0`, Skipped: `0`

## Known Limitations

- DevContainer configuration has not been tested with Dev Container CLI.

## More Context

- `.repoready/module_map.json`: Detailed module map and entry points
- `.repoready/verified_commands.json`: Machine-readable verified/unverified commands
- `.repoready/verification_report.json`: Full independent verification report
- `.repoready/readiness_report.md`: Human-readable verification summary
- `.repoready/manifest.json`: Workspace artifact digests and image metadata
