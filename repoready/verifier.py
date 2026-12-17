"""Phase 04 deterministic independent verification, integrity checks, and readiness evaluation."""

from __future__ import annotations

import base64
import hashlib
import json
import re
import uuid
import xml.etree.ElementTree as ET
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath

from packaging.specifiers import InvalidSpecifier, SpecifierSet
from packaging.version import InvalidVersion, Version

from .environment import VENV_PYTHON, BuildResult, EnvironmentPlan, validate_requirement
from .repository import RepositorySnapshot
from .sandbox import DockerExecutor, DockerOperationError
from .schemas import (
    CheckResult,
    ReadinessStatus,
    RepositoryProfile,
    VerificationConfig,
    VerificationReport,
)

READINESS_EXIT_CODES: dict[ReadinessStatus, int] = {
    "READY": 0,
    "FAILED": 1,
    "PARTIAL": 2,
    "BLOCKED": 3,
    "NOT_VERIFIED": 4,
}

_PROTECTED_FILENAMES = {
    "pyproject.toml",
    "setup.py",
    "setup.cfg",
    "pytest.ini",
    "tox.ini",
    "conftest.py",
    "pipfile",
    "pipfile.lock",
    "poetry.lock",
    "uv.lock",
}
_PROTECTED_RE = re.compile(r"^(?:requirements|constraints)[^/]*\.txt$", re.IGNORECASE)

_NARROWING_FLAGS = {
    "-k",
    "--deselect",
    "--ignore",
    "--ignore-glob",
    "-m",
    "-x",
    "--exitfirst",
    "--maxfail",
    "--lf",
    "--last-failed",
    "--ff",
    "--failed-first",
}
_NARROWING_ENV_VARS = {"PYTEST_ADDOPTS", "PYTEST_PLUGINS"}
_COLLECTED_RE = re.compile(r"(\d+)\s+tests?\s+collected", re.IGNORECASE)
_NO_TESTS_RE = re.compile(r"no tests ran|0 tests collected|collected 0 items", re.IGNORECASE)
_MAX_FAILED_IDS = 50


def verification_config_hash(config: VerificationConfig) -> str:
    payload = json.dumps(config.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def environment_plan_hash(plan: EnvironmentPlan) -> str:
    return hashlib.sha256(plan.model_dump_json().encode("utf-8")).hexdigest()


def _is_protected_file(rel_path: str, test_paths: list[str]) -> bool:
    posix = PurePosixPath(rel_path)
    name = posix.name
    lower = name.lower()
    if lower.endswith(".py"):
        return True
    if lower in _PROTECTED_FILENAMES or _PROTECTED_RE.match(name):
        return True
    return any(rel_path == tp or rel_path.startswith(tp.rstrip("/") + "/") for tp in test_paths)


def capture_protected_files(snapshot: RepositorySnapshot, test_paths: list[str]) -> dict[str, str]:
    """Capture SHA-256 baseline of source, test, pytest config, and dependency files."""
    protected: dict[str, str] = {}
    root = snapshot.root.resolve()
    for rel_path in sorted(snapshot.files):
        if not _is_protected_file(rel_path, test_paths):
            continue
        target = snapshot.root / rel_path
        if target.is_symlink() or not target.resolve().is_relative_to(root):
            raise ValueError(f"Unsafe protected snapshot path: {rel_path}")
        if target.is_file():
            protected[rel_path] = hashlib.sha256(target.read_bytes()).hexdigest()
    return protected


def _canonical_pytest_command(test_paths: list[str], allowed_deselect: list[str] | None = None) -> list[str]:
    if not test_paths:
        return []
    cmd = [VENV_PYTHON, "-I", "-m", "pytest", "-p", "no:cacheprovider"]
    for item in allowed_deselect or []:
        cmd.extend(["--deselect", item])
    cmd.append("--")
    cmd.extend(test_paths)
    return cmd


def build_verification_config(
    profile: RepositoryProfile,
    plan: EnvironmentPlan,
    snapshot: RepositorySnapshot | None = None,
    *,
    test_paths: list[str] | None = None,
    allowed_deselect: list[str] | None = None,
    deselect_reason: str | None = None,
    test_timeout_s: int = 120,
    required_services: list[str] | None = None,
) -> VerificationConfig:
    """Freeze acceptance scope before environment build and recovery."""
    resolved_paths = list(dict.fromkeys(test_paths if test_paths is not None else plan.test_directories))
    resolved_deselect = list(dict.fromkeys(allowed_deselect or []))
    protected = capture_protected_files(snapshot, resolved_paths) if snapshot is not None else {}
    return VerificationConfig(
        python_constraint=profile.python_requires,
        import_modules=list(dict.fromkeys(plan.import_targets)),
        test_command=_canonical_pytest_command(resolved_paths, resolved_deselect),
        test_paths=resolved_paths,
        allowed_deselect=resolved_deselect,
        deselect_reason=deselect_reason,
        test_timeout_s=test_timeout_s,
        required_services=list(dict.fromkeys(required_services or [])),
        protected_files=protected,
    )


def validate_test_command_scope(
    command: list[str],
    config: VerificationConfig,
    environment: dict[str, str] | None = None,
) -> tuple[bool, str | None]:
    """Reject undeclared pytest narrowing flags, PYTEST_ADDOPTS, or missing test paths."""
    if environment:
        for key, value in environment.items():
            if key in _NARROWING_ENV_VARS and str(value).strip():
                return False, f"Disallowed test-narrowing environment variable: {key}"
    if not command:
        if config.test_paths:
            return False, "Test command is empty while test_paths are configured"
        return True, None

    allowed_deselect = set(config.allowed_deselect)
    observed_deselect: list[str] = []
    positional: list[str] = []
    after_sep = False
    idx = 0
    # Skip leading interpreter and `-I -m pytest`
    while idx < len(command):
        token = command[idx]
        if token == "pytest":
            idx += 1
            break
        idx += 1
    else:
        return False, "Test command does not invoke pytest"

    while idx < len(command):
        token = command[idx]
        if after_sep:
            positional.append(token)
            idx += 1
            continue
        if token == "--":
            after_sep = True
            idx += 1
            continue
        if token == "--deselect":
            if idx + 1 >= len(command):
                return False, "Malformed --deselect without value"
            value = command[idx + 1]
            if value not in allowed_deselect:
                return False, f"Undeclared pytest --deselect: {value}"
            observed_deselect.append(value)
            idx += 2
            continue
        if token.startswith("--deselect="):
            value = token.split("=", 1)[1]
            if value not in allowed_deselect:
                return False, f"Undeclared pytest --deselect: {value}"
            observed_deselect.append(value)
            idx += 1
            continue
        flag = token.split("=", 1)[0]
        if flag in _NARROWING_FLAGS:
            return False, f"Undeclared pytest narrowing flag: {flag}"
        if token.startswith("-k") and len(token) > 2:
            return False, f"Undeclared pytest narrowing flag: {token}"
        if token.startswith("-m") and len(token) > 2:
            return False, f"Undeclared pytest narrowing flag: {token}"
        if token in {"-p", "-o", "--junitxml", "--rootdir"}:
            idx += 2
            continue
        if token.startswith("-"):
            idx += 1
            continue
        positional.append(token)
        idx += 1

    if config.test_paths and set(positional) != set(config.test_paths):
        return (
            False,
            f"Test paths {positional} do not match frozen verification scope {config.test_paths}",
        )
    return True, None


def parse_junit_xml(raw_bytes: bytes | None) -> dict:
    """Deterministically parse pytest JUnit XML output."""
    if not raw_bytes or not raw_bytes.strip():
        return {"parsed": False, "error": "Empty or missing JUnit XML"}
    try:
        root = ET.fromstring(raw_bytes)
    except ET.ParseError as exc:
        return {"parsed": False, "error": f"Malformed JUnit XML: {exc}"}

    suites = [root] if root.tag == "testsuite" else list(root.findall(".//testsuite"))
    if not suites:
        return {"parsed": False, "error": "No testsuite element found in JUnit XML"}

    tests = 0
    failures = 0
    errors = 0
    skipped = 0
    failed_ids: list[str] = []
    failure_types: dict[str, int] = {}

    for suite in suites:
        tests += int(suite.attrib.get("tests", 0))
        failures += int(suite.attrib.get("failures", 0))
        errors += int(suite.attrib.get("errors", 0))
        skipped += int(suite.attrib.get("skipped", 0))
        for case in suite.findall("testcase"):
            classname = case.attrib.get("classname", "")
            name = case.attrib.get("name", "")
            case_id = f"{classname}::{name}" if classname else name
            fail_node = case.find("failure")
            err_node = case.find("error")
            if fail_node is not None or err_node is not None:
                if len(failed_ids) < _MAX_FAILED_IDS:
                    failed_ids.append(case_id)
                node = fail_node if fail_node is not None else err_node
                ftype = (node.attrib.get("type") or node.tag or "failure").strip()
                failure_types[ftype] = failure_types.get(ftype, 0) + 1

    passed = max(0, tests - failures - errors - skipped)
    return {
        "parsed": True,
        "tests": tests,
        "passed": passed,
        "failures": failures,
        "errors": errors,
        "skipped": skipped,
        "failed_test_ids": failed_ids,
        "failure_types": failure_types,
    }


def validate_reusable_report(
    report: VerificationReport,
    *,
    commit_sha: str,
    image_id: str | None,
    environment_plan_hash_value: str,
    verification_config_hash_value: str,
) -> bool:
    """Return True only when all four report identities match current artifacts."""
    return (
        report.commit_sha == commit_sha
        and bool(image_id)
        and report.image_id == image_id
        and report.environment_plan_hash == environment_plan_hash_value
        and report.verification_config_hash == verification_config_hash_value
    )


def evaluate_readiness(
    checks: list[CheckResult],
    test_summary: dict,
    config: VerificationConfig,
) -> tuple[ReadinessStatus, list[str], list[str]]:
    """Hard-rule deterministic readiness evaluation; PARTIAL never upgrades to READY."""
    by_name = {check.name: check for check in checks}
    blockers: list[str] = []
    limitations: list[str] = []

    if config.required_services:
        blockers.append("Missing required external services: " + ", ".join(config.required_services))
    for check in checks:
        if check.status == "BLOCKED":
            blockers.append(check.reason or f"Check {check.name} is blocked")
    if blockers:
        return "BLOCKED", blockers, limitations

    core_checks = ("python_version", "interpreter", "dependencies", "imports", "integrity")
    for name in core_checks:
        check = by_name.get(name)
        if check is None:
            limitations.append(f"Required check not executed: {name}")
            return "NOT_VERIFIED", blockers, limitations
        if check.status == "FAILED":
            limitations.append(check.reason or f"Required check failed: {name}")
            return "FAILED", blockers, limitations
        if check.status == "UNKNOWN":
            limitations.append(check.reason or f"Required check outcome unknown: {name}")
            return "NOT_VERIFIED", blockers, limitations

    collect_check = by_name.get("test_collection")
    exec_check = by_name.get("test_execution")
    if collect_check is None or exec_check is None:
        limitations.append("Test collection or execution check did not run")
        return "NOT_VERIFIED", blockers, limitations

    if collect_check.status == "UNKNOWN" or exec_check.status == "UNKNOWN":
        limitations.append(
            exec_check.reason or collect_check.reason or "Test verification timed out or unknown"
        )
        return "NOT_VERIFIED", blockers, limitations

    collected = int(test_summary.get("collected", 0) or 0)
    if collect_check.status == "FAILED" or collected <= 0:
        limitations.append(collect_check.reason or "No tests collected")
        return "FAILED", blockers, limitations

    if not test_summary.get("parsed"):
        limitations.append(test_summary.get("error") or "Test execution report could not be parsed")
        return "NOT_VERIFIED", blockers, limitations

    total = int(test_summary.get("tests", 0) or 0)
    passed = int(test_summary.get("passed", 0) or 0)
    failures = int(test_summary.get("failures", 0) or 0)
    errors = int(test_summary.get("errors", 0) or 0)
    skipped = int(test_summary.get("skipped", 0) or 0)

    if total <= 0 or (passed == 0 and failures == 0 and errors == 0 and skipped >= collected):
        limitations.append("All collected tests were skipped or no tests executed")
        return "FAILED", blockers, limitations

    if failures > 0 or errors > 0:
        failed_ids = test_summary.get("failed_test_ids", [])
        summary_msg = (
            f"Environment checks passed, but {failures} failed and {errors} errored out of {total} tests"
        )
        if failed_ids:
            summary_msg += f" (first failed: {', '.join(failed_ids[:5])})"
        limitations.append(summary_msg)
        return "PARTIAL", blockers, limitations

    if exec_check.status == "PASSED" and passed > 0 and skipped < collected:
        return "READY", blockers, limitations

    limitations.append(exec_check.reason or "Test execution did not pass")
    return "FAILED", blockers, limitations


def render_readiness_markdown(report: VerificationReport) -> str:
    """Deterministic Markdown report renderer (no LLM)."""
    lines = [
        "# RepoReady Verification Report",
        "",
        f"- **Readiness**: `{report.readiness}`",
        f"- **Commit SHA**: `{report.commit_sha}`",
        f"- **Image ID**: `{report.image_id or 'N/A'}`",
        f"- **Environment Plan Hash**: `{report.environment_plan_hash}`",
        f"- **Verification Config Hash**: `{report.verification_config_hash}`",
        "",
        "## Checks",
        "",
        "| Check | Status | Exit Code | Duration (ms) | Reason |",
        "|---|---|---:|---:|---|",
    ]
    for check in report.checks:
        code = "" if check.exit_code is None else str(check.exit_code)
        reason = (check.reason or "").replace("|", "\\|").replace("\n", " ")
        lines.append(f"| `{check.name}` | `{check.status}` | {code} | {check.duration_ms} | {reason} |")
    if report.test_summary:
        lines.extend(["", "## Test Summary", ""])
        for key in ("collected", "tests", "passed", "failures", "errors", "skipped", "exit_code"):
            if key in report.test_summary:
                lines.append(f"- **{key}**: `{report.test_summary[key]}`")
        failed_ids = report.test_summary.get("failed_test_ids") or []
        if failed_ids:
            lines.extend(["", "### Failed Test IDs (up to 50)", ""])
            for item in failed_ids[:_MAX_FAILED_IDS]:
                lines.append(f"- `{item}`")
    if report.blockers:
        lines.extend(["", "## Blockers", ""])
        for item in report.blockers:
            lines.append(f"- {item}")
    if report.limitations:
        lines.extend(["", "## Limitations", ""])
        for item in report.limitations:
            lines.append(f"- {item}")
    return "\n".join(lines) + "\n"


def _parse_collected_count(stdout: str, stderr: str) -> int:
    combined = f"{stdout}\n{stderr}"
    if _NO_TESTS_RE.search(combined):
        return 0
    match = _COLLECTED_RE.search(combined)
    if match:
        return int(match.group(1))
    lines = [line.strip() for line in stdout.splitlines() if line.strip() and "::" in line]
    return len(lines)


def _extract_declared_requirements(plan: EnvironmentPlan) -> list[str]:
    raw = [
        *plan.runtime_dependencies,
        *plan.test_dependencies,
        *plan.protected_requirements,
    ]
    deduped: list[str] = []
    for item in raw:
        try:
            req = validate_requirement(item)
            text = str(req)
        except ValueError:
            continue
        if text not in deduped:
            deduped.append(text)
    return deduped


def _inline_script(source: str) -> str:
    encoded = base64.b64encode(source.encode("utf-8")).decode("ascii")
    return f"import base64; exec(base64.b64decode('{encoded}').decode('utf-8'))"


def _check_dependencies_script(requirements: list[str]) -> str:
    return _inline_script(
        "import importlib.metadata as m, json, re, sys\n"
        "try:\n"
        "    from packaging.requirements import Requirement\n"
        "    from packaging.utils import canonicalize_name\n"
        "    from packaging.version import Version\n"
        "    has_packaging = True\n"
        "except ImportError:\n"
        "    has_packaging = False\n"
        "    def canonicalize_name(n): return re.sub(r'[-_.]+', '-', n).lower()\n"
        f"reqs = {json.dumps(requirements)}\n"
        "installed = {}\n"
        "for dist in m.distributions():\n"
        "    name = dist.metadata.get('Name')\n"
        "    if name:\n"
        "        installed[canonicalize_name(name)] = dist.version\n"
        "missing, mismatched = [], []\n"
        "for raw in reqs:\n"
        "    if has_packaging:\n"
        "        req = Requirement(raw)\n"
        "        if req.marker and not req.marker.evaluate():\n"
        "            continue\n"
        "        key = canonicalize_name(req.name)\n"
        "        ver = installed.get(key)\n"
        "        if ver is None:\n"
        "            missing.append(raw)\n"
        "        elif req.specifier and not req.specifier.contains(Version(ver), prereleases=True):\n"
        "            mismatched.append({'requirement': raw, 'installed': ver})\n"
        "    else:\n"
        "        name = re.split(r'[<>=!~;\\s\\[]', raw, maxsplit=1)[0]\n"
        "        if canonicalize_name(name) not in installed:\n"
        "            missing.append(raw)\n"
        "print(json.dumps({'installed_count': len(installed), "
        "'missing': missing, 'mismatched': mismatched}))\n"
        "sys.exit(1 if (missing or mismatched) else 0)\n"
    )


def _check_integrity_script(protected_files: dict[str, str], test_paths: list[str]) -> str:
    return _inline_script(
        "import hashlib, json, pathlib, sys\n"
        f"expected = {json.dumps(protected_files)}\n"
        f"test_paths = {json.dumps(test_paths)}\n"
        "root = pathlib.Path('/workspace/repository')\n"
        "missing, modified, added_tests = [], [], []\n"
        "for rel, digest in expected.items():\n"
        "    p = root / rel\n"
        "    if not p.is_file():\n"
        "        missing.append(rel)\n"
        "        continue\n"
        "    actual = hashlib.sha256(p.read_bytes()).hexdigest()\n"
        "    if actual != digest:\n"
        "        modified.append(rel)\n"
        "for tp in test_paths:\n"
        "    base = root / tp\n"
        "    if base.is_dir():\n"
        "        for p in base.rglob('*.py'):\n"
        "            rel = p.relative_to(root).as_posix()\n"
        "            if rel not in expected:\n"
        "                added_tests.append(rel)\n"
        "ok = not (missing or modified or added_tests)\n"
        "print(json.dumps({'checked': len(expected), 'missing': missing, "
        "'modified': modified, 'added_tests': added_tests}))\n"
        "sys.exit(0 if ok else 1)\n"
    )


def _duration_ms(seconds: float) -> int:
    return max(0, int(round(seconds * 1000)))


class IndependentVerifier:
    """Deterministic verifier running in a fresh, network-disabled, read-only container."""

    def verify(
        self,
        profile: RepositoryProfile,
        environment_plan: EnvironmentPlan,
        build_result: BuildResult,
        config: VerificationConfig,
        *,
        output_dir: Path,
        executor: DockerExecutor | None = None,
        task_id: str | None = None,
        test_environment: dict[str, str] | None = None,
    ) -> VerificationReport:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        plan_hash = environment_plan_hash(environment_plan)
        cfg_hash = verification_config_hash(config)

        checks: list[CheckResult] = []
        test_summary: dict = {}

        if config.required_services:
            checks.append(
                CheckResult(
                    name="required_services",
                    status="BLOCKED",
                    observed={"required_services": config.required_services},
                    reason="Missing required external services: " + ", ".join(config.required_services),
                )
            )
            return self._finalize(
                profile.commit_sha,
                build_result.image_id,
                plan_hash,
                cfg_hash,
                checks,
                test_summary,
                config,
                output_dir,
            )

        if not build_result.image_id:
            checks.append(
                CheckResult(
                    name="candidate_image",
                    status="FAILED",
                    reason="BuildResult has no candidate image_id",
                )
            )
            return self._finalize(
                profile.commit_sha,
                None,
                plan_hash,
                cfg_hash,
                checks,
                test_summary,
                config,
                output_dir,
            )

        owns_executor = executor is None
        effective_task_id = task_id or build_result.task_id
        executor = executor or DockerExecutor(
            output_dir / "verification_logs" / uuid.uuid4().hex[:8],
            timeout=max(config.test_timeout_s + 120, 300),
            task_id=effective_task_id,
        )
        container_id = None
        try:
            executor.available()
            if hasattr(executor, "register_candidate_image"):
                executor.register_candidate_image(build_result.image_id, build_result.task_id)
            container_id = executor.create(build_result.image_id, network=False, readonly=True)

            # 1. Python version & interpreter
            py_cmd = [
                VENV_PYTHON,
                "-I",
                "-c",
                "import sys,json; "
                "print(json.dumps({'version':sys.version.split()[0],'executable':sys.executable}))",
            ]
            py_exec = executor.execute(container_id, py_cmd, stage="verify_python", timeout=30)
            if py_exec.status != "SUCCESS":
                st = "UNKNOWN" if py_exec.status in {"TIMEOUT", "UNKNOWN_OUTCOME"} else "FAILED"
                checks.append(
                    CheckResult(
                        name="python_version",
                        status=st,
                        command=py_cmd,
                        exit_code=py_exec.exit_code,
                        duration_ms=_duration_ms(py_exec.duration),
                        log_ref=py_exec.log_ref,
                        reason=f"Python check ended with {py_exec.status}",
                    )
                )
                checks.append(
                    CheckResult(
                        name="interpreter",
                        status=st,
                        command=py_cmd,
                        exit_code=py_exec.exit_code,
                        duration_ms=_duration_ms(py_exec.duration),
                        log_ref=py_exec.log_ref,
                        reason="Interpreter check skipped due to python check failure",
                    )
                )
            else:
                try:
                    info = json.loads(py_exec.stdout)
                except json.JSONDecodeError:
                    info = {}
                actual_ver = str(info.get("version", ""))
                actual_exe = str(info.get("executable", ""))
                ver_ok = bool(actual_ver)
                ver_reason = None
                if ver_ok and config.python_constraint:
                    try:
                        spec = SpecifierSet(config.python_constraint)
                        if not spec.contains(Version(actual_ver), prereleases=True):
                            ver_ok = False
                            ver_reason = f"Python {actual_ver} does not satisfy {config.python_constraint}"
                    except (InvalidSpecifier, InvalidVersion) as exc:
                        ver_ok = False
                        ver_reason = f"Invalid python version/specifier: {exc}"
                checks.append(
                    CheckResult(
                        name="python_version",
                        status="PASSED" if ver_ok else "FAILED",
                        command=py_cmd,
                        exit_code=py_exec.exit_code,
                        duration_ms=_duration_ms(py_exec.duration),
                        observed={"version": actual_ver, "constraint": config.python_constraint},
                        log_ref=py_exec.log_ref,
                        reason=ver_reason,
                    )
                )
                exe_ok = actual_exe == VENV_PYTHON
                checks.append(
                    CheckResult(
                        name="interpreter",
                        status="PASSED" if exe_ok else "FAILED",
                        command=py_cmd,
                        exit_code=py_exec.exit_code,
                        duration_ms=_duration_ms(py_exec.duration),
                        observed={"executable": actual_exe, "expected": VENV_PYTHON},
                        log_ref=py_exec.log_ref,
                        reason=None if exe_ok else f"Unexpected interpreter: {actual_exe}",
                    )
                )

            # 2. Dependencies (pip check + declared runtime/test/protected requirements)
            pip_cmd = [VENV_PYTHON, "-I", "-m", "pip", "check"]
            pip_exec = executor.execute(container_id, pip_cmd, stage="verify_pip_check", timeout=60)
            declared_reqs = _extract_declared_requirements(environment_plan)
            dep_cmd = [VENV_PYTHON, "-I", "-c", _check_dependencies_script(declared_reqs)]
            dep_exec = executor.execute(container_id, dep_cmd, stage="verify_deps", timeout=60)
            dep_obs = {}
            try:
                dep_obs = json.loads(dep_exec.stdout) if dep_exec.stdout.strip() else {}
            except json.JSONDecodeError:
                dep_obs = {}
            if pip_exec.status in {"TIMEOUT", "UNKNOWN_OUTCOME"} or dep_exec.status in {
                "TIMEOUT",
                "UNKNOWN_OUTCOME",
            }:
                dep_status = "UNKNOWN"
                dep_reason = "Dependency verification timed out or unknown"
            elif pip_exec.status != "SUCCESS":
                dep_status = "FAILED"
                dep_reason = "pip check reported broken or conflicting dependencies"
            elif dep_exec.status != "SUCCESS":
                dep_status = "FAILED"
                dep_reason = (
                    f"Declared dependency check failed: missing={dep_obs.get('missing', [])}, "
                    f"mismatched={dep_obs.get('mismatched', [])}"
                )
            else:
                dep_status = "PASSED"
                dep_reason = None
            checks.append(
                CheckResult(
                    name="dependencies",
                    status=dep_status,
                    command=pip_cmd,
                    exit_code=dep_exec.exit_code if pip_exec.status == "SUCCESS" else pip_exec.exit_code,
                    duration_ms=_duration_ms(pip_exec.duration + dep_exec.duration),
                    observed={
                        "pip_check_status": pip_exec.status,
                        "declared_checked": len(declared_reqs),
                        **dep_obs,
                    },
                    log_ref=dep_exec.log_ref if pip_exec.status == "SUCCESS" else pip_exec.log_ref,
                    reason=dep_reason,
                )
            )

            # 3. Module imports
            if config.import_modules:
                imp_code = (
                    (
                        "import sys; sys.path.insert(0, '/workspace/repository'); "
                        if not environment_plan.install_project
                        else ""
                    )
                    + "import importlib; names = "
                    + json.dumps(config.import_modules)
                    + "; [importlib.import_module(name) for name in names]; print(names)"
                )
                imp_cmd = [VENV_PYTHON, "-I", "-c", imp_code]
                imp_exec = executor.execute(container_id, imp_cmd, stage="verify_imports", timeout=60)
                imp_status = (
                    "PASSED"
                    if imp_exec.status == "SUCCESS"
                    else ("UNKNOWN" if imp_exec.status in {"TIMEOUT", "UNKNOWN_OUTCOME"} else "FAILED")
                )
                checks.append(
                    CheckResult(
                        name="imports",
                        status=imp_status,
                        command=imp_cmd,
                        exit_code=imp_exec.exit_code,
                        duration_ms=_duration_ms(imp_exec.duration),
                        observed={"modules": config.import_modules},
                        log_ref=imp_exec.log_ref,
                        reason=None if imp_status == "PASSED" else f"Module import check {imp_exec.status}",
                    )
                )
            else:
                checks.append(
                    CheckResult(
                        name="imports",
                        status="PASSED",
                        observed={"modules": []},
                        reason="No import modules configured",
                    )
                )

            # 4. Source & test integrity + test command scope check
            scope_ok, scope_err = validate_test_command_scope(
                config.test_command, config, environment=test_environment
            )
            if not scope_ok:
                checks.append(
                    CheckResult(
                        name="integrity",
                        status="FAILED",
                        observed={"scope_error": scope_err},
                        reason=scope_err,
                    )
                )
            elif config.protected_files:
                int_cmd = [
                    VENV_PYTHON,
                    "-I",
                    "-c",
                    _check_integrity_script(config.protected_files, config.test_paths),
                ]
                int_exec = executor.execute(container_id, int_cmd, stage="verify_integrity", timeout=60)
                try:
                    int_obs = json.loads(int_exec.stdout) if int_exec.stdout.strip() else {}
                except json.JSONDecodeError:
                    int_obs = {}
                if int_exec.status in {"TIMEOUT", "UNKNOWN_OUTCOME"}:
                    int_status, int_reason = "UNKNOWN", "Integrity check timed out or unknown"
                elif int_exec.status != "SUCCESS":
                    int_status = "FAILED"
                    int_reason = (
                        f"Integrity mismatch: modified={int_obs.get('modified', [])}, "
                        f"missing={int_obs.get('missing', [])}, "
                        f"added_tests={int_obs.get('added_tests', [])}"
                    )
                else:
                    int_status, int_reason = "PASSED", None
                checks.append(
                    CheckResult(
                        name="integrity",
                        status=int_status,
                        command=int_cmd,
                        exit_code=int_exec.exit_code,
                        duration_ms=_duration_ms(int_exec.duration),
                        observed=int_obs,
                        log_ref=int_exec.log_ref,
                        reason=int_reason,
                    )
                )
            else:
                checks.append(
                    CheckResult(
                        name="integrity",
                        status="PASSED",
                        observed={"checked": 0, "scope_ok": True},
                    )
                )

            # 5. Test collection
            if not config.test_paths:
                checks.append(
                    CheckResult(
                        name="test_collection",
                        status="FAILED",
                        observed={"collected": 0},
                        reason="No test_paths configured in VerificationConfig",
                    )
                )
                checks.append(
                    CheckResult(
                        name="test_execution",
                        status="FAILED",
                        reason="Skipped because no test_paths are configured",
                    )
                )
                test_summary = {"collected": 0, "parsed": False}
            else:
                collect_cmd = [
                    VENV_PYTHON,
                    "-I",
                    "-m",
                    "pytest",
                    "--collect-only",
                    "-q",
                    "-p",
                    "no:cacheprovider",
                    "--",
                    *config.test_paths,
                ]
                col_exec = executor.execute(
                    container_id,
                    collect_cmd,
                    stage="verify_collect",
                    timeout=min(config.test_timeout_s, 120),
                )
                collected = _parse_collected_count(col_exec.stdout, col_exec.stderr)
                if col_exec.status in {"TIMEOUT", "UNKNOWN_OUTCOME"}:
                    col_status, col_reason = "UNKNOWN", f"Test collection {col_exec.status}"
                elif col_exec.status != "SUCCESS" or collected <= 0:
                    col_status = "FAILED"
                    col_reason = (
                        "No tests collected"
                        if collected <= 0
                        else f"pytest --collect-only exited with {col_exec.exit_code}"
                    )
                else:
                    col_status, col_reason = "PASSED", None
                checks.append(
                    CheckResult(
                        name="test_collection",
                        status=col_status,
                        command=collect_cmd,
                        exit_code=col_exec.exit_code,
                        duration_ms=_duration_ms(col_exec.duration),
                        observed={"collected": collected},
                        log_ref=col_exec.log_ref,
                        reason=col_reason,
                    )
                )
                test_summary["collected"] = collected

                # 6. Test execution with JUnit XML
                if col_status != "PASSED":
                    checks.append(
                        CheckResult(
                            name="test_execution",
                            status="UNKNOWN" if col_status == "UNKNOWN" else "FAILED",
                            reason="Test execution skipped because test collection did not pass",
                        )
                    )
                else:
                    junit_container_path = "/tmp/repoready_pytest.xml"
                    run_cmd = list(config.test_command)
                    sep_index = run_cmd.index("--") if "--" in run_cmd else len(run_cmd)
                    run_cmd = (
                        run_cmd[:sep_index] + [f"--junitxml={junit_container_path}"] + run_cmd[sep_index:]
                    )
                    run_exec = executor.execute(
                        container_id,
                        run_cmd,
                        stage="verify_pytest",
                        timeout=config.test_timeout_s,
                        environment=test_environment,
                    )
                    xml_bytes = None
                    if run_exec.status not in {"TIMEOUT", "UNKNOWN_OUTCOME"} and hasattr(
                        executor, "read_file_from_container"
                    ):
                        xml_bytes = executor.read_file_from_container(container_id, junit_container_path)
                    if xml_bytes:
                        (output_dir / "pytest.xml").write_bytes(xml_bytes)
                    parsed = parse_junit_xml(xml_bytes)
                    test_summary.update(parsed)
                    test_summary["exit_code"] = run_exec.exit_code
                    test_summary["command"] = run_cmd

                    if run_exec.status in {"TIMEOUT", "UNKNOWN_OUTCOME"}:
                        ex_status = "UNKNOWN"
                        ex_reason = f"pytest execution {run_exec.status}"
                    elif not parsed.get("parsed"):
                        ex_status = "UNKNOWN"
                        ex_reason = parsed.get("error") or "Missing JUnit XML report"
                    elif (
                        run_exec.exit_code == 0
                        and parsed["failures"] == 0
                        and parsed["errors"] == 0
                        and parsed["passed"] > 0
                    ):
                        ex_status = "PASSED"
                        ex_reason = None
                    else:
                        ex_status = "FAILED"
                        ex_reason = (
                            f"pytest exited {run_exec.exit_code}: "
                            f"passed={parsed['passed']}, failures={parsed['failures']}, "
                            f"errors={parsed['errors']}, skipped={parsed['skipped']}"
                        )
                    checks.append(
                        CheckResult(
                            name="test_execution",
                            status=ex_status,
                            command=run_cmd,
                            exit_code=run_exec.exit_code,
                            duration_ms=_duration_ms(run_exec.duration),
                            observed=dict(test_summary),
                            log_ref=run_exec.log_ref,
                            reason=ex_reason,
                        )
                    )
        except DockerOperationError as exc:
            checks.append(
                CheckResult(
                    name="docker_verification",
                    status="UNKNOWN",
                    reason=str(exc),
                )
            )
        finally:
            if container_id is not None:
                pending = set(getattr(executor, "cleanup_pending", [container_id]))
                if container_id in pending:
                    executor.remove(container_id)
            if owns_executor:
                executor.close()

        return self._finalize(
            profile.commit_sha,
            build_result.image_id,
            plan_hash,
            cfg_hash,
            checks,
            test_summary,
            config,
            output_dir,
        )

    def _finalize(
        self,
        commit_sha: str,
        image_id: str | None,
        plan_hash: str,
        cfg_hash: str,
        checks: list[CheckResult],
        test_summary: dict,
        config: VerificationConfig,
        output_dir: Path,
    ) -> VerificationReport:
        readiness, blockers, limitations = evaluate_readiness(checks, test_summary, config)
        report = VerificationReport(
            commit_sha=commit_sha,
            image_id=image_id,
            environment_plan_hash=plan_hash,
            verification_config_hash=cfg_hash,
            readiness=readiness,
            checks=checks,
            test_summary=test_summary,
            blockers=blockers,
            limitations=limitations,
        )
        (output_dir / "verification_config.json").write_text(
            json.dumps(config.model_dump(mode="json"), indent=2) + "\n", encoding="utf-8"
        )
        (output_dir / "verification_report.json").write_text(
            json.dumps(report.model_dump(mode="json"), indent=2) + "\n", encoding="utf-8"
        )
        (output_dir / "readiness_report.md").write_text(render_readiness_markdown(report), encoding="utf-8")
        evidence_line = {
            "timestamp": datetime.now(UTC).isoformat(),
            "commit_sha": commit_sha,
            "image_id": image_id,
            "environment_plan_hash": plan_hash,
            "verification_config_hash": cfg_hash,
            "readiness": readiness,
            "checks": [
                {
                    "name": c.name,
                    "status": c.status,
                    "exit_code": c.exit_code,
                    "duration_ms": c.duration_ms,
                    "log_ref": c.log_ref,
                }
                for c in checks
            ],
        }
        with (output_dir / "evidence.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(evidence_line, ensure_ascii=False) + "\n")
        return report


def verify_run_directory(
    run_dir: Path,
    *,
    output_dir: Path | None = None,
    executor: DockerExecutor | None = None,
    required_services: list[str] | None = None,
    test_timeout_s: int | None = None,
) -> VerificationReport:
    """Load saved artifacts from a build/recovery directory and run IndependentVerifier."""
    run_dir = Path(run_dir).resolve()
    profile_path = run_dir / "repository_profile.json"
    plan_path = run_dir / "environment_plan.json"
    build_path = run_dir / "build_result.json"
    recovery_path = run_dir / "recovery_report.json"

    if (
        not (profile_path.is_file() and plan_path.is_file() and build_path.is_file())
        and recovery_path.is_file()
    ):
        rec = json.loads(recovery_path.read_text(encoding="utf-8"))
        final_artifact = rec.get("final_artifact")
        if final_artifact and Path(final_artifact).is_dir():
            run_dir = Path(final_artifact).resolve()
            profile_path = run_dir / "repository_profile.json"
            plan_path = run_dir / "environment_plan.json"
            build_path = run_dir / "build_result.json"

    if not (profile_path.is_file() and plan_path.is_file() and build_path.is_file()):
        raise ValueError(
            f"Run directory must contain repository_profile.json, environment_plan.json, "
            f"and build_result.json: {run_dir}"
        )

    profile = RepositoryProfile.model_validate_json(profile_path.read_text(encoding="utf-8"))
    plan = EnvironmentPlan.model_validate_json(plan_path.read_text(encoding="utf-8"))
    build_result = BuildResult.model_validate_json(build_path.read_text(encoding="utf-8"))

    cfg_path = run_dir / "verification_config.json"
    if cfg_path.is_file():
        config = VerificationConfig.model_validate_json(cfg_path.read_text(encoding="utf-8"))
    else:
        snapshot = None
        manifest_path = run_dir / "source_manifest.json"
        if manifest_path.is_file() and Path(profile.work_dir).is_dir():
            snapshot = RepositorySnapshot(
                Path(profile.work_dir),
                profile.repository_source,
                profile.repository_url,
                profile.commit_sha,
                profile.requested_ref,
                tuple(json.loads(manifest_path.read_text(encoding="utf-8"))),
            )
        config = build_verification_config(
            profile,
            plan,
            snapshot,
            test_timeout_s=test_timeout_s or 120,
            required_services=required_services,
        )

    if required_services:
        config = config.model_copy(
            update={"required_services": list(dict.fromkeys([*config.required_services, *required_services]))}
        )
    if test_timeout_s is not None:
        config = config.model_copy(update={"test_timeout_s": test_timeout_s})

    return IndependentVerifier().verify(
        profile,
        plan,
        build_result,
        config,
        output_dir=output_dir or run_dir,
        executor=executor,
    )
