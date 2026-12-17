"""Bounded, sanitized execution evidence and conservative failure hints.

Categories are starting points for investigation, not claims about root cause.
Only explicitly recorded logs may be read; source repositories are never consulted.
"""

from __future__ import annotations

import errno
import hashlib
import json
import os
import re
import stat
from collections import deque
from pathlib import Path
from typing import Literal

from packaging.requirements import InvalidRequirement, Requirement
from packaging.utils import canonicalize_name
from pydantic import Field

from .environment import BuildResult, EnvironmentPlan
from .paths import redact_text
from .schemas import Record

FailureCategory = Literal[
    "PYTHON_VERSION",
    "SYSTEM_DEPENDENCY",
    "BUILD_DEPENDENCY",
    "BUILD_ISOLATION",
    "BUILD_ENVIRONMENT",
    "PYTHON_DEPENDENCY",
    "INSTALLATION",
    "COMMAND",
    "NETWORK",
    "EXTERNAL_SERVICE",
    "SOURCE_CODE",
    "UNKNOWN",
]
_MAX_EXCERPT = 12_000
_MAX_LOG_BYTES = 128 * 1024 * 1024
_ERROR_LINE = re.compile(
    rb"error|exception|traceback|fatal|not found|no such|requires[^\r\n]{0,160}python|"
    rb"unable to|failed|refused|timed out|deadline|denied|read.only|unsupported",
    re.I,
)
_ERROR_TEXT = re.compile(_ERROR_LINE.pattern.decode(), re.I)
_ANSI = re.compile(r"\x1b(?:\][^\x07\x1b]*(?:\x07|\x1b\\)|\[[0-?]*[ -/]*[@-~]|[@-_])")
_PROVENANCE = {
    "schema_version",
    "mode",
    "assumptions",
    "selection_basis",
    "source_refs",
    "prompt_version",
    "model_name",
    "agent_limits",
    "structured_output",
    "proposed_fields",
    "agent_result",
}
_SET_FIELDS = {
    "runtime_dependencies",
    "build_dependencies",
    "test_dependencies",
    "constraints",
    "build_constraints",
    "system_packages",
    "import_targets",
    "test_directories",
}


class FailureReport(Record):
    category: FailureCategory
    stage: str | None = None
    excerpt: str = Field(max_length=_MAX_EXCERPT)
    missing_modules: list[str] = Field(default_factory=list)
    packages: list[str] = Field(default_factory=list)
    evidence_refs: list[str] = Field(default_factory=list)
    fingerprint: str
    error_fingerprint: str


def _sanitize(text: str) -> str:
    # Strip escape sequences before redaction so colored credential fragments join.
    text = _ANSI.sub("", text)
    text = re.sub(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]", "", text)
    text = redact_text(text)
    text = re.sub(
        r"(?i)(\b(?:[a-z][a-z0-9]{0,63}[_-]){0,8}"
        r"(?:api[_-]?key|password|passwd|access[_-]?token|auth[_-]?token|"
        r"client[_-]?secret|token|secret)\b\s*[:=]\s*)([^\s\"'&,;]+)",
        r"\1[REDACTED]",
        text,
    )
    text = re.sub(r"(?i)(\b(?:authorization|proxy-authorization)\s*:\s*)[^\r\n]+", r"\1[REDACTED]", text)
    return text


def _excerpt(text: str, limit: int) -> str:
    text = _sanitize(text)
    if len(text) <= limit:
        return text
    # Keep causal error lines even when verbose progress dominates the tail.
    selected = []
    remaining = limit // 2
    for line in text.splitlines():
        if _ERROR_TEXT.search(line):
            line = line[:remaining]
            selected.append(line)
            remaining -= len(line) + 1
            if remaining <= 0:
                break
    prefix = "\n".join(selected)
    marker = "\n[...truncated...]\n"
    if len(marker) + len(prefix) >= limit:
        return (prefix + marker)[:limit]
    return prefix + marker + text[-(limit - len(prefix) - len(marker)) :]


def _recorded_log(log_ref: str, artifact_dir: Path):
    """Open a regular file with directory descriptors; never follow path links."""
    root = Path(os.path.abspath(artifact_dir))
    recorded = Path(log_ref)
    if ".." in recorded.parts or "\x00" in log_ref:
        raise ValueError("Unsafe recorded log path")
    try:
        relative = recorded.relative_to(root) if recorded.is_absolute() else recorded
    except ValueError:
        raise ValueError("Unsafe recorded log path") from None
    if not relative.parts or any(part in {".", ".."} for part in relative.parts):
        raise ValueError("Unsafe recorded log path")
    descriptors = []
    try:
        directory_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
        descriptors.append(os.open(root, directory_flags))
        for part in relative.parts[:-1]:
            descriptors.append(os.open(part, directory_flags, dir_fd=descriptors[-1]))
        descriptor = os.open(
            relative.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=descriptors[-1]
        )
        if not stat.S_ISREG(os.fstat(descriptor).st_mode):
            os.close(descriptor)
            raise ValueError("Unsafe recorded log file")
        return os.fdopen(descriptor, "rb")
    except OSError as exc:
        if exc.errno in {errno.ELOOP, errno.ENOTDIR}:
            raise ValueError("Unsafe recorded log path") from None
        raise
    finally:
        for descriptor in reversed(descriptors):
            os.close(descriptor)


def _log_excerpt(stream, limit: int) -> str:
    size = os.fstat(stream.fileno()).st_size
    tail_bytes = min(size, max(limit * 4, 4096))
    stream.seek(size - tail_bytes)
    tail = stream.read(tail_bytes).decode("utf-8", errors="replace")
    if size <= tail_bytes:
        return _excerpt(tail, limit)
    # The first fragment may begin inside a credential whose label was cut off.
    # Scanned error lines below still preserve evidence from that physical line.
    tail = tail.partition("\n")[2]
    # Scan at most 128 MiB in bounded chunks, retaining a bounded set of error lines.
    stream.seek(0)
    budget = min(size - tail_bytes, _MAX_LOG_BYTES - tail_bytes)
    errors: deque[str] = deque()
    chars = 0
    while budget > 0:
        chunk = stream.readline(min(budget, 64 * 1024))
        if not chunk:
            break
        budget -= len(chunk)
        if _ERROR_LINE.search(chunk):
            line = _sanitize(chunk.decode("utf-8", errors="replace"))[: limit // 2]
            errors.append(line)
            chars += len(line)
            while len(errors) > 1 and chars > limit // 2:
                chars -= len(errors.popleft())
    return _excerpt("\n".join(errors) + "\n[...log tail...]\n" + tail, limit)


def read_build_log(
    result: BuildResult,
    artifact_dir: Path,
    index: int = 0,
    tail: int = _MAX_EXCERPT,
) -> dict:
    """Read one recorded log, falling back to captured output when unavailable.

    Unsafe paths raise ValueError; missing/unreadable recorded files use the SDK
    output. Returned references are stable IDs, never host filesystem paths.
    """
    if isinstance(tail, bool) or not isinstance(tail, int) or not 1 <= tail <= _MAX_EXCERPT:
        raise ValueError("Log excerpt limit must be between 1 and 12000")
    if isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < len(result.executions):
        raise ValueError("Unknown execution index")
    execution = result.executions[index]
    text, log_ref = None, None
    if execution.log_ref:
        try:
            with _recorded_log(execution.log_ref, artifact_dir) as stream:
                text = _log_excerpt(stream, tail)
            log_ref = "log:" + _sanitize(Path(execution.log_ref).name)
        except OSError:
            pass
    if text is None:
        # Bound captured output before expensive processing too.
        text = _excerpt("\n".join(s for s in [execution.stdout, execution.stderr] if s), tail)
    return {"text": text, "log_ref": log_ref, "evidence_ref": f"execution:{index}"}


def _digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def plan_fingerprint(plan: EnvironmentPlan) -> str:
    """Digest execution semantics; new explanations do not constitute progress."""
    semantics = plan.model_dump(mode="json", exclude=_PROVENANCE)
    for name in _SET_FIELDS & semantics.keys():
        values = semantics[name]
        if name.endswith("dependencies") or name.endswith("constraints"):
            normalized = []
            for value in values:
                try:
                    requirement = Requirement(value)
                    requirement.name = canonicalize_name(requirement.name)
                    requirement.extras = {canonicalize_name(extra) for extra in requirement.extras}
                    normalized.append(str(requirement))
                except InvalidRequirement:
                    normalized.append(value)
            values = normalized
        semantics[name] = sorted(set(values))
    return _digest(semantics)


def _normalize_error(text: str) -> str:
    text = re.sub(r"\b[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}\b", "<uuid>", text, flags=re.I)
    text = re.sub(
        r"/tmp/(pip-(?:build-env|install|req-build|modern-metadata|ephem-wheel-cache|unpack|"
        r"build-tracker|wheel)-)[A-Za-z0-9_-]+",
        r"/tmp/\1<id>",
        text,
    )
    text = re.sub(r"\b\d+(?:\.\d+)?\s*(?:ms|seconds?|secs?|s)\b", "<duration>", text)
    text = re.sub(r"\b\d{4}-\d\d-\d\d[T ][\d:.]+(?:Z|[+-]\d\d:\d\d)?", "<timestamp>", text)
    lines = [line.strip() for line in text.splitlines() if _ERROR_TEXT.search(line)]
    return "\n".join(dict.fromkeys(lines or [text.strip()]))


def _hint(text: str, stage: str | None) -> tuple[FailureCategory, list[str], list[str]]:
    lower = text.lower()
    # These errors concern execution authority/state, not missing dependencies.
    if stage in {"validation", "docker", "bootstrap", "image", "commit", "cleanup"} or re.search(
        r"read.only file system|permission(?:error| denied)|docker daemon|docker\.sock|"
        r"operation not permitted|daemon outcome is unknown|unknown.outcome",
        lower,
    ):
        return "UNKNOWN", [], []
    if re.search(
        r"requires a different python|requires-python\s*[:=]|unsupported python version|"
        r"python version .{0,80}(?:not supported|incompatible)|"
        r"python\s*[><=!~]+\s*3\.\d+.*(?:required|requires)",
        lower,
    ):
        return "PYTHON_VERSION", [], []
    if re.search(
        r"setuptools[-_]scm.*(?:unable to detect|cannot detect|version.*(?:missing|unknown))", lower
    ):
        return "BUILD_ENVIRONMENT", [], []
    if stage in {"build", "project"} and re.search(
        r"(?:required |missing )?environment variable\s+['\"]?[a-z_]\w*['\"]?"
        r"\s+(?:is )?(?:not set|missing|required)",
        lower,
    ):
        return "BUILD_ENVIRONMENT", [], []
    if re.search(r"(?:build backend|backend).*(?:does not support|unsupported).*build isolation", lower):
        return "BUILD_ISOLATION", [], []
    if re.search(
        r"(?:operationalerror|redis\.exceptions|pymongo\.errors|localhost.*(?:5432|6379|3306))", lower
    ) and ("connection refused" in lower or "could not connect" in lower or "connection to server" in lower):
        return "EXTERNAL_SERVICE", [], []
    if re.search(
        r"(?:https?connectionpool|https?://|pypi|download|fetch|index).{0,300}"
        r"(?:timed out|timeout|connection refused|temporary failure|name resolution|network is unreachable)|"
        r"(?:connectionerror|readtimeouterror|connecttimeouterror|temporary failure in name resolution|"
        r"network is unreachable|could not resolve host)|"
        r"(?:http(?:error)?|status(?: code)?|response)[^\n]{0,40}\b5\d\d\b",
        lower,
    ):
        return "NETWORK", [], []
    headers = {
        "ffi.h": "libffi-dev",
        "openssl/ssl.h": "libssl-dev",
        "libxml/parser.h": "libxml2-dev",
        "libxslt/xslt.h": "libxslt1-dev",
        "jpeglib.h": "libjpeg-dev",
        "zlib.h": "zlib1g-dev",
    }
    header = re.search(r"fatal error:\s*([\w./-]+):\s*(?:no such file|file not found)", lower)
    if header:
        return "SYSTEM_DEPENDENCY", [], [headers[header[1]]] if header[1] in headers else []
    compiler = re.search(
        r"(?:command\s+['\"]?|/bin/|\b)(gcc|g\+\+|cc|gfortran|cmake|pkg-config|ninja)"
        r"['\"]?(?:\s+failed:)?(?:\s*:\s*|\s+)(?:no such file|not found)",
        lower,
    )
    if compiler:
        package = {
            "gcc": "build-essential",
            "g++": "build-essential",
            "cc": "build-essential",
            "ninja": "ninja-build",
        }.get(compiler[1], compiler[1])
        return "SYSTEM_DEPENDENCY", [], [package]
    modules = sorted(
        set(
            re.findall(
                r"(?:ModuleNotFoundError:\s*)?No module named ['\"]([A-Za-z_]\w*)(?:\.\w+)*['\"]",
                text,
            )
        )
    )
    if modules:
        build_context = stage in {"build", "project"} or re.search(
            r"getting requirements to build|preparing metadata|building wheel|build backend|"
            r"pip-build-env-|setup\.py",
            lower,
        )
        return ("BUILD_DEPENDENCY" if build_context else "PYTHON_DEPENDENCY"), modules, modules.copy()
    missing_requirements = sorted(
        set(
            re.findall(
                r"\brequires ([a-zA-Z0-9][a-zA-Z0-9._-]*), which is not installed",
                text,
            )
        )
    )
    if missing_requirements:
        return "PYTHON_DEPENDENCY", [], missing_requirements
    if re.search(
        r"directory .{0,200} is not installable|neither ['\"]setup\.py['\"] nor|"
        r"no matching distribution found|resolutionimpossible",
        lower,
    ):
        return "INSTALLATION", [], []
    if re.search(
        r"can't open file|(?:chdir|working directory).*(?:no such file|not found)|"
        r"(?:bash|sh):.*command not found",
        lower,
    ):
        return "COMMAND", [], []
    if re.search(r"\b(?:SyntaxError|IndentationError):", text) or (
        (stage in {"imports", "pytest_collect"} or (stage or "").startswith("test_"))
        and re.search(
            r"\b(?:ValueError|TypeError|AssertionError|AttributeError|NameError|ZeroDivisionError):", text
        )
    ):
        return "SOURCE_CODE", [], []
    return "UNKNOWN", [], []


def classify_failure(result: BuildResult, artifact_dir: Path, plan: EnvironmentPlan) -> FailureReport:
    """Extract bounded failure evidence and produce reproducible diagnostic hints."""
    failed_indices = [i for i, execution in enumerate(result.executions) if execution.status != "SUCCESS"]
    index = next((i for i in failed_indices if result.executions[i].stage == result.failure_stage), None)
    if index is None and failed_indices:
        index = failed_indices[-1]
    stage = result.failure_stage or (result.executions[index].stage if index is not None else None)
    refs = []
    parts = [result.error or ""]
    if index is not None:
        try:
            evidence = read_build_log(result, artifact_dir, index)
        except ValueError:
            execution = result.executions[index]
            evidence = {
                "text": _excerpt(execution.stdout + "\n" + execution.stderr, _MAX_EXCERPT),
                "log_ref": None,
                "evidence_ref": f"execution:{index}",
            }
        parts.append(evidence["text"])
        refs.append(evidence["evidence_ref"])
        if evidence["log_ref"]:
            refs.append(evidence["log_ref"])
    excerpt = _excerpt("\n".join(p for p in parts if p), _MAX_EXCERPT)
    category, modules, packages = _hint(excerpt, stage)
    if (
        result.status == "TIMEOUT"
        and stage in {"build", "runtime", "test", "pip_bootstrap"}
        and index is not None
        and result.executions[index].command
        and any("pip" in token for token in result.executions[index].command)
    ):
        category, modules, packages = "NETWORK", [], []
    unsafe = (
        result.status == "UNKNOWN_OUTCOME"
        or bool(result.cleanup_pending)
        or any(item.status == "UNKNOWN_OUTCOME" for item in result.executions)
    )
    if unsafe or result.status in {"SUCCESS", "DENIED"}:
        category, modules, packages = "UNKNOWN", [], []
    stage = _sanitize(stage)[:300] if stage is not None else None
    error_digest = _digest(
        {
            "category": category,
            "error": _normalize_error(excerpt),
            "stage": stage,
            "modules": modules,
            "packages": packages,
        }
    )
    return FailureReport(
        category=category,
        stage=stage,
        excerpt=excerpt,
        missing_modules=modules,
        packages=packages,
        evidence_refs=refs,
        error_fingerprint=error_digest,
        fingerprint=_digest({"error": error_digest, "plan": plan_fingerprint(plan)}),
    )
