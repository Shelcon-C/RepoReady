"""Phase 02 contracts and deterministic execution policy."""

from __future__ import annotations

import hashlib
import ipaddress
import json
import re
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

from packaging.requirements import Requirement
from packaging.version import Version
from pydantic import Field, model_validator

from .package_policy import compatible_minor, validate_package_inputs
from .schemas import AgentResult, ExecutionResult, Record, SourceReference

PYTHON_VERSIONS = ("3.12", "3.11", "3.10", "3.13")
SYSTEM_PACKAGES = frozenset(
    {
        "build-essential",
        "gcc",
        "g++",
        "gfortran",
        "pkg-config",
        "libffi-dev",
        "libssl-dev",
        "libxml2-dev",
        "libxslt1-dev",
        "libjpeg-dev",
        "zlib1g-dev",
        "libopenblas-dev",
        "liblapack-dev",
        "git",
        "cmake",
        "ninja-build",
    }
)
BUILD_VARIABLES = frozenset(
    {
        "CFLAGS",
        "CXXFLAGS",
        "CPPFLAGS",
        "LDFLAGS",
        "NPY_NUM_BUILD_JOBS",
        "MAX_JOBS",
        "SETUPTOOLS_SCM_PRETEND_VERSION",
    }
)
Step = Literal["venv", "build", "runtime", "project", "test"]
STEPS = ["venv", "build", "runtime", "project", "test"]
VENV_PYTHON = "/workspace/state/venv/bin/python"


class EnvironmentPlan(Record):
    schema_version: str = "1.0"
    commit_sha: str = Field(pattern=r"^(?:[0-9a-f]{40}|[0-9a-f]{64})$")
    snapshot_digest: str = Field(pattern=r"^[0-9a-f]{64}$")
    mode: Literal["static", "agent"] = "static"
    python_version: str
    base_image: str
    package_manager: Literal["pip"] = "pip"
    runtime_dependencies: list[str] = Field(default_factory=list, max_length=1000)
    build_dependencies: list[str] = Field(default_factory=list, max_length=1000)
    test_dependencies: list[str] = Field(default_factory=list, max_length=1000)
    constraints: list[str] = Field(default_factory=list, max_length=1000)
    build_constraints: list[str] = Field(default_factory=list, max_length=100)
    protected_requirements: list[str] = Field(default_factory=list, max_length=3000)
    install_config: dict[str, bool] = Field(default_factory=dict)
    install_strategy: Literal["normal", "wheel"] = "normal"
    pip_index_url: str | None = None
    pip_extra_index_url: str | None = None
    pip_trusted_host: str | None = None
    pip_cache_dir: str | None = None
    pip_cache_mode: Literal["disabled", "read_only"] = "disabled"
    build_backend: str | None = None
    system_packages: list[str] = Field(default_factory=list, max_length=30)
    build_environment: dict[str, str] = Field(default_factory=dict)
    build_isolation: bool = True
    install_steps: list[Step] = Field(default_factory=lambda: STEPS.copy())
    install_project: bool = True
    working_directory: str = "/workspace/repository"
    import_targets: list[str] = Field(default_factory=list, max_length=8)
    test_directories: list[str] = Field(default_factory=list, max_length=30)
    test_commands: list[list[str]] = Field(default_factory=list, max_length=8)
    assumptions: list[str] = Field(default_factory=list, max_length=100)
    selection_basis: dict[str, str] = Field(default_factory=dict)
    source_refs: list[SourceReference] = Field(default_factory=list)
    prompt_version: str | None = None
    model_name: str | None = None
    agent_limits: dict[str, int | float] = Field(default_factory=dict)
    structured_output: bool = False
    proposed_fields: list[str] = Field(default_factory=list)
    agent_result: AgentResult | None = None

    @model_validator(mode="after")
    def cache_policy(self):
        object.__setattr__(self, "pip_cache_mode", "read_only" if self.pip_cache_dir else "disabled")
        return self


class BuildExecutionResult(ExecutionResult):
    status: Literal["SUCCESS", "FAILED", "TIMEOUT", "DENIED", "UNKNOWN_OUTCOME"]
    command: list[str] = Field(default_factory=list)
    stage: str


class BuildResult(Record):
    task_id: str
    commit_sha: str
    snapshot_digest: str
    plan_digest: str
    verification_config_hash: str | None = None
    status: Literal["SUCCESS", "FAILED", "TIMEOUT", "DENIED", "UNKNOWN_OUTCOME"]
    failure_stage: str | None = None
    error: str | None = None
    image_id: str | None = None
    base_image_id: str | None = None
    image_digests: list[str] = Field(default_factory=list)
    cleanup_pending: list[str] = Field(default_factory=list)
    executions: list[BuildExecutionResult] = Field(default_factory=list)
    readiness: Literal["NOT_VERIFIED"] = "NOT_VERIFIED"
    duration: float = 0
    execution_config: dict = Field(default_factory=dict)


def snapshot_digest(snapshot):
    digest = hashlib.sha256()
    for path in sorted(snapshot.files):
        target = snapshot.root / path
        if target.is_symlink() or not target.resolve().is_relative_to(snapshot.root.resolve()):
            raise ValueError("Unsafe snapshot path")
        digest.update(path.encode() + b"\0")
        digest.update(b"x" if target.stat().st_mode & 0o111 else b"-")
        with target.open("rb") as stream:
            digest.update(hashlib.sha256(stream.read(snapshot.max_file_bytes + 1)).digest())
    return digest.hexdigest()


def validate_requirement(value):
    if not isinstance(value, str) or len(value) > 1000 or any(c in value for c in "\r\n\0"):
        raise ValueError("Invalid dependency declaration")
    requirement = Requirement(value)
    if requirement.url:
        raise ValueError("URL, VCS and local dependencies are unsupported")
    return requirement


_FORBIDDEN_IMPORT_TOP_LEVELS = frozenset(
    {"docs", "docs_src", "scripts", "setup", "conftest", "test", "tests"}
)


def is_valid_import_target(name: str) -> bool:
    """Reject empty, non-identifier, dunder (__init__, __main__), or non-package import targets."""
    if not isinstance(name, str) or not name:
        return False
    parts = name.split(".")
    if parts[0] in _FORBIDDEN_IMPORT_TOP_LEVELS:
        return False
    return all(part.isidentifier() and not (part.startswith("__") and part.endswith("__")) for part in parts)


def validate_plan(plan, profile, snapshot):
    """Revalidate mutable values and bind them to the exact snapshot before Docker."""
    plan = EnvironmentPlan.model_validate(plan.model_dump())
    validate_download_config(plan)
    if plan.commit_sha != profile.commit_sha or plan.commit_sha != snapshot.commit_sha:
        raise ValueError("Plan Commit does not match repository")
    if plan.snapshot_digest != snapshot_digest(snapshot):
        raise ValueError("Plan snapshot digest does not match snapshot")
    if plan.python_version not in PYTHON_VERSIONS:
        raise ValueError("Unsupported Python version")
    if plan.base_image != f"python:{plan.python_version}-slim-bookworm":
        raise ValueError("Unsupported base image")
    if not compatible_minor(plan.python_version, profile.python_requires):
        raise ValueError("Python version violates repository constraint")
    validate_package_inputs(snapshot, validate_requirement)
    for values in (
        plan.runtime_dependencies,
        plan.build_dependencies,
        plan.test_dependencies,
        plan.constraints,
        plan.build_constraints,
        plan.protected_requirements,
    ):
        for value in values:
            validate_requirement(value)
    if set(plan.system_packages) - SYSTEM_PACKAGES:
        raise ValueError("Unsupported system package")
    for key, value in plan.build_environment.items():
        if key not in BUILD_VARIABLES or not re.fullmatch(r"[-A-Za-z0-9_., =+/]*", value) or len(value) > 300:
            raise ValueError("Unsupported build environment variable")
        if key == "SETUPTOOLS_SCM_PRETEND_VERSION":
            Version(value)
    if set(plan.install_config) - {"prefer_binary", "no_cache"}:
        raise ValueError("Unsupported installation configuration")
    for target in plan.import_targets:
        if not is_valid_import_target(target):
            raise ValueError(f"Unsupported or illegal import target: {target}")
    if plan.working_directory != "/workspace/repository":
        raise ValueError("Working directory must be the task repository")
    if (
        len(plan.install_steps) != len(STEPS)
        or set(plan.install_steps) != set(STEPS)
        or plan.install_steps[0] != "venv"
    ):
        raise ValueError("Unsupported installation order")
    if not plan.build_isolation and plan.install_steps.index("build") > plan.install_steps.index("project"):
        raise ValueError("Build prerequisites must precede non-isolated project installation")
    if not plan.build_isolation and plan.install_project and not plan.build_dependencies:
        raise ValueError("Disabling build isolation requires declared build dependencies")
    available = {m.module_name for m in profile.module_map}
    for target in plan.import_targets:
        if not re.fullmatch(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*", target) or target not in available:
            raise ValueError("Import target must be a statically discovered module")
    if not set(plan.test_directories).issubset(profile.test_directories):
        raise ValueError("Unknown test directory")
    allowed_tests = [[VENV_PYTHON, "-I", "-m", "pytest", "-q", "--", *plan.test_directories]]
    if any(command not in allowed_tests for command in plan.test_commands):
        raise ValueError("Unsupported basic test command")
    for ref in plan.source_refs:
        lines = snapshot.read(ref.path).splitlines()
        if (ref.line_end or ref.line_start or 0) > len(lines):
            raise ValueError("Plan source reference outside file")
    if not plan.source_refs:
        raise ValueError("Plan requires source evidence")
    return plan


def validate_download_config(plan):
    hosts = set()
    for value in (plan.pip_index_url, plan.pip_extra_index_url):
        if value is None:
            continue
        parsed = urlsplit(value)
        if (
            any(char.isspace() or ord(char) < 32 for char in value)
            or parsed.scheme != "https"
            or not parsed.hostname
            or parsed.username
            or parsed.password
            or parsed.query
            or parsed.fragment
            or parsed.port not in (None, 443)
            or not re.fullmatch(r"/(?:[A-Za-z0-9._-]+/)*simple/?", parsed.path)
        ):
            raise ValueError("Pip index must be an HTTPS /simple URL without credentials, query or fragment")
        host = parsed.hostname
        if (
            len(host) > 253
            or "." not in host
            or any(
                not re.fullmatch(r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?", label)
                for label in host.split(".")
            )
        ):
            raise ValueError("Invalid index hostname")
        try:
            ipaddress.ip_address(host)
        except ValueError:
            pass
        else:
            raise ValueError("Pip index must use a DNS hostname")
        hosts.add(host.lower())
    if plan.pip_trusted_host is not None and plan.pip_trusted_host.lower() not in hosts:
        raise ValueError("Trusted host must exactly match an explicitly configured index hostname")
    if plan.pip_cache_dir:
        cache = Path(plan.pip_cache_dir)
        if (
            not cache.is_absolute()
            or cache.is_symlink()
            or cache.name != "repoready-pip-cache"
            or any(p.is_symlink() for p in cache.parents)
        ):
            raise ValueError(
                "Cache must be a dedicated absolute repoready-pip-cache directory without symlinks"
            )
        if cache.exists() and not cache.is_dir():
            raise ValueError("Cache must be a directory")


def pip_download_arguments(plan):
    arguments = []
    for flag, value in (
        ("--index-url", plan.pip_index_url),
        ("--extra-index-url", plan.pip_extra_index_url),
        ("--trusted-host", plan.pip_trusted_host),
    ):
        if value:
            arguments.extend([flag, value])
    if plan.pip_cache_dir:
        arguments.extend(
            ["--cache-dir", "/workspace/state/pip-cache", "--find-links", "/workspace/pip-cache/wheels"]
        )
    return arguments


def installation_commands(plan):
    commands = [
        ("venv", ["/usr/local/bin/python", "-I", "-m", "venv", "/workspace/state/venv"], "10001:10001")
    ]
    if plan.pip_cache_dir:
        seed_script = """import pathlib,shutil
source=pathlib.Path('/workspace/pip-cache')
target=pathlib.Path('/workspace/state/pip-cache')
target.mkdir(parents=True,exist_ok=True)
total=0
for count,item in enumerate(source.rglob('*'),1):
    if count>20000: raise ValueError('Cache seed exceeds 20000 entries')
    if item.is_symlink(): raise ValueError('Cache symlinks are forbidden')
    if item.is_file():
        total+=item.stat().st_size
        if total>256*1024*1024: raise ValueError('Cache seed exceeds 256 MiB')
        destination=target/item.relative_to(source)
        destination.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(item,destination)
"""
        commands.append(
            (
                "cache_prepare",
                [VENV_PYTHON, "-I", "-c", "exec(" + json.dumps(seed_script) + ")"],
                "10001:10001",
            )
        )
    if plan.build_constraints:
        commands.append(
            (
                "pip_bootstrap",
                [
                    VENV_PYTHON,
                    "-I",
                    "-m",
                    "pip",
                    "install",
                    "--no-input",
                    *pip_download_arguments(plan),
                    "pip>=25.3,<27",
                ],
                "10001:10001",
            )
        )
    groups = {
        "build": plan.build_dependencies,
        "runtime": plan.runtime_dependencies,
        "project": ["."] if plan.install_project else [],
        "test": plan.test_dependencies,
    }
    for stage in plan.install_steps[1:]:
        dependencies = groups[stage]
        if not dependencies:
            continue
        argv = [VENV_PYTHON, "-m", "pip", "install", "--no-input"]
        argv += pip_download_arguments(plan)
        if plan.constraints:
            argv += ["--constraint", "/workspace/state/constraints.txt"]
        if plan.protected_requirements:
            argv += ["--constraint", "/workspace/state/environment-constraints.txt"]
        if plan.build_constraints and stage == "build":
            argv += ["--constraint", "/workspace/state/build-constraints.txt"]
        if plan.build_constraints:
            argv += ["--build-constraint", "/workspace/state/build-constraints.txt"]
        if plan.install_config.get("prefer_binary"):
            argv.append("--prefer-binary")
        if plan.install_config.get("no_cache"):
            argv.append("--no-cache-dir")
        if stage == "project" and not plan.build_isolation:
            argv.append("--no-build-isolation")
        if stage == "project" and plan.install_strategy == "wheel":
            wheel_argv = ["wheel" if arg == "install" else arg for arg in argv]
            # Mirror routing is explicitly scoped to pip install, never process ENV.
            for flag in ("--index-url", "--extra-index-url", "--trusted-host"):
                if flag in wheel_argv:
                    position = wheel_argv.index(flag)
                    del wheel_argv[position : position + 2]
            commands.append(
                (
                    "wheel",
                    [*wheel_argv, "--no-deps", "--wheel-dir", "/workspace/state/wheels", "."],
                    "10001:10001",
                )
            )
            install_args = argv[3:]
            script = (
                "import pathlib,subprocess,sys; "
                "w=list(pathlib.Path('/workspace/state/wheels').glob('*.whl')); "
                "assert len(w)==1 and not w[0].is_symlink(); "
                "subprocess.run([sys.executable,'-I','-m','pip',*"
                + json.dumps(install_args)
                + ",str(w[0])],check=True)"
            )
            commands.append((stage, [VENV_PYTHON, "-I", "-c", script], "10001:10001"))
        else:
            commands.append((stage, [*argv, *dependencies], "10001:10001"))
    if plan.pip_cache_dir:
        commands.append(
            (
                "cache_cleanup",
                [VENV_PYTHON, "-I", "-c", "import shutil; shutil.rmtree('/workspace/state/pip-cache')"],
                "10001:10001",
            )
        )
    return commands
