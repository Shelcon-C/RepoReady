"""Evidence-bound recovery actions; no source, test or control-plane mutation."""

from __future__ import annotations

from typing import Literal

from packaging.utils import canonicalize_name
from pydantic import Field

from .declarations import declared_dependencies
from .environment import VENV_PYTHON, EnvironmentPlan, validate_plan, validate_requirement
from .schemas import Record

ACTION_FIELDS = {
    "CHANGE_PYTHON_VERSION": {"python_version"},
    "ADD_SYSTEM_PACKAGE": {"packages"},
    "ADD_BUILD_DEPENDENCY": {"packages"},
    "ADD_DECLARED_DEPENDENCY": {"packages", "group"},
    "SET_BUILD_ENV": {"name", "value"},
    "CHANGE_INSTALL_ORDER": {"steps"},
    "CHANGE_BUILD_ISOLATION": {"enabled"},
    "ADD_BUILD_CONSTRAINT": {"packages"},
    "ADD_INSTALL_CONFIG": {"config"},
    "CHANGE_INSTALL_STRATEGY": {"strategy"},
    "CHANGE_WORKING_DIRECTORY": {"working_directory"},
    "CHANGE_EXECUTION_COMMAND": {"command"},
    "RETRY": set(),
    "STOP": set(),
}
BUILD_TOOLS = {
    "setuptools",
    "wheel",
    "cython",
    "numpy",
    "packaging",
    "pybind11",
    "meson-python",
    "scikit-build-core",
    "hatchling",
    "poetry-core",
    "flit-core",
    "setuptools-scm",
    "extension-helpers",
}


class UnsupportedAction(ValueError):
    pass


class RecoveryAction(Record):
    type: str = Field(pattern=r"^[A-Z_]{1,60}$")
    packages: list[str] = Field(default_factory=list, max_length=30)
    group: Literal["runtime", "test"] = "test"
    name: str | None = None
    value: str | None = None
    steps: list[str] = Field(default_factory=list, max_length=5)
    python_version: str | None = None
    enabled: bool | None = None
    config: dict[str, bool] = Field(default_factory=dict)
    strategy: Literal["normal", "wheel"] | None = None
    working_directory: str | None = None
    command: list[str] = Field(default_factory=list, max_length=50)


class RecoveryPlan(Record):
    failure_category: str
    root_cause: str = Field(min_length=1, max_length=2000)
    confidence: Literal["low", "medium", "high"]
    evidence_refs: list[str] = Field(min_length=1, max_length=20)
    knowledge_refs: list[str] = Field(default_factory=list, max_length=10)
    actions: list[RecoveryAction] = Field(min_length=1, max_length=8)
    recoverable: bool
    explanation: str = Field(min_length=1, max_length=3000)


def apply_recovery(
    proposal,
    current,
    profile,
    snapshot,
    *,
    known_evidence,
    known_knowledge=(),
    transient=False,
    verification_config=None,
):
    proposal = RecoveryPlan.model_validate(proposal.model_dump(exclude_unset=True))
    if not set(proposal.evidence_refs).issubset(known_evidence):
        raise ValueError("Recovery cites unavailable evidence")
    if not set(proposal.knowledge_refs).issubset(known_knowledge):
        raise ValueError("Recovery cites knowledge that was not retrieved")
    data = current.model_dump()
    data["protected_requirements"] = list(
        dict.fromkeys(
            [
                *current.protected_requirements,
                *current.runtime_dependencies,
                *current.test_dependencies,
                *current.build_dependencies,
            ]
        )
    )
    catalog = declared_dependencies(profile, snapshot)
    declared = {str(validate_requirement(value)) for value in catalog}
    stop = any(action.type == "STOP" for action in proposal.actions)
    if (stop or not proposal.recoverable) and (len(proposal.actions) != 1 or not stop):
        raise ValueError("Unrecoverable plans must contain only STOP")
    for action in proposal.actions:
        if action.type not in ACTION_FIELDS:
            raise UnsupportedAction(f"UNSUPPORTED_ACTION: {action.type}")
        supplied = {
            key
            for key in action.model_fields_set - {"type"}
            if getattr(action, key) is not None and getattr(action, key) not in ([], {})
        }
        if action.group == "test":
            supplied.discard("group")
        if supplied - ACTION_FIELDS[action.type]:
            raise ValueError("Action contains fields outside its supported operation")
        if action.type in {"STOP", "RETRY"}:
            if action.type == "RETRY" and (not transient or len(proposal.actions) != 1):
                raise ValueError("RETRY requires a confirmed transient failure and no other actions")
            continue
        if action.type == "CHANGE_PYTHON_VERSION":
            data["python_version"] = action.python_version
            data["base_image"] = f"python:{action.python_version}-slim-bookworm"
        elif action.type in {
            "ADD_SYSTEM_PACKAGE",
            "ADD_BUILD_DEPENDENCY",
            "ADD_DECLARED_DEPENDENCY",
            "ADD_BUILD_CONSTRAINT",
        }:
            if not action.packages:
                raise ValueError("Adding dependencies requires packages")
            field = {
                "ADD_SYSTEM_PACKAGE": "system_packages",
                "ADD_BUILD_DEPENDENCY": "build_dependencies",
                "ADD_BUILD_CONSTRAINT": "build_constraints",
            }.get(action.type, action.group + "_dependencies")
            for package in action.packages:
                if action.type != "ADD_SYSTEM_PACKAGE":
                    requirement = validate_requirement(package)
                    if action.type == "ADD_BUILD_DEPENDENCY":
                        name = canonicalize_name(requirement.name)
                        known_build = {
                            canonicalize_name(validate_requirement(v).name)
                            for v in profile.dependency_groups.get("build", [])
                        }
                        other_roles = {
                            canonicalize_name(validate_requirement(v).name)
                            for v in [*current.runtime_dependencies, *current.test_dependencies]
                        }
                        if name not in BUILD_TOOLS | known_build or (
                            name in other_roles and name not in known_build
                        ):
                            raise UnsupportedAction("UNSUPPORTED_ACTION: unknown build tool or wrong role")
                    if action.type == "ADD_DECLARED_DEPENDENCY" and str(requirement) not in declared:
                        raise ValueError("Dependency must preserve an actual repository declaration")
                    if action.type == "ADD_BUILD_CONSTRAINT":
                        names = {
                            canonicalize_name(validate_requirement(v).name)
                            for v in data["build_dependencies"]
                        }
                        if canonicalize_name(requirement.name) not in names or not requirement.specifier:
                            raise ValueError(
                                "Build constraints require a known build package and a version range"
                            )
                if package not in data[field]:
                    data[field].append(package)
        elif action.type == "SET_BUILD_ENV":
            if not action.name or action.value is None:
                raise ValueError("Build environment action requires name and value")
            data["build_environment"][action.name] = action.value
        elif action.type == "CHANGE_INSTALL_ORDER":
            data["install_steps"] = action.steps
        elif action.type == "CHANGE_BUILD_ISOLATION":
            if action.enabled is None:
                raise ValueError("Build isolation action requires enabled")
            data["build_isolation"] = action.enabled
        elif action.type == "ADD_INSTALL_CONFIG":
            if not action.config:
                raise ValueError("Install config requires options")
            data["install_config"].update(action.config)
        elif action.type == "CHANGE_INSTALL_STRATEGY":
            data["install_strategy"] = action.strategy
        elif action.type == "CHANGE_WORKING_DIRECTORY":
            if action.working_directory != "/workspace/repository":
                raise UnsupportedAction("UNSUPPORTED_ACTION: subproject working directory")
        elif action.type == "CHANGE_EXECUTION_COMMAND":
            supported = [VENV_PYTHON, "-I", "-m", "pytest", "-q", "--", *current.test_directories]
            if not current.test_directories or action.command != supported:
                raise UnsupportedAction(
                    "UNSUPPORTED_ACTION: execution command must preserve full pytest scope"
                )
            if action.command not in data["test_commands"]:
                data["test_commands"].append(action.command)
    changed = EnvironmentPlan.model_validate(data)
    validate_plan(changed, profile, snapshot)
    if verification_config is not None:
        from packaging.specifiers import SpecifierSet
        from packaging.version import Version

        from .verifier import validate_test_command_scope

        if verification_config.test_paths and not set(verification_config.test_paths).issubset(
            set(changed.test_directories)
        ):
            raise ValueError("Recovery cannot narrow frozen verification test_paths")
        if verification_config.python_constraint:
            spec = SpecifierSet(verification_config.python_constraint)
            if not spec.contains(Version(changed.python_version), prereleases=True):
                raise ValueError("Recovery cannot violate frozen verification python_constraint")
        for cmd in changed.test_commands:
            ok, err = validate_test_command_scope(cmd, verification_config)
            if not ok:
                raise ValueError(err or "Recovery test command violates frozen verification scope")
    # Actions never expose replacement operations for checks, source or original constraints.
    for field in (
        "commit_sha",
        "snapshot_digest",
        "test_directories",
        "import_targets",
        "constraints",
        "install_project",
    ):
        if getattr(changed, field) != getattr(current, field):
            raise ValueError("Recovery weakened source identity or verification scope")
    diff = {
        key: {"before": current.model_dump()[key], "after": value}
        for key, value in changed.model_dump().items()
        if value != current.model_dump()[key]
    }
    return changed, diff
