"""Phase 01 contracts. Static facts and model interpretations stay separate."""

from __future__ import annotations

import re
from pathlib import PurePosixPath
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .repository import RepositorySnapshot


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)


class SourceReference(Record):
    path: str
    line_start: int | None = Field(default=None, ge=1)
    line_end: int | None = Field(default=None, ge=1)

    @model_validator(mode="after")
    def ordered_lines(self):
        if self.line_end is not None and (self.line_start is None or self.line_end < self.line_start):
            raise ValueError("Source line range must be ordered")
        return self


class ModuleInfo(Record):
    path: str
    module_name: str
    classes: list[str] = Field(default_factory=list)
    functions: list[str] = Field(default_factory=list)
    imports: list[str] = Field(default_factory=list)
    source_refs: list[SourceReference] = Field(default_factory=list)


class CandidateCommand(Record):
    command: str
    kind: Literal["install", "test"]
    status: Literal["candidate"] = "candidate"
    source_refs: list[SourceReference]


class ModuleInterpretation(Record):
    path: str
    responsibility: str
    source_refs: list[SourceReference] = Field(min_length=1)


class WorkflowReference(Record):
    command: str
    source_refs: list[SourceReference] = Field(min_length=1)


class SemanticAnalysis(Record):
    project_summary: str
    architecture: str
    module_roles: list[ModuleInterpretation] = Field(default_factory=list, max_length=8)
    workflows: list[WorkflowReference] = Field(default_factory=list)
    source_refs: list[SourceReference] = Field(min_length=1)
    uncertainties: list[str] = Field(default_factory=list)
    provenance: Literal["llm_inference"] = "llm_inference"


class ExecutionResult(Record):
    status: Literal["ok", "error", "timeout", "budget_exceeded"]
    exit_code: int | None = None
    stdout: str = ""
    stderr: str = ""
    duration: float = 0
    log_ref: str | None = None


class ToolExecution(Record):
    call_id: str
    name: str
    arguments: dict
    result: ExecutionResult


class AgentResult(Record):
    status: Literal["completed", "budget_exceeded", "timeout", "invalid_output", "model_error"]
    output: dict | None = None
    raw_output: str | None = None
    model_calls: int = 0
    tokenizer_calls: int = 0
    tool_calls: int = 0
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    executions: list[ToolExecution] = Field(default_factory=list)
    error: str | None = None
    duration: float = 0
    model_metadata: dict = Field(default_factory=dict)
    request_usage: list[dict] = Field(default_factory=list)
    tokenizer_events: list[dict] = Field(default_factory=list)


class AnalysisRun(Record):
    mode: Literal["static", "llm", "static_fallback"] = "static"
    model: str | None = None
    model_name: str | None = None
    api_host: str | None = None
    temperature: float | None = None
    max_tokens: int | None = None
    prompt_version: str | None = None
    limits: dict[str, int | float] = Field(default_factory=dict)
    structured_output: bool = False
    result: AgentResult | None = None


class RepositoryProfile(Record):
    schema_version: str = "1.0"
    repository_url: str | None
    repository_source: str
    commit_sha: str = Field(pattern=r"^(?:[0-9a-f]{40}|[0-9a-f]{64})$")
    requested_ref: str
    work_dir: str
    project_name: str
    project_summary: str | None = None
    python_requires: str | None = None
    package_manager: str | None = None
    dependency_files: list[str] = Field(default_factory=list)
    dependencies: list[str] = Field(default_factory=list)
    dependency_groups: dict[str, list[str]] = Field(default_factory=dict)
    entry_points: list[str] = Field(default_factory=list)
    source_directories: list[str] = Field(default_factory=list)
    test_directories: list[str] = Field(default_factory=list)
    core_directories: list[str] = Field(default_factory=list)
    install_commands: list[str] = Field(default_factory=list)
    test_commands: list[str] = Field(default_factory=list)
    command_candidates: list[CandidateCommand] = Field(default_factory=list)
    pytest_config: dict[str, dict] = Field(default_factory=dict)
    module_map: list[ModuleInfo] = Field(default_factory=list)
    source_refs: list[SourceReference] = Field(default_factory=list)
    fact_sources: dict[str, list[SourceReference]] = Field(default_factory=dict)
    uncertainties: list[str] = Field(default_factory=list)
    semantic_analysis: SemanticAnalysis | None = None
    analysis: AnalysisRun = Field(default_factory=AnalysisRun)


ReadinessStatus = Literal["READY", "PARTIAL", "BLOCKED", "FAILED", "NOT_VERIFIED"]
CheckStatus = Literal["PASSED", "FAILED", "BLOCKED", "UNKNOWN"]


class VerificationConfig(Record):
    python_constraint: str | None = None
    import_modules: list[str] = Field(default_factory=list)
    test_command: list[str] = Field(default_factory=list)
    test_paths: list[str] = Field(default_factory=list)
    allowed_deselect: list[str] = Field(default_factory=list)
    deselect_reason: str | None = None
    test_timeout_s: int = Field(default=120, ge=1, le=86400)
    required_services: list[str] = Field(default_factory=list)
    protected_files: dict[str, str] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_deselect_reason(self):
        if self.allowed_deselect and not (self.deselect_reason and self.deselect_reason.strip()):
            raise ValueError("allowed_deselect requires an explicit deselect_reason")
        return self


class CheckResult(Record):
    name: str
    status: CheckStatus
    command: list[str] = Field(default_factory=list)
    exit_code: int | None = None
    duration_ms: int = Field(default=0, ge=0)
    observed: dict = Field(default_factory=dict)
    log_ref: str | None = None
    reason: str | None = None


class VerificationReport(Record):
    commit_sha: str
    image_id: str | None = None
    environment_plan_hash: str
    verification_config_hash: str
    readiness: ReadinessStatus
    checks: list[CheckResult] = Field(default_factory=list)
    test_summary: dict = Field(default_factory=dict)
    blockers: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)


TaskStatus = Literal["COMPLETED", "FAILED", "BLOCKED", "INTERRUPTED"]
DeliveryStatus = Literal["DELIVERED", "DELIVERED_UNVERIFIED", "NOT_DELIVERED"]
CommandStatus = Literal["VERIFIED", "FAILED", "UNVERIFIED"]


class VerifiedCommand(Record):
    purpose: str
    command: list[str]
    cwd: str = "/workspace/repository"
    environment: Literal["container", "host", "unknown"] = "container"
    status: CommandStatus
    evidence: str | None = None


class WorkspaceManifest(Record):
    repository_url: str | None = None
    commit_sha: str
    image_id: str | None = None
    environment_plan_hash: str
    verification_report_hash: str
    readiness: ReadinessStatus
    delivery_status: DeliveryStatus
    devcontainer_validated: bool = False
    artifacts: dict[str, str] = Field(default_factory=dict)
    launch_requirements: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)


class OnboardingResult(Record):
    task_id: str
    source: str
    commit_sha: str | None = None
    repoready_commit: str | None = None
    repoready_dirty: bool = True
    task_status: TaskStatus
    readiness: ReadinessStatus = "NOT_VERIFIED"
    delivery_status: DeliveryStatus = "NOT_DELIVERED"
    initial_build_status: str | None = None
    recovery_mode: str | None = None
    rebuilds: int = 0
    termination_reason: str | None = None
    stage_durations_s: dict[str, float] = Field(default_factory=dict)
    total_duration_s: float = 0.0
    model_name: str | None = None
    api_host: str | None = None
    model_calls: int = 0
    tool_calls: int = 0
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    image_id: str | None = None
    workspace_dir: str | None = None
    error: str | None = None


def validate_sources(profile: RepositoryProfile, snapshot: RepositorySnapshot) -> None:
    """Check citations against readable committed files, including nested fields."""
    line_counts = {}
    source_lines = {}

    def walk(value):
        if isinstance(value, SourceReference):
            if value.path not in line_counts:
                source_lines[value.path] = snapshot.read(value.path).splitlines()
                line_counts[value.path] = len(source_lines[value.path])
            if (value.line_end or value.line_start or 0) > line_counts[value.path]:
                raise ValueError(f"Source line is outside file: {value.path}")
        elif isinstance(value, BaseModel):
            for name in type(value).model_fields:
                walk(getattr(value, name))
        elif isinstance(value, dict):
            for item in value.values():
                walk(item)
        elif isinstance(value, list):
            for item in value:
                walk(item)

    walk(profile)
    for module in profile.module_map:
        if module.path not in snapshot.files:
            raise ValueError("Module path does not exist")
    if profile.semantic_analysis:
        modules = {m.path for m in profile.module_map}
        for role in profile.semantic_analysis.module_roles:
            supported = any(r.path == role.path for r in role.source_refs)
            for ref in role.source_refs:
                lines = source_lines[ref.path]
                start = (ref.line_start or 1) - 1
                end = ref.line_end or ref.line_start or len(lines)
                excerpt = "\n".join(lines[start:end])
                basename = re.escape(PurePosixPath(role.path).name)
                if role.path in excerpt or re.search(rf"(?<![\w./-]){basename}(?![\w./-])", excerpt):
                    supported = True
            if role.path not in modules or not supported:
                raise ValueError("Model module role must cite an existing analyzed module")
        for workflow in profile.semantic_analysis.workflows:
            matching = [c for c in profile.command_candidates if c.command == workflow.command]

            def location(ref):
                return ref.path, ref.line_start, ref.line_end or ref.line_start

            locations = {location(ref) for command in matching for ref in command.source_refs}
            if not matching or not all(location(ref) in locations for ref in workflow.source_refs):
                raise ValueError("Model workflows must reference an extracted command and its exact source")
