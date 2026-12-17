"""Phase 05 end-to-end OnboardingPipeline, shared budget, unified run directory, and onboard CLI."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import click
import docker

from .analyst import analyze_repository
from .builder import build_environment
from .environment import BuildResult, EnvironmentPlan
from .handoff import (
    atomic_write_json,
    export_workspace,
    validate_workspace,
)
from .model_config import api_host as extract_api_host
from .planner import plan_environment
from .recovery import RecoveryLimits, run_recovery
from .repository import RepositoryError, RepositoryLoader
from .retrieval import KnowledgeRetriever
from .runtime import AgentRuntime, ModelConfig, RuntimeLimits
from .schemas import DeliveryStatus, OnboardingResult, ReadinessStatus, TaskStatus
from .verifier import IndependentVerifier, build_verification_config

ONBOARD_EXIT_CODES = {
    "DELIVERED": 0,
    "DELIVERED_UNVERIFIED": 2,
    "BLOCKED": 3,
    "INTERRUPTED": 130,
    "NOT_DELIVERED": 1,
}


@dataclass
class SharedBudget:
    """Cumulative task-level budget shared across analyze, plan, and recover stages."""

    max_model_calls: int = 16
    max_tool_calls: int = 48
    max_rebuilds: int = 2
    total_timeout: float = 900.0
    started_monotonic: float = field(default_factory=time.monotonic)
    model_calls_used: int = 0
    tool_calls_used: int = 0
    rebuilds_used: int = 0
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    stage_usage: dict[str, dict] = field(default_factory=dict)

    @property
    def deadline(self) -> float:
        return self.started_monotonic + self.total_timeout

    def remaining_seconds(self) -> float:
        return max(0.0, self.deadline - time.monotonic())

    def remaining_model_calls(self) -> int:
        return max(0, self.max_model_calls - self.model_calls_used)

    def remaining_tool_calls(self) -> int:
        return max(0, self.max_tool_calls - self.tool_calls_used)

    def charge(
        self,
        stage: str,
        *,
        model_calls: int = 0,
        tool_calls: int = 0,
        rebuilds: int = 0,
        prompt_tokens: int | None = None,
        completion_tokens: int | None = None,
    ) -> None:
        self.model_calls_used += max(0, int(model_calls))
        self.tool_calls_used += max(0, int(tool_calls))
        self.rebuilds_used += max(0, int(rebuilds))
        if prompt_tokens is not None:
            self.prompt_tokens = (self.prompt_tokens or 0) + int(prompt_tokens)
        if completion_tokens is not None:
            self.completion_tokens = (self.completion_tokens or 0) + int(completion_tokens)
        self.stage_usage[stage] = {
            "model_calls": model_calls,
            "tool_calls": tool_calls,
            "rebuilds": rebuilds,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
        }


class TraceLogger:
    """Sequenced unified JSONL trace writer."""

    def __init__(self, path: Path, task_id: str):
        self.path = Path(path)
        self.task_id = task_id
        self.sequence = 0
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def emit(self, stage: str, event_type: str, payload: dict | None = None) -> None:
        self.sequence += 1
        record = {
            "task_id": self.task_id,
            "sequence": self.sequence,
            "timestamp": datetime.now(UTC).isoformat(),
            "stage": stage,
            "event_type": event_type,
            "payload": payload or {},
        }
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")


def repoready_git_version() -> tuple[str | None, bool]:
    """Return (commit_sha_or_none, dirty_bool) for RepoReady itself."""
    repo_root = Path(__file__).resolve().parents[1]
    commit = None
    dirty = True
    try:
        res = subprocess.run(
            ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if res.returncode == 0 and res.stdout.strip():
            commit = res.stdout.strip()
        st = subprocess.run(
            ["git", "-C", str(repo_root), "status", "--porcelain"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if st.returncode == 0:
            dirty = bool(st.stdout.strip())
    except OSError:
        pass
    return commit, dirty


def cleanup_task_containers(task_id: str) -> int:
    """Stop and remove only containers labeled with this specific repoready.task ID."""
    removed = 0
    try:
        client = docker.from_env(version="auto", timeout=10)
        for container in client.containers.list(all=True, filters={"label": f"repoready.task={task_id}"}):
            try:
                container.remove(force=True)
                removed += 1
            except Exception:
                pass
        client.close()
    except Exception:
        pass
    return removed


@dataclass
class OnboardingConfig:
    output_root: Path = Path("runs")
    task_id: str | None = None
    ref: str = "HEAD"
    mode: str = "static"  # static | agent
    recover: str | None = None  # None | rule_based | agent | agent_rag
    model: str | None = None
    allowed_roots: list[Path] = field(default_factory=list)
    pip_index_url: str | None = None
    pip_extra_index_url: str | None = None
    pip_trusted_host: str | None = None
    pip_cache_dir: Path | None = None
    build_network: bool = True
    install_timeout: float = 600.0
    project_build_timeout: float = 300.0
    smoke_timeout: float = 120.0
    verify_timeout: int = 120
    required_services: list[str] = field(default_factory=list)
    max_model_calls: int = 16
    max_tool_calls: int = 48
    max_rebuilds: int = 2
    total_timeout: float = 900.0
    agent_timeout: float = 120.0
    context_tokens: int = 32_000
    max_output_tokens: int = 4096
    structured_output: bool = False
    progress_callback: object | None = None


class OnboardingPipeline:
    """Orchestrate ANALYZING -> PLANNING -> BUILDING -> RECOVERING -> VERIFYING -> DELIVERING."""

    def __init__(
        self,
        *,
        build_fn=None,
        recovery_fn=None,
        verifier=None,
        workspace_validator=None,
    ):
        self._build_fn = build_fn or build_environment
        self._recovery_fn = recovery_fn or run_recovery
        self._verifier = verifier or IndependentVerifier()
        self._workspace_validator = workspace_validator or validate_workspace

    def _make_runtime(
        self, config: OnboardingConfig, budget: SharedBudget, *, max_calls_cap: int | None = None
    ) -> AgentRuntime | None:
        model = config.model or os.environ.get("REPOREADY_MODEL")
        key = os.environ.get("OPENAI_API_KEY")
        if not model or not key:
            return None
        rem_models = budget.remaining_model_calls()
        rem_tools = budget.remaining_tool_calls()
        rem_secs = budget.remaining_seconds()
        if rem_models <= 0 or rem_tools <= 0 or rem_secs <= 1.0:
            return None
        if max_calls_cap is not None:
            rem_models = min(rem_models, max_calls_cap)
        return AgentRuntime(
            ModelConfig(
                model=model,
                api_key=key,
                base_url=os.environ.get("OPENAI_BASE_URL"),
                request_timeout=min(config.agent_timeout, rem_secs),
                structured_output=config.structured_output,
            ),
            RuntimeLimits(
                max_model_calls=rem_models,
                max_tool_calls=rem_tools,
                timeout=min(config.agent_timeout, rem_secs),
                max_context_tokens=config.context_tokens,
                max_output_tokens=config.max_output_tokens,
            ),
        )

    def run(self, source: str, config: OnboardingConfig) -> OnboardingResult:
        task_id = config.task_id or uuid.uuid4().hex[:12]
        run_dir = (Path(config.output_root) / task_id).resolve()
        if run_dir.exists():
            raise ValueError(f"Run directory already exists and will not be overwritten: {run_dir}")
        run_dir.mkdir(parents=True, exist_ok=False)
        (run_dir / "logs").mkdir(exist_ok=True)

        rr_commit, rr_dirty = repoready_git_version()
        budget = SharedBudget(
            max_model_calls=config.max_model_calls,
            max_tool_calls=config.max_tool_calls,
            max_rebuilds=config.max_rebuilds,
            total_timeout=config.total_timeout,
        )
        trace = TraceLogger(run_dir / "trace.jsonl", task_id)
        model_name = config.model or os.environ.get("REPOREADY_MODEL")
        host = extract_api_host(os.environ.get("OPENAI_BASE_URL")) if model_name else None

        started_iso = datetime.now(UTC).isoformat()
        started_mono = time.monotonic()
        stage_durations: dict[str, float] = {}

        task_meta = {
            "task_id": task_id,
            "source": source,
            "ref": config.ref,
            "mode": config.mode,
            "recover": config.recover,
            "model_name": model_name,
            "api_host": host,
            "repoready_commit": rr_commit,
            "repoready_dirty": rr_dirty,
            "started_at": started_iso,
            "finished_at": None,
        }
        atomic_write_json(run_dir / "task.json", task_meta)

        def notify(stage: str, msg: str) -> None:
            if callable(config.progress_callback):
                config.progress_callback(stage, msg)

        task_status: TaskStatus = "FAILED"
        readiness: ReadinessStatus = "NOT_VERIFIED"
        delivery_status: DeliveryStatus = "NOT_DELIVERED"
        commit_sha: str | None = None
        initial_build_status: str | None = None
        rebuilds = 0
        termination_reason: str | None = None
        image_id: str | None = None
        workspace_dir_str: str | None = None
        error_msg: str | None = None

        try:
            # 1. ANALYZING
            t0 = time.monotonic()
            notify("ANALYZING", f"Loading and analyzing {source}")
            trace.emit("ANALYZING", "stage_start", {"source": source, "ref": config.ref})
            roots = list(config.allowed_roots) or None
            if "://" not in source and not source.startswith("git@"):
                src_path = Path(source).resolve()
                if roots is None:
                    roots = [src_path.parent]
            snapshot = RepositoryLoader(
                run_dir / "snapshots",
                allowed_roots=roots,
            ).load(source, config.ref)
            commit_sha = snapshot.commit_sha
            analyze_runtime = (
                self._make_runtime(config, budget, max_calls_cap=6) if config.mode == "agent" else None
            )
            profile = analyze_repository(snapshot, analyze_runtime)
            if profile.analysis.result:
                r = profile.analysis.result
                budget.charge(
                    "ANALYZING",
                    model_calls=r.model_calls,
                    tool_calls=r.tool_calls,
                    prompt_tokens=r.prompt_tokens,
                    completion_tokens=r.completion_tokens,
                )
            atomic_write_json(run_dir / "repository_profile.json", profile.model_dump(mode="json"))
            stage_durations["ANALYZING"] = round(time.monotonic() - t0, 3)
            trace.emit(
                "ANALYZING",
                "stage_end",
                {"commit_sha": commit_sha, "duration_s": stage_durations["ANALYZING"]},
            )

            # 2. PLANNING
            t0 = time.monotonic()
            notify("PLANNING", "Planning Docker environment")
            trace.emit("PLANNING", "stage_start", {"mode": config.mode})
            plan_runtime = (
                self._make_runtime(config, budget, max_calls_cap=4) if config.mode == "agent" else None
            )
            plan = plan_environment(profile, snapshot, plan_runtime)
            cache_raw = config.pip_cache_dir or os.environ.get("REPOREADY_PIP_CACHE_DIR")
            for k, val in (
                ("pip_index_url", config.pip_index_url or os.environ.get("REPOREADY_PIP_INDEX_URL")),
                (
                    "pip_extra_index_url",
                    config.pip_extra_index_url or os.environ.get("REPOREADY_PIP_EXTRA_INDEX_URL"),
                ),
                ("pip_trusted_host", config.pip_trusted_host or os.environ.get("REPOREADY_PIP_TRUSTED_HOST")),
                ("pip_cache_dir", str(Path(cache_raw).resolve()) if cache_raw else None),
            ):
                if val is not None:
                    setattr(plan, k, val)
            if plan.agent_result:
                r = plan.agent_result
                budget.charge(
                    "PLANNING",
                    model_calls=r.model_calls,
                    tool_calls=r.tool_calls,
                    prompt_tokens=r.prompt_tokens,
                    completion_tokens=r.completion_tokens,
                )
            atomic_write_json(run_dir / "environment_plan.json", plan.model_dump(mode="json"))
            v_config = build_verification_config(
                profile,
                plan,
                snapshot,
                test_timeout_s=config.verify_timeout,
                required_services=config.required_services,
            )
            atomic_write_json(run_dir / "verification_config.json", v_config.model_dump(mode="json"))
            stage_durations["PLANNING"] = round(time.monotonic() - t0, 3)
            trace.emit(
                "PLANNING",
                "stage_end",
                {"python_version": plan.python_version, "duration_s": stage_durations["PLANNING"]},
            )

            # 3. BUILDING / RECOVERING
            t0 = time.monotonic()
            final_plan = plan
            final_build: BuildResult | None = None
            dockerfile_text: str | None = None
            if config.recover:
                notify("BUILDING", f"Building with recovery mode={config.recover}")
                trace.emit("RECOVERING", "stage_start", {"mode": config.recover})
                rec_dir = run_dir / "recovery"
                rec_runtime = None
                if config.recover in {"agent", "agent_rag"}:
                    rec_runtime = self._make_runtime(config, budget)
                    if rec_runtime is None:
                        termination_reason = "MODEL_BUDGET"
                        raise ValueError(
                            "Model budget exhausted or model credentials unavailable for recovery"
                        )
                rec_report = self._recovery_fn(
                    profile,
                    snapshot,
                    plan,
                    rec_dir,
                    mode=config.recover,
                    runtime=rec_runtime,
                    retriever=KnowledgeRetriever(python_version=plan.python_version, platform="linux")
                    if config.recover == "agent_rag"
                    else None,
                    limits=RecoveryLimits(
                        max_rebuilds=budget.max_rebuilds,
                        total_timeout=max(1.0, budget.remaining_seconds()),
                        max_model_calls=max(1, budget.remaining_model_calls()),
                        max_tool_calls=max(1, budget.remaining_tool_calls()),
                    ),
                    network=config.build_network,
                    build_timeout=max(1.0, min(config.install_timeout, budget.remaining_seconds())),
                    smoke_timeout=config.smoke_timeout,
                    install_timeout=config.install_timeout,
                    project_build_timeout=config.project_build_timeout,
                    verification_config=v_config,
                )
                atomic_write_json(run_dir / "recovery_report.json", rec_report)
                rebuilds = int(rec_report.get("rebuilds", 0))
                termination_reason = rec_report.get("termination_reason")
                budget.charge(
                    "RECOVERING",
                    model_calls=int(rec_report.get("model_calls", 0)),
                    tool_calls=int(rec_report.get("tool_calls", 0)),
                    rebuilds=rebuilds,
                    prompt_tokens=rec_report.get("prompt_tokens"),
                    completion_tokens=rec_report.get("completion_tokens"),
                )
                initial_build_status = (
                    "SUCCESS" if rec_report.get("status") == "INITIAL_SUCCESS" else "FAILED"
                )
                final_art = (
                    Path(rec_report["final_artifact"]) if rec_report.get("final_artifact") else rec_dir
                )
                if (final_art / "build_result.json").is_file():
                    final_build = BuildResult.model_validate_json(
                        (final_art / "build_result.json").read_text(encoding="utf-8")
                    )
                    atomic_write_json(run_dir / "build_result.json", final_build.model_dump(mode="json"))
                if (final_art / "environment_plan.json").is_file():
                    final_plan = EnvironmentPlan.model_validate_json(
                        (final_art / "environment_plan.json").read_text(encoding="utf-8")
                    )
                    atomic_write_json(run_dir / "environment_plan.json", final_plan.model_dump(mode="json"))
                if (final_art / "Dockerfile").is_file():
                    dockerfile_text = (final_art / "Dockerfile").read_text(encoding="utf-8")
                stage_durations["RECOVERING"] = round(time.monotonic() - t0, 3)
                trace.emit(
                    "RECOVERING",
                    "stage_end",
                    {
                        "status": rec_report.get("status"),
                        "rebuilds": rebuilds,
                        "termination_reason": termination_reason,
                    },
                )
            else:
                notify("BUILDING", "Building candidate Docker image")
                trace.emit("BUILDING", "stage_start", {})
                build_dir = run_dir / "build"
                final_build = self._build_fn(
                    profile,
                    snapshot,
                    plan,
                    build_dir,
                    network=config.build_network,
                    timeout=max(1.0, min(config.install_timeout, budget.remaining_seconds())),
                    smoke_timeout=config.smoke_timeout,
                    install_timeout=config.install_timeout,
                    project_build_timeout=config.project_build_timeout,
                    deadline=budget.deadline,
                    verification_config=v_config,
                )
                initial_build_status = final_build.status
                termination_reason = (
                    "BUILD_SUCCESS" if final_build.status == "SUCCESS" else final_build.failure_stage
                )
                atomic_write_json(run_dir / "build_result.json", final_build.model_dump(mode="json"))
                if (build_dir / "Dockerfile").is_file():
                    dockerfile_text = (build_dir / "Dockerfile").read_text(encoding="utf-8")
                stage_durations["BUILDING"] = round(time.monotonic() - t0, 3)
                trace.emit(
                    "BUILDING",
                    "stage_end",
                    {"status": final_build.status, "failure_stage": final_build.failure_stage},
                )

            image_id = final_build.image_id if final_build else None

            # 4. VERIFYING
            if final_build and final_build.status == "SUCCESS" and image_id:
                t0 = time.monotonic()
                notify("VERIFYING", "Running Independent Verifier")
                trace.emit("VERIFYING", "stage_start", {"image_id": image_id})
                v_report = self._verifier.verify(
                    profile,
                    final_plan,
                    final_build,
                    v_config,
                    output_dir=run_dir,
                )
                readiness = v_report.readiness
                stage_durations["VERIFYING"] = round(time.monotonic() - t0, 3)
                trace.emit(
                    "VERIFYING",
                    "stage_end",
                    {"readiness": readiness, "duration_s": stage_durations["VERIFYING"]},
                )

                # 5. DELIVERING
                if readiness in {"READY", "PARTIAL"}:
                    t0 = time.monotonic()
                    notify("DELIVERING", f"Exporting workspace (readiness={readiness})")
                    trace.emit("DELIVERING", "stage_start", {"readiness": readiness})
                    ws_dir = run_dir / "workspace"
                    provisional: DeliveryStatus = (
                        "DELIVERED" if readiness == "READY" else "DELIVERED_UNVERIFIED"
                    )
                    export_workspace(
                        snapshot,
                        profile,
                        final_plan,
                        v_report,
                        ws_dir,
                        delivery_status=provisional,
                        run_dir=run_dir,
                        dockerfile_text=dockerfile_text,
                    )
                    if readiness == "READY":
                        ok, ws_errors = self._workspace_validator(
                            ws_dir,
                            expected_task_id=final_build.task_id,
                            log_dir=run_dir / "logs" / "workspace_validation",
                            timeout_s=config.verify_timeout,
                        )
                        if ok:
                            delivery_status = "DELIVERED"
                            workspace_dir_str = str(ws_dir)
                        else:
                            delivery_status = "NOT_DELIVERED"
                            error_msg = "; ".join(ws_errors)
                            manifest_p = ws_dir / ".repoready" / "manifest.json"
                            if manifest_p.is_file():
                                m = json.loads(manifest_p.read_text(encoding="utf-8"))
                                m["delivery_status"] = "NOT_DELIVERED"
                                m["limitations"] = [*m.get("limitations", []), *ws_errors]
                                atomic_write_json(manifest_p, m)
                    else:
                        delivery_status = "DELIVERED_UNVERIFIED"
                        workspace_dir_str = str(ws_dir)
                    stage_durations["DELIVERING"] = round(time.monotonic() - t0, 3)
                    trace.emit(
                        "DELIVERING",
                        "stage_end",
                        {"delivery_status": delivery_status, "workspace_dir": workspace_dir_str},
                    )
                task_status = "BLOCKED" if readiness == "BLOCKED" else "COMPLETED"
            else:
                task_status = "FAILED"
                if final_build and final_build.error:
                    error_msg = final_build.error
        except KeyboardInterrupt:
            task_status = "INTERRUPTED"
            termination_reason = "INTERRUPTED"
            error_msg = "Interrupted by user (Ctrl-C)"
            cleanup_task_containers(task_id)
            trace.emit("INTERRUPTED", "cleanup", {"task_id": task_id})
        except (RepositoryError, OSError, ValueError) as exc:
            task_status = "FAILED"
            error_msg = str(exc)
            trace.emit("ERROR", "exception", {"error_type": type(exc).__name__, "message": str(exc)})
        finally:
            cleanup_task_containers(task_id)
            # Clean up snapshots directory if workspace was not delivered or keep minimal logs
            snap_dir = run_dir / "snapshots"
            if snap_dir.is_dir():
                shutil.rmtree(snap_dir, ignore_errors=True)

        total_duration = round(time.monotonic() - started_mono, 3)
        task_meta["finished_at"] = datetime.now(UTC).isoformat()
        task_meta["commit_sha"] = commit_sha
        task_meta["task_status"] = task_status
        atomic_write_json(run_dir / "task.json", task_meta)

        result = OnboardingResult(
            task_id=task_id,
            source=source,
            commit_sha=commit_sha,
            repoready_commit=rr_commit,
            repoready_dirty=rr_dirty,
            task_status=task_status,
            readiness=readiness,
            delivery_status=delivery_status,
            initial_build_status=initial_build_status,
            recovery_mode=config.recover,
            rebuilds=rebuilds,
            termination_reason=termination_reason,
            stage_durations_s=stage_durations,
            total_duration_s=total_duration,
            model_name=model_name,
            api_host=host,
            model_calls=budget.model_calls_used,
            tool_calls=budget.tool_calls_used,
            prompt_tokens=budget.prompt_tokens,
            completion_tokens=budget.completion_tokens,
            image_id=image_id,
            workspace_dir=workspace_dir_str,
            error=error_msg,
        )
        atomic_write_json(run_dir / "result.json", result.model_dump(mode="json"))
        return result


def onboard_exit_code(result: OnboardingResult) -> int:
    if result.task_status == "INTERRUPTED":
        return ONBOARD_EXIT_CODES["INTERRUPTED"]
    if result.delivery_status == "DELIVERED":
        return ONBOARD_EXIT_CODES["DELIVERED"]
    if result.delivery_status == "DELIVERED_UNVERIFIED":
        return ONBOARD_EXIT_CODES["DELIVERED_UNVERIFIED"]
    if result.readiness == "BLOCKED" or result.task_status == "BLOCKED":
        return ONBOARD_EXIT_CODES["BLOCKED"]
    return ONBOARD_EXIT_CODES["NOT_DELIVERED"]


@click.command()
@click.argument("source")
@click.option("--ref", default="HEAD", show_default=True)
@click.option("--mode", type=click.Choice(["static", "agent"]), default="static", show_default=True)
@click.option("--recover", type=click.Choice(["rule_based", "agent", "agent_rag"]), default=None)
@click.option("--model", envvar=["REPOREADY_MODEL", "CORECODER_MODEL"], default=None)
@click.option(
    "--output", "output_root", type=click.Path(path_type=Path), default=Path("runs"), show_default=True
)
@click.option("--task-id", default=None, help="Explicit unique task ID (defaults to random UUID prefix).")
@click.option("--allow-root", "allowed_roots", multiple=True, type=click.Path(path_type=Path))
@click.option("--pip-index-url", envvar="REPOREADY_PIP_INDEX_URL", default=None)
@click.option("--pip-extra-index-url", envvar="REPOREADY_PIP_EXTRA_INDEX_URL", default=None)
@click.option("--pip-trusted-host", envvar="REPOREADY_PIP_TRUSTED_HOST", default=None)
@click.option(
    "--pip-cache-dir", envvar="REPOREADY_PIP_CACHE_DIR", type=click.Path(path_type=Path), default=None
)
@click.option("--timeout", "total_timeout", type=click.FloatRange(min=1), default=900.0, show_default=True)
@click.option("--verify-timeout", type=click.IntRange(min=1), default=120, show_default=True)
@click.option("--max-model-calls", type=click.IntRange(min=1), default=16, show_default=True)
@click.option("--max-tool-calls", type=click.IntRange(min=1), default=48, show_default=True)
@click.option("--max-rebuilds", type=click.IntRange(min=0, max=10), default=2, show_default=True)
@click.option("--require-service", "required_services", multiple=True)
@click.option("--json", "json_output", is_flag=True, help="Emit only result.json on stdout.")
def onboard(
    source,
    ref,
    mode,
    recover,
    model,
    output_root,
    task_id,
    allowed_roots,
    pip_index_url,
    pip_extra_index_url,
    pip_trusted_host,
    pip_cache_dir,
    total_timeout,
    verify_timeout,
    max_model_calls,
    max_tool_calls,
    max_rebuilds,
    required_services,
    json_output,
):
    """Run full repository onboarding pipeline and deliver an Agent-Ready Workspace.

    Exit codes: DELIVERED=0, FAILED/NOT_DELIVERED=1, DELIVERED_UNVERIFIED=2, BLOCKED=3, INTERRUPTED=130.
    """

    def _progress(stage, msg):
        if not json_output:
            click.echo(f"[{stage}] {msg}", err=True)

    cfg = OnboardingConfig(
        output_root=output_root,
        task_id=task_id,
        ref=ref,
        mode=mode,
        recover=recover,
        model=model,
        allowed_roots=list(allowed_roots),
        pip_index_url=pip_index_url,
        pip_extra_index_url=pip_extra_index_url,
        pip_trusted_host=pip_trusted_host,
        pip_cache_dir=pip_cache_dir,
        total_timeout=total_timeout,
        verify_timeout=verify_timeout,
        max_model_calls=max_model_calls,
        max_tool_calls=max_tool_calls,
        max_rebuilds=max_rebuilds,
        required_services=list(required_services),
        progress_callback=_progress,
    )
    try:
        result = OnboardingPipeline().run(source, cfg)
    except (OSError, ValueError) as exc:
        raise click.ClickException(str(exc)) from exc

    if json_output:
        click.echo(json.dumps(result.model_dump(mode="json"), ensure_ascii=False, indent=2))
    else:
        click.echo(
            f"Onboard finished: task_status={result.task_status}, readiness={result.readiness}, "
            f"delivery={result.delivery_status}, workspace={result.workspace_dir}",
            err=True,
        )
        click.echo(str((Path(output_root) / result.task_id / "result.json").resolve()))

    code = onboard_exit_code(result)
    if code != 0:
        raise SystemExit(code)
