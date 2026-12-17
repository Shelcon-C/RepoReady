"""Phase 02 command orchestration, separate from read-only analyze."""

from __future__ import annotations

import os
import uuid
from pathlib import Path

import click

from .analyzer import analyze_static
from .builder import _json, build_environment
from .environment import VENV_PYTHON, EnvironmentPlan, validate_plan
from .model_config import record_model_trace
from .planner import PROMPT_VERSION, PlanningError, plan_environment
from .repository import RepositoryLoader
from .runtime import AgentRuntime, ModelConfig, RuntimeLimits


def options(function):
    definitions = [
        click.argument("source"),
        click.option("--ref", default=None, help="Git revision; defaults to supplied plan Commit or HEAD."),
        click.option("--mode", type=click.Choice(["static", "agent"]), default="static", show_default=True),
        click.option("--output", type=click.Path(path_type=Path)),
        click.option("--allow-root", "allowed_roots", multiple=True, type=click.Path(path_type=Path)),
        click.option("--model", envvar=["REPOREADY_MODEL", "CORECODER_MODEL"]),
        click.option("--agent-timeout", type=click.FloatRange(min=0, min_open=True), default=180),
        click.option("--context-tokens", type=click.IntRange(min=1), default=8192),
        click.option("--max-output-tokens", type=click.IntRange(min=1), default=2048),
        click.option("--structured-output", is_flag=True),
        click.option("--fetch-timeout", type=click.FloatRange(min=0, min_open=True), default=90),
        click.option("--pip-index-url", envvar="REPOREADY_PIP_INDEX_URL"),
        click.option("--pip-extra-index-url", envvar="REPOREADY_PIP_EXTRA_INDEX_URL"),
        click.option("--pip-trusted-host", envvar="REPOREADY_PIP_TRUSTED_HOST"),
        click.option("--pip-cache-dir", envvar="REPOREADY_PIP_CACHE_DIR", type=click.Path(path_type=Path)),
        click.option(
            "--run-tests", is_flag=True, help="In addition to collection, run the planned pytest directories."
        ),
    ]
    for definition in reversed(definitions):
        function = definition(function)
    return function


def _prepare(
    source,
    ref,
    mode,
    output,
    allowed_roots,
    model,
    agent_timeout,
    context_tokens,
    max_output_tokens,
    structured_output,
    fetch_timeout,
    run_tests,
    supplied_plan=None,
    pip_index_url=None,
    pip_extra_index_url=None,
    pip_trusted_host=None,
    pip_cache_dir=None,
):
    model = model or os.environ.get("REPOREADY_MODEL")
    output = (output or Path.home() / ".cache/repoready/runs" / str(uuid.uuid4())).resolve()
    if "://" not in source and output.is_relative_to(Path(source).resolve()):
        raise ValueError("Output must be outside the original repository")
    if output.exists():
        raise ValueError("Output directory must not already exist")
    runtime = None
    if mode == "agent" and supplied_plan is None:
        key = os.environ.get("OPENAI_API_KEY")
        if not key or not model:
            raise ValueError("Agent mode requires OPENAI_API_KEY and REPOREADY_MODEL (or --model)")
        runtime = AgentRuntime(
            ModelConfig(model, key, os.environ.get("OPENAI_BASE_URL"), agent_timeout, structured_output),
            RuntimeLimits(
                max_model_calls=4,
                timeout=agent_timeout,
                max_context_tokens=context_tokens,
                max_output_tokens=max_output_tokens,
            ),
        )
    output.mkdir(parents=True, exist_ok=False)
    snapshot = RepositoryLoader(
        output / "snapshots", allowed_roots=list(allowed_roots) or None, timeout=fetch_timeout
    ).load(source, ref or (supplied_plan.commit_sha if supplied_plan else "HEAD"))
    profile = analyze_static(snapshot)
    _json(output / "repository_profile.json", profile.model_dump(mode="json"))
    try:
        plan = supplied_plan or plan_environment(profile, snapshot, runtime)
        for key, value in (
            ("pip_index_url", pip_index_url),
            ("pip_extra_index_url", pip_extra_index_url),
            ("pip_trusted_host", pip_trusted_host),
            ("pip_cache_dir", str(pip_cache_dir.resolve()) if pip_cache_dir else None),
        ):
            if value is not None:
                setattr(plan, key, value)
        if plan.pip_cache_dir:
            plan.pip_cache_mode = "read_only"
        if run_tests and plan.test_directories:
            plan.test_commands = [[VENV_PYTHON, "-I", "-m", "pytest", "-q", "--", *plan.test_directories]]
        validate_plan(plan, profile, snapshot)
    except PlanningError as exc:
        if exc.result:
            record_model_trace(output / "trace.jsonl", exc.result, PROMPT_VERSION)
        _json(
            output / "planning_failure.json",
            {"error": str(exc), "result": exc.result.model_dump(mode="json") if exc.result else None},
        )
        raise
    _json(output / "environment_plan.json", plan.model_dump(mode="json"))
    return output, snapshot, profile, plan


@click.command()
@options
def plan(**kwargs):
    """Plan a pip environment without executing target code."""
    try:
        output, _, _, planned = _prepare(**kwargs)
        if planned.agent_result:
            record_model_trace(output / "trace.jsonl", planned.agent_result, planned.prompt_version)
        click.echo(f"Planning completed ({planned.mode}); configuration remains unverified.", err=True)
        click.echo(str(output / "environment_plan.json"))
    except (OSError, ValueError) as exc:
        raise click.ClickException(str(exc)) from exc


@click.command()
@options
@click.option(
    "--plan",
    "plan_path",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="Use an edited plan; reload its exact Commit before revalidation.",
)
@click.option(
    "--build-network/--no-build-network",
    default=True,
    show_default=True,
    help="Allow dependency downloads during installation only.",
)
@click.option("--build-timeout", type=click.FloatRange(min=0, min_open=True), default=600, show_default=True)
@click.option(
    "--install-timeout", type=click.FloatRange(min=0, min_open=True), default=900, show_default=True
)
@click.option(
    "--project-build-timeout", type=click.FloatRange(min=0, min_open=True), default=600, show_default=True
)
@click.option("--smoke-timeout", type=click.FloatRange(min=0, min_open=True), default=120, show_default=True)
@click.option("--recover", type=click.Choice(["rule_based", "agent", "agent_rag"]), default=None)
@click.option("--max-rebuilds", type=click.IntRange(min=0, max=10), default=2, show_default=True)
@click.option(
    "--recovery-timeout",
    type=click.FloatRange(min=0, min_open=True, max=86400),
    default=900,
    show_default=True,
)
@click.option("--recovery-model-calls", type=click.IntRange(min=1, max=100), default=8, show_default=True)
@click.option("--recovery-tool-calls", type=click.IntRange(min=1, max=100), default=32, show_default=True)
@click.option(
    "--verify",
    "run_verify",
    is_flag=True,
    default=False,
    help="Run Independent Verifier once after candidate build/recovery succeeds. "
    "Exit codes: READY=0, FAILED=1, PARTIAL=2, BLOCKED=3, NOT_VERIFIED=4.",
)
@click.option(
    "--verify-timeout",
    type=click.IntRange(min=1, max=86400),
    default=120,
    show_default=True,
    help="Test execution timeout in seconds for independent verification.",
)
@click.option(
    "--require-service",
    "required_services",
    multiple=True,
    help="Declare required external service (marks verification BLOCKED when unavailable).",
)
def build(
    plan_path,
    build_network,
    build_timeout,
    smoke_timeout,
    recover,
    max_rebuilds,
    recovery_timeout,
    recovery_model_calls,
    recovery_tool_calls,
    run_verify,
    verify_timeout,
    required_services,
    **kwargs,
):
    """Build and smoke-check a candidate Docker environment; never declares READY."""
    try:
        install_timeout = kwargs.pop("install_timeout")
        project_build_timeout = kwargs.pop("project_build_timeout")
        kwargs["model"] = kwargs["model"] or os.environ.get("REPOREADY_MODEL")
        diagnostic_runtime = None
        if recover in {"agent", "agent_rag"}:
            key = os.environ.get("OPENAI_API_KEY")
            if not key or not kwargs["model"]:
                raise ValueError("Agent recovery requires OPENAI_API_KEY and REPOREADY_MODEL (or --model)")
            diagnostic_runtime = AgentRuntime(
                ModelConfig(
                    kwargs["model"],
                    key,
                    os.environ.get("OPENAI_BASE_URL"),
                    kwargs["agent_timeout"],
                    kwargs["structured_output"],
                ),
                RuntimeLimits(
                    max_model_calls=min(4, recovery_model_calls),
                    max_tool_calls=recovery_tool_calls,
                    timeout=kwargs["agent_timeout"],
                    max_context_tokens=kwargs["context_tokens"],
                    max_output_tokens=kwargs["max_output_tokens"],
                ),
            )
        from .verifier import (
            READINESS_EXIT_CODES,
            IndependentVerifier,
            build_verification_config,
            verify_run_directory,
        )

        supplied = EnvironmentPlan.model_validate_json(plan_path.read_text()) if plan_path else None
        output, snapshot, profile, planned = _prepare(**kwargs, supplied_plan=supplied)
        v_config = build_verification_config(
            profile,
            planned,
            snapshot,
            test_timeout_s=verify_timeout,
            required_services=list(required_services),
        )
        if recover:
            from .recovery import RecoveryLimits, run_recovery
            from .retrieval import KnowledgeRetriever

            report = run_recovery(
                profile,
                snapshot,
                planned,
                output,
                mode=recover,
                runtime=diagnostic_runtime,
                retriever=KnowledgeRetriever(python_version=planned.python_version, platform="linux")
                if recover == "agent_rag"
                else None,
                limits=RecoveryLimits(
                    max_rebuilds, recovery_timeout, recovery_model_calls, recovery_tool_calls
                ),
                network=build_network,
                build_timeout=build_timeout,
                smoke_timeout=smoke_timeout,
                install_timeout=install_timeout,
                project_build_timeout=project_build_timeout,
                verification_config=v_config,
            )
            if planned.agent_result:
                record_model_trace(output / "trace.jsonl", planned.agent_result, planned.prompt_version)
            click.echo(
                f"Recovery {report['status']}; reason={report['termination_reason']}; readiness=NOT_VERIFIED",
                err=True,
            )
            click.echo(str(output / "recovery_report.json"))
            if report["status"] not in {"RECOVERED", "INITIAL_SUCCESS"}:
                raise click.ClickException("Recovery stopped; inspect the retained report and logs")
            if run_verify:
                v_report = verify_run_directory(
                    output,
                    output_dir=output,
                    required_services=list(required_services),
                    test_timeout_s=verify_timeout,
                )
                click.echo(f"Verification readiness={v_report.readiness}", err=True)
                click.echo(str(output / "verification_report.json"))
                code = READINESS_EXIT_CODES[v_report.readiness]
                if code != 0:
                    raise SystemExit(code)
            return
        result = build_environment(
            profile,
            snapshot,
            planned,
            output,
            network=build_network,
            timeout=build_timeout,
            smoke_timeout=smoke_timeout,
            install_timeout=install_timeout,
            project_build_timeout=project_build_timeout,
            verification_config=v_config,
        )
        if planned.agent_result:
            record_model_trace(output / "trace.jsonl", planned.agent_result, planned.prompt_version)
        click.echo(
            f"Build {result.status}; readiness={result.readiness}; failure_stage={result.failure_stage}",
            err=True,
        )
        click.echo(str(output / "build_result.json"))
        if result.status != "SUCCESS":
            raise click.ClickException(
                result.error or f"Build {result.status} at {result.failure_stage}; inspect saved logs"
            )
        if run_verify:
            v_report = IndependentVerifier().verify(
                profile,
                planned,
                result,
                v_config,
                output_dir=output,
            )
            click.echo(f"Verification readiness={v_report.readiness}", err=True)
            click.echo(str(output / "verification_report.json"))
            code = READINESS_EXIT_CODES[v_report.readiness]
            if code != 0:
                raise SystemExit(code)
    except (OSError, ValueError) as exc:
        raise click.ClickException(str(exc)) from exc


@click.command()
@click.argument("run_dir", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option(
    "--output",
    type=click.Path(file_okay=False, path_type=Path),
    default=None,
    help="Output directory for verification artifacts (defaults to run_dir).",
)
@click.option(
    "--test-timeout",
    type=click.IntRange(min=1, max=86400),
    default=None,
    help="Override test execution timeout in seconds.",
)
@click.option(
    "--require-service",
    "required_services",
    multiple=True,
    help="Declare required external service (marks verification BLOCKED when unavailable).",
)
def verify(run_dir, output, test_timeout, required_services):
    """Run deterministic Independent Verifier on a candidate build or recovery directory.

    Exit codes: READY=0, FAILED=1, PARTIAL=2, BLOCKED=3, NOT_VERIFIED=4.
    """
    from .verifier import READINESS_EXIT_CODES, verify_run_directory

    try:
        report = verify_run_directory(
            run_dir,
            output_dir=output,
            required_services=list(required_services) or None,
            test_timeout_s=test_timeout,
        )
    except (OSError, ValueError) as exc:
        raise click.ClickException(str(exc)) from exc
    target = (output or run_dir).resolve()
    click.echo(f"Verification readiness={report.readiness}", err=True)
    click.echo(str(target / "verification_report.json"))
    code = READINESS_EXIT_CODES[report.readiness]
    if code != 0:
        raise SystemExit(code)


def register(group):
    group.add_command(plan)
    group.add_command(build)
    group.add_command(verify)
