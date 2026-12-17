"""Click orchestration for the Phase 01 read-only analysis pipeline."""

from __future__ import annotations

import json
import logging
import os
import tempfile
import uuid
from datetime import UTC, datetime
from pathlib import Path

import click

from .analyst import analyze_repository
from .build_cli import register as register_build_commands
from .model_config import load_model_environment, record_model_trace
from .pipeline import onboard as onboard_command
from .repository import RepositoryError, RepositoryLoader
from .runtime import AgentRuntime, ModelConfig, RuntimeLimits
from .schemas import AgentResult, AnalysisRun, RepositoryProfile

logger = logging.getLogger("repoready")


def _atomic_json(path, value):
    fd, temporary = tempfile.mkstemp(prefix=".profile-", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


@click.group()
@click.version_option()
@click.option(
    "--env-file",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="Explicit control-plane dotenv file; never discovered in target sources.",
)
def main(env_file):
    """Analyze repositories and build candidate environments inside Docker."""
    if env_file:
        load_model_environment(env_file)


@main.command()
@click.argument("source")
@click.option("--ref", default="HEAD", show_default=True, help="Branch, tag or commit to snapshot.")
@click.option("--static", "static_only", is_flag=True, help="Disable LLM; extract deterministic facts only.")
@click.option(
    "--output", type=click.Path(path_type=Path), help="Output directory, outside the source repository."
)
@click.option(
    "--allow-root",
    "allowed_roots",
    multiple=True,
    type=click.Path(path_type=Path),
    help="Allowed local repository root (repeatable; defaults to current directory).",
)
@click.option(
    "--model", envvar=["REPOREADY_MODEL", "CORECODER_MODEL"], help="Explicit OpenAI-compatible model."
)
@click.option(
    "--timeout",
    type=click.FloatRange(min=0, min_open=True),
    default=120,
    show_default=True,
    help="Hard wall-time budget for the analyst, in seconds.",
)
@click.option("--fetch-timeout", type=click.FloatRange(min=0, min_open=True), default=60, show_default=True)
@click.option("--max-model-calls", type=click.IntRange(min=1), default=12, show_default=True)
@click.option("--max-tool-calls", type=click.IntRange(min=1), default=24, show_default=True)
@click.option(
    "--structured-output",
    is_flag=True,
    help="Use native JSON Schema for final synthesis; requires compatible provider support.",
)
@click.option(
    "--context-tokens",
    type=click.IntRange(min=1),
    default=32_000,
    show_default=True,
    help="Model context window; includes estimated input, generation and protocol headroom.",
)
@click.option(
    "--max-output-tokens",
    type=click.IntRange(min=1),
    default=4096,
    show_default=True,
    help="Maximum generated tokens per model request.",
)
@click.option(
    "--max-bytes",
    type=click.IntRange(min=1),
    default=50 * 1024 * 1024,
    show_default=True,
    help="Maximum total regular-file bytes and bounded transfer budget.",
)
def analyze(
    source,
    ref,
    static_only,
    output,
    allowed_roots,
    model,
    timeout,
    fetch_timeout,
    max_model_calls,
    max_tool_calls,
    max_bytes,
    context_tokens,
    max_output_tokens,
    structured_output,
):
    """Analyze a public GitHub HTTPS URL or a local Git repository."""
    model = model or os.environ.get("REPOREADY_MODEL") or os.environ.get("CORECODER_MODEL")
    try:
        limits = RuntimeLimits(
            max_model_calls=max_model_calls,
            max_tool_calls=max_tool_calls,
            timeout=timeout,
            max_context_tokens=context_tokens,
            max_output_tokens=max_output_tokens,
        )
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc
    task_id = str(uuid.uuid4())
    output = (output or Path.home() / ".cache" / "repoready" / "runs" / task_id).resolve()
    local = "://" not in source and not source.startswith("git@")
    if local and output.is_relative_to(Path(source).resolve()):
        raise click.ClickException("Output must be outside the original repository")
    try:
        output.mkdir(parents=True, exist_ok=False)
    except FileExistsError as exc:
        raise click.ClickException(
            "Output directory must not already exist; choose a new run directory"
        ) from exc
    except OSError as exc:
        raise click.ClickException("Cannot create output directory") from exc
    trace_path = output / "analysis_trace.jsonl"

    def trace(operation, status, commit=None, **details):
        event = {
            "task_id": task_id,
            "event_id": str(uuid.uuid4()),
            "timestamp": datetime.now(UTC).isoformat(),
            "phase": "ANALYZING",
            "operation": operation,
            "status": status,
            "commit_sha": commit,
            **details,
        }
        # Trace is local metadata; model API keys/config objects are never serialized.
        with trace_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(event, ensure_ascii=False) + "\n")

    try:
        trace("load_repository", "running", requested_ref=ref)
        click.echo("ANALYZING: creating committed repository snapshot", err=True)
        snapshot = RepositoryLoader(
            output / "snapshots",
            allowed_roots=list(allowed_roots) or None,
            max_bytes=max_bytes,
            timeout=fetch_timeout,
        ).load(source, ref)
        trace("load_repository", "completed", snapshot.commit_sha, work_dir=snapshot.work_dir)
        runtime = None
        api_key = os.environ.get("OPENAI_API_KEY")
        if not static_only and model and api_key:
            config = ModelConfig(
                model=model,
                api_key=api_key,
                base_url=os.environ.get("OPENAI_BASE_URL"),
                request_timeout=timeout,
                structured_output=structured_output,
            )
            runtime = AgentRuntime(config, limits)
        click.echo(
            "ANALYZING: extracting static facts" + (" and running analyst" if runtime else ""), err=True
        )
        profile = analyze_repository(snapshot, runtime)
        if not static_only and runtime is None:
            profile.analysis = AnalysisRun(
                mode="static_fallback",
                model=model,
                result=AgentResult(
                    status="model_error",
                    error="Set OPENAI_API_KEY and REPOREADY_MODEL (or --model) for LLM analysis",
                ),
            )
            profile.uncertainties.append("LLM was not run: explicit model configuration is missing")
        if profile.analysis.result:
            result = profile.analysis.result
            record_model_trace(output / "trace.jsonl", result, profile.analysis.prompt_version)
            trace(
                "agent",
                result.status,
                snapshot.commit_sha,
                model=profile.analysis.model,
                prompt_version=profile.analysis.prompt_version,
                result=result.model_dump(),
            )
        profile = RepositoryProfile.model_validate(profile.model_dump())
        _atomic_json(output / "repository_profile.json", profile.model_dump(mode="json"))
        trace(
            "repository_profile",
            "completed",
            snapshot.commit_sha,
            mode=profile.analysis.mode,
            output=str(output / "repository_profile.json"),
        )
        click.echo(f"Analysis completed ({profile.analysis.mode}); commands remain unverified.", err=True)
        click.echo(str(output / "repository_profile.json"))
    except (RepositoryError, OSError, ValueError) as exc:
        logger.debug("Analysis failure type: %s", type(exc).__name__)
        trace("analysis", "failed", error_type=type(exc).__name__)
        raise click.ClickException(str(exc)) from exc


register_build_commands(main)
main.add_command(onboard_command)

if __name__ == "__main__":
    main()
