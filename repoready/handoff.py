"""Phase 05 context generation, AGENTS.md, workspace export, manifest, and workspace validation."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
import uuid
from pathlib import Path, PurePosixPath

from .environment import VENV_PYTHON, EnvironmentPlan
from .repository import RepositorySnapshot
from .sandbox import DockerExecutor, DockerOperationError
from .schemas import (
    DeliveryStatus,
    RepositoryProfile,
    VerificationReport,
    VerifiedCommand,
    WorkspaceManifest,
)

_SENSITIVE_NAMES = {
    ".env",
    ".npmrc",
    ".pypirc",
    ".netrc",
    "id_rsa",
    "id_ed25519",
    "credentials.json",
}
_SENSITIVE_SUFFIXES = (".pem", ".key", ".p12", ".pfx")
_PATH_TOKEN_RE = re.compile(r"`([A-Za-z0-9_./-]+(?:/[A-Za-z0-9_./-]+|\.[A-Za-z0-9]+))`")
_MAX_AGENTS_CHARS = 7500  # ~2,000 tokens budget


def atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(content)
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)


def atomic_write_json(path: Path, value: object) -> None:
    atomic_write_text(path, json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _is_sensitive_path(rel_path: str) -> bool:
    parts = PurePosixPath(rel_path).parts
    for part in parts:
        lower = part.lower()
        if lower in _SENSITIVE_NAMES or lower.startswith(".env."):
            return True
        if lower.endswith(_SENSITIVE_SUFFIXES):
            return True
    return False


def extract_verified_commands(
    profile: RepositoryProfile,
    plan: EnvironmentPlan,
    report: VerificationReport,
) -> list[VerifiedCommand]:
    """Extract container-verified commands strictly from VerificationReport checks."""
    commands: list[VerifiedCommand] = []
    seen_commands: set[tuple[str, ...]] = set()

    purpose_map = {
        "test_execution": "run tests",
        "test_collection": "collect tests",
        "dependencies": "check dependency consistency",
        "imports": "verify package imports",
    }

    for check in report.checks:
        if check.name not in purpose_map or not check.command:
            continue
        # Strip temporary --junitxml flag from user-facing command while preserving test scope
        cleaned = [arg for arg in check.command if not arg.startswith("--junitxml=")]
        key = tuple(cleaned)
        if key in seen_commands:
            continue
        seen_commands.add(key)
        status = (
            "VERIFIED"
            if check.status == "PASSED"
            else ("FAILED" if check.status == "FAILED" else "UNVERIFIED")
        )
        commands.append(
            VerifiedCommand(
                purpose=purpose_map[check.name],
                command=cleaned,
                cwd="/workspace/repository",
                environment="container",
                status=status,
                evidence=f"verification_report.json#checks/{check.name}",
            )
        )

    # Candidate commands from README/CI are NEVER marked VERIFIED
    for cand in profile.command_candidates:
        tokens = cand.command.strip().split()
        if not tokens:
            continue
        key = tuple(tokens)
        if key in seen_commands:
            continue
        seen_commands.add(key)
        commands.append(
            VerifiedCommand(
                purpose=f"candidate {cand.kind} command (from repository docs/CI)",
                command=tokens,
                cwd="/workspace/repository",
                environment="unknown",
                status="UNVERIFIED",
                evidence=None,
            )
        )
    return commands


def build_module_map(profile: RepositoryProfile, existing_paths: set[str]) -> list[dict]:
    """Convert RepositoryProfile module info + semantic roles to L1 module_map.json."""
    roles = {}
    if profile.semantic_analysis:
        for item in profile.semantic_analysis.module_roles:
            roles[item.path] = item.responsibility

    entries: list[dict] = []
    for mod in profile.module_map:
        if mod.path not in existing_paths:
            continue
        entries.append(
            {
                "path": mod.path,
                "module_name": mod.module_name,
                "responsibility": roles.get(mod.path, ""),
                "classes": mod.classes[:12],
                "functions": mod.functions[:12],
                "test_paths": profile.test_directories,
            }
        )
    return entries


def validate_referenced_paths(text: str, existing_paths: set[str]) -> tuple[str, list[str]]:
    """Remove lines referencing nonexistent repository paths and report dropped paths."""
    existing_dirs = set()
    for p in existing_paths:
        cur = PurePosixPath(p).parent
        while str(cur) not in {".", ""}:
            existing_dirs.add(cur.as_posix())
            cur = cur.parent
    allowed = existing_paths | existing_dirs

    kept_lines: list[str] = []
    dropped: list[str] = []
    for line in text.splitlines():
        bad_on_line = []
        for match in _PATH_TOKEN_RE.finditer(line):
            token = match.group(1).strip("/")
            # Ignore internal .repoready/ pointers, container paths, and flags/modules without slash/ext
            if token.startswith((".repoready", "/workspace", "/usr", "python")):
                continue
            if token.startswith("verification_report.json"):
                continue
            if "/" not in token and not token.endswith((".py", ".toml", ".cfg", ".ini", ".txt", ".md")):
                continue
            if token not in allowed:
                bad_on_line.append(token)
        if bad_on_line:
            dropped.extend(bad_on_line)
            continue
        kept_lines.append(line)
    return "\n".join(kept_lines) + "\n", dropped


def generate_agents_md(
    profile: RepositoryProfile,
    plan: EnvironmentPlan,
    report: VerificationReport,
    verified_commands: list[VerifiedCommand],
    module_map: list[dict],
    existing_paths: set[str],
    *,
    overview_override: str | None = None,
) -> tuple[str, list[str]]:
    """Generate concise, evidence-grounded AGENTS.md (<= ~2,000 tokens)."""
    overview = (
        overview_override
        or (profile.semantic_analysis.project_summary if profile.semantic_analysis else None)
        or profile.project_summary
        or f"Python repository `{profile.project_name}` at commit `{profile.commit_sha[:12]}`."
    )

    lines = [
        "# Project Instructions",
        "",
        "## Overview",
        "",
        overview.strip(),
        "",
        "## Environment",
        "",
        f"- **Python**: `{plan.python_version}` (constraint: `{profile.python_requires or 'unspecified'}`)",
        f"- **Base Image**: `{plan.base_image}`",
        f"- **Virtualenv Interpreter (Container)**: `{VENV_PYTHON}`",
        "- **Working Directory (Container)**: `/workspace/repository`",
        f"- **Readiness Status**: `{report.readiness}`",
    ]
    if plan.system_packages:
        lines.append(f"- **System Packages**: {', '.join(f'`{p}`' for p in plan.system_packages)}")

    lines.extend(["", "## Repository Map", ""])
    if profile.source_directories:
        valid_src = [
            d
            for d in profile.source_directories
            if d in existing_paths or any(p.startswith(d + "/") for p in existing_paths)
        ]
        if valid_src:
            lines.append("- **Source Directories**: " + ", ".join(f"`{d}`" for d in valid_src))
    if profile.test_directories:
        valid_tst = [
            d
            for d in profile.test_directories
            if d in existing_paths or any(p.startswith(d + "/") for p in existing_paths)
        ]
        if valid_tst:
            lines.append("- **Test Directories**: " + ", ".join(f"`{d}`" for d in valid_tst))
    for entry in module_map[:15]:
        role = f" — {entry['responsibility']}" if entry.get("responsibility") else ""
        lines.append(f"- `{entry['path']}`{role}")

    verified = [c for c in verified_commands if c.status == "VERIFIED"]
    unverified = [c for c in verified_commands if c.status == "UNVERIFIED"]
    failed_cmds = [c for c in verified_commands if c.status == "FAILED"]

    lines.extend(["", "## Verified Commands", ""])
    if verified:
        for cmd in verified:
            rendered = " ".join(cmd.command)
            lines.append(f"- **{cmd.purpose}** (`{cmd.environment}`, evidence: `{cmd.evidence}`):")
            lines.append(f"  ```bash\n  {rendered}\n  ```")
    else:
        lines.append("- No commands have passed independent verification yet.")

    if unverified:
        lines.extend(["", "### Unverified Candidate Commands (Not Executed)", ""])
        for cmd in unverified[:6]:
            lines.append(f"- `[UNVERIFIED]` {cmd.purpose}: `{' '.join(cmd.command)}`")

    lines.extend(["", "## Testing", ""])
    if report.test_summary:
        ts = report.test_summary
        lines.append(
            f"- Collected: `{ts.get('collected', 0)}`, Passed: `{ts.get('passed', 0)}`, "
            f"Failures: `{ts.get('failures', 0)}`, Errors: `{ts.get('errors', 0)}`, "
            f"Skipped: `{ts.get('skipped', 0)}`"
        )
    if failed_cmds:
        for cmd in failed_cmds:
            lines.append(f"- `[FAILED]` {cmd.purpose}: `{' '.join(cmd.command)}`")

    lines.extend(["", "## Known Limitations", ""])
    limitations: list[str] = list(report.limitations)
    if report.readiness == "PARTIAL":
        failed_ids = report.test_summary.get("failed_test_ids") or []
        if failed_ids:
            limitations.append(
                f"PARTIAL readiness: {len(failed_ids)} failing test(s) observed: "
                + ", ".join(failed_ids[:10])
            )
    if not limitations:
        limitations.append("DevContainer configuration has not been tested with Dev Container CLI.")
    for item in limitations:
        lines.append(f"- {item}")

    lines.extend(
        [
            "",
            "## More Context",
            "",
            "- `.repoready/module_map.json`: Detailed module map and entry points",
            "- `.repoready/verified_commands.json`: Machine-readable verified/unverified commands",
            "- `.repoready/verification_report.json`: Full independent verification report",
            "- `.repoready/readiness_report.md`: Human-readable verification summary",
            "- `.repoready/manifest.json`: Workspace artifact digests and image metadata",
        ]
    )

    raw_text = "\n".join(lines) + "\n"
    cleaned, dropped = validate_referenced_paths(raw_text, existing_paths)
    if len(cleaned) > _MAX_AGENTS_CHARS:
        cleaned = cleaned[: _MAX_AGENTS_CHARS - 40].rstrip() + "\n\n*(Truncated to token budget.)*\n"
    return cleaned, dropped


def _render_devcontainer_json(profile: RepositoryProfile) -> dict:
    return {
        "name": f"RepoReady: {profile.project_name}",
        "build": {"dockerfile": "Dockerfile", "context": ".."},
        "workspaceFolder": "/workspace/repository",
        "remoteUser": "repoready",
        "customizations": {
            "vscode": {
                "settings": {
                    "python.defaultInterpreterPath": VENV_PYTHON,
                }
            }
        },
    }


def _render_devcontainer_dockerfile(plan: EnvironmentPlan) -> str:
    lines = [
        f"FROM {plan.base_image}",
        "RUN groupadd -g 10001 repoready && useradd -u 10001 -g 10001 -m repoready",
        "WORKDIR /workspace/repository",
        "COPY --chown=10001:10001 . /workspace/repository",
        "USER 10001:10001",
    ]
    return "\n".join(lines) + "\n"


def export_workspace(
    snapshot: RepositorySnapshot,
    profile: RepositoryProfile,
    plan: EnvironmentPlan,
    report: VerificationReport,
    workspace_dir: Path,
    *,
    delivery_status: DeliveryStatus,
    run_dir: Path | None = None,
    dockerfile_text: str | None = None,
) -> WorkspaceManifest:
    """Export fixed-commit snapshot + AGENTS.md + DevContainer + .repoready/ manifest."""
    workspace_dir = Path(workspace_dir).resolve()
    if workspace_dir.exists():
        raise ValueError(f"Workspace output directory already exists: {workspace_dir}")
    if workspace_dir.is_relative_to(snapshot.root.resolve()):
        raise ValueError("Workspace output directory must be outside source repository")

    workspace_dir.mkdir(parents=True, exist_ok=False)
    src_root = snapshot.root.resolve()
    existing_paths: set[str] = set()

    for rel in sorted(snapshot.files):
        if _is_sensitive_path(rel):
            continue
        src = snapshot.root / rel
        if src.is_symlink() or not src.resolve().is_relative_to(src_root):
            raise ValueError(f"Refusing to export symlink or escaping path: {rel}")
        if not src.is_file():
            continue
        dst = workspace_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        existing_paths.add(rel)

    rr_dir = workspace_dir / ".repoready"
    rr_dir.mkdir(parents=True, exist_ok=True)

    verified_commands = extract_verified_commands(profile, plan, report)
    module_map = build_module_map(profile, existing_paths)
    agents_md, dropped_paths = generate_agents_md(
        profile, plan, report, verified_commands, module_map, existing_paths
    )

    limitations = list(report.limitations)
    if dropped_paths:
        limitations.append(f"Dropped nonexistent paths during AGENTS.md validation: {dropped_paths}")

    has_existing_agents = any(PurePosixPath(p).name.lower() == "agents.md" for p in existing_paths)
    if has_existing_agents:
        agents_rel = ".repoready/AGENT_CONTEXT.md"
        limitations.append(
            "Repository already contains AGENTS.md; preserved original and wrote .repoready/AGENT_CONTEXT.md"
        )
    else:
        agents_rel = "AGENTS.md"
    atomic_write_text(workspace_dir / agents_rel, agents_md)

    # DevContainer files (never overwrite existing .devcontainer/)
    has_existing_dc = any(p.startswith(".devcontainer/") for p in existing_paths)
    dc_base = (rr_dir / "devcontainer_candidate") if has_existing_dc else (workspace_dir / ".devcontainer")
    if has_existing_dc:
        limitations.append(
            "Repository already contains .devcontainer/; preserved original and wrote "
            ".repoready/devcontainer_candidate/"
        )
    dc_base.mkdir(parents=True, exist_ok=True)
    atomic_write_text(dc_base / "Dockerfile", dockerfile_text or _render_devcontainer_dockerfile(plan))
    atomic_write_json(dc_base / "devcontainer.json", _render_devcontainer_json(profile))

    # .repoready/ structured artifacts
    atomic_write_json(rr_dir / "repository_profile.json", profile.model_dump(mode="json"))
    atomic_write_json(rr_dir / "environment_plan.json", plan.model_dump(mode="json"))
    atomic_write_json(rr_dir / "module_map.json", module_map)
    atomic_write_json(
        rr_dir / "verified_commands.json",
        [cmd.model_dump(mode="json") for cmd in verified_commands],
    )
    atomic_write_json(rr_dir / "verification_report.json", report.model_dump(mode="json"))

    from .verifier import render_readiness_markdown

    atomic_write_text(rr_dir / "readiness_report.md", render_readiness_markdown(report))

    if run_dir is not None:
        for extra in ("evidence.jsonl", "trace.jsonl"):
            extra_src = Path(run_dir) / extra
            if extra_src.is_file():
                shutil.copy2(extra_src, rr_dir / extra)

    artifact_rels = [
        agents_rel,
        ".repoready/repository_profile.json",
        ".repoready/environment_plan.json",
        ".repoready/module_map.json",
        ".repoready/verified_commands.json",
        ".repoready/verification_report.json",
        ".repoready/readiness_report.md",
        str((dc_base / "Dockerfile").relative_to(workspace_dir).as_posix()),
        str((dc_base / "devcontainer.json").relative_to(workspace_dir).as_posix()),
    ]
    artifacts = {
        rel: file_sha256(workspace_dir / rel) for rel in artifact_rels if (workspace_dir / rel).is_file()
    }
    v_report_hash = file_sha256(rr_dir / "verification_report.json")

    manifest = WorkspaceManifest(
        repository_url=profile.repository_url,
        commit_sha=profile.commit_sha,
        image_id=report.image_id,
        environment_plan_hash=report.environment_plan_hash,
        verification_report_hash=v_report_hash,
        readiness=report.readiness,
        delivery_status=delivery_status,
        devcontainer_validated=False,
        artifacts=artifacts,
        launch_requirements=[
            f"Docker image {report.image_id}" if report.image_id else "No candidate image",
            f"Container Python interpreter: {VENV_PYTHON}",
        ],
        limitations=limitations,
    )
    atomic_write_json(rr_dir / "manifest.json", manifest.model_dump(mode="json"))
    return manifest


def validate_workspace(
    workspace_dir: Path,
    *,
    expected_task_id: str | None = None,
    executor: DockerExecutor | None = None,
    log_dir: Path | None = None,
    timeout_s: int = 120,
) -> tuple[bool, list[str]]:
    """Validate exported workspace independently from its own directory."""
    workspace_dir = Path(workspace_dir).resolve()
    manifest_path = workspace_dir / ".repoready" / "manifest.json"
    commands_path = workspace_dir / ".repoready" / "verified_commands.json"
    errors: list[str] = []

    if not manifest_path.is_file():
        return False, [f"Missing manifest: {manifest_path}"]
    manifest = WorkspaceManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))

    # 1. Verify all delivered artifact digests
    for rel, expected_sha in manifest.artifacts.items():
        target = workspace_dir / rel
        if not target.is_file():
            errors.append(f"Missing delivered artifact: {rel}")
            continue
        actual = file_sha256(target)
        if actual != expected_sha:
            errors.append(f"Artifact digest mismatch for {rel}")
    if errors:
        return False, errors

    if not manifest.image_id:
        return False, ["Workspace manifest has no image_id"]

    # 2. Launch fresh offline container mounting exported workspace_dir at /workspace/repository
    verified_cmds: list[VerifiedCommand] = []
    if commands_path.is_file():
        raw = json.loads(commands_path.read_text(encoding="utf-8"))
        verified_cmds = [
            VerifiedCommand.model_validate(item) for item in raw if item.get("status") == "VERIFIED"
        ]

    owns_executor = executor is None
    if executor is None:
        resolved_logs = (log_dir or (workspace_dir.parent / "workspace_validation_logs")) / uuid.uuid4().hex[
            :8
        ]
        executor = DockerExecutor(resolved_logs, timeout=max(timeout_s + 60, 180))

    container_id = None
    try:
        executor.available()
        if expected_task_id and hasattr(executor, "register_candidate_image"):
            executor.register_candidate_image(manifest.image_id, expected_task_id)
        container_id = executor.create(
            manifest.image_id,
            network=False,
            readonly=True,
            workspace_mount=workspace_dir,
        )
        # Always confirm virtualenv interpreter is intact after bind mount
        py_res = executor.execute(
            container_id,
            [VENV_PYTHON, "-I", "-c", "import sys; print(sys.executable)"],
            stage="workspace_python",
            timeout=30,
        )
        if py_res.status != "SUCCESS" or VENV_PYTHON not in py_res.stdout:
            errors.append(f"Virtualenv interpreter check failed after workspace mount: {py_res.status}")
            return False, errors

        for idx, cmd in enumerate(verified_cmds):
            res = executor.execute(
                container_id,
                cmd.command,
                stage=f"workspace_cmd_{idx}",
                timeout=timeout_s,
            )
            if res.status != "SUCCESS" or res.exit_code != 0:
                errors.append(
                    f"Verified command failed in workspace ({cmd.purpose}): "
                    f"status={res.status}, exit={res.exit_code}"
                )
        return not errors, errors
    except (DockerOperationError, ValueError) as exc:
        errors.append(f"Workspace container validation failed: {exc}")
        return False, errors
    finally:
        if container_id is not None:
            pending = set(getattr(executor, "cleanup_pending", [container_id]))
            if container_id in pending:
                executor.remove(container_id)
        if owns_executor:
            executor.close()
