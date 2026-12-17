"""Trusted bootstrap image, bounded installation, and candidate environment checks."""

from __future__ import annotations

import hashlib
import io
import json
import os
import tarfile
import tempfile
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path

from packaging.specifiers import SpecifierSet
from packaging.version import Version

from .environment import VENV_PYTHON, BuildResult, installation_commands, validate_plan, validate_requirement
from .paths import redact_text


def _json(path, value):
    descriptor, name = tempfile.mkstemp(prefix=".artifact-", dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            stream.write(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _check_output(output, snapshot):
    resolved = output.resolve()
    if resolved.is_relative_to(snapshot.root.resolve()) or (
        "://" not in snapshot.source and resolved.is_relative_to(Path(snapshot.source).resolve())
    ):
        raise ValueError("Build output must be outside the source repository and snapshot")
    if output.is_symlink():
        raise ValueError("Build output must not be a symlink")
    for name in (
        "Dockerfile",
        "context.tar",
        "source_manifest.json",
        "build_result.json",
        "trace.jsonl",
        "build.log",
    ):
        if (output / name).exists() or (output / name).is_symlink():
            raise ValueError("Build artifact paths must be new and not symlinks")
    for name in ("repository_profile.json", "environment_plan.json"):
        if (output / name).is_symlink() or (output / (name + ".tmp")).exists():
            raise ValueError("JSON artifact paths must not use existing links or temporary files")


def build_context(snapshot, profile, plan, output):
    _check_output(output, snapshot)
    validate_plan(plan, profile, snapshot)
    output.mkdir(parents=True, exist_ok=True)
    dockerfile = "\n".join(
        [
            f"FROM {plan.base_image}",
            "ENV SOURCE_DATE_EPOCH=1704067200",
            "COPY --chown=10001:10001 repository/ /workspace/repository/",
            "COPY --chown=10001:10001 state/ /workspace/state/",
            "USER 10001:10001",
            "WORKDIR /workspace/repository",
            "ENV HOME=/tmp",
            "ENV PATH=/workspace/state/venv/bin:/usr/local/bin:/usr/bin:/bin",
            'CMD ["/usr/local/bin/python", "-I", "-c", "import time; time.sleep(86400)"]',
            "",
        ]
    )
    (output / "Dockerfile").write_text(dockerfile)
    manifest = {}
    copied_digest = hashlib.sha256()
    archive_path = output / "context.tar"
    with tarfile.open(archive_path, "w") as archive:

        def add(name, data, mode=0o644):
            info = tarfile.TarInfo(name)
            info.size, info.mode, info.mtime = len(data), mode, 1704067200
            archive.addfile(info, io.BytesIO(data))

        add("Dockerfile", dockerfile.encode())
        add("state/constraints.txt", ("\n".join(plan.constraints) + "\n").encode())
        add("state/build-constraints.txt", ("\n".join(plan.build_constraints) + "\n").encode())
        protected = []
        for value in plan.protected_requirements:
            requirement = validate_requirement(value)
            requirement.extras = set()
            protected.append(str(requirement))
        add("state/environment-constraints.txt", ("\n".join(protected) + "\n").encode())
        for path in sorted(snapshot.files):
            target = snapshot.root / path
            if target.is_symlink() or not target.resolve().is_relative_to(snapshot.root.resolve()):
                raise ValueError("Unsafe snapshot file")
            data = target.read_bytes()
            if len(data) > snapshot.max_file_bytes:
                raise ValueError("Snapshot file exceeds budget")
            # Build eligible Git bytes verbatim; only model-facing reads are redacted.
            executable = bool(target.stat().st_mode & 0o111)
            file_digest = hashlib.sha256(data)
            copied_digest.update(path.encode() + b"\0")
            copied_digest.update(b"x" if executable else b"-")
            copied_digest.update(file_digest.digest())
            manifest[path] = {
                "sha256": file_digest.hexdigest(),
                "executable": executable,
            }
            add("repository/" + path, data, 0o755 if executable else 0o644)
    if copied_digest.hexdigest() != plan.snapshot_digest:
        raise ValueError("Copied context does not match the planned snapshot")
    _json(output / "source_manifest.json", manifest)
    return archive_path


def smoke_commands(plan):
    yield (
        "python",
        [
            VENV_PYTHON,
            "-I",
            "-c",
            "import sys,json; "
            "print(json.dumps({'version':sys.version.split()[0],'executable':sys.executable}))",
        ],
    )
    yield "pip_check", [VENV_PYTHON, "-I", "-m", "pip", "check"]
    if plan.import_targets:
        yield (
            "imports",
            [
                VENV_PYTHON,
                "-I",
                "-c",
                (
                    "import sys; sys.path.insert(0, '/workspace/repository'); "
                    if not plan.install_project
                    else ""
                )
                + "import importlib; names = "
                + json.dumps(plan.import_targets)
                + "; [importlib.import_module(name) for name in names]; print(names)",
            ],
        )
    if plan.test_directories:
        yield (
            "pytest_collect",
            [
                VENV_PYTHON,
                "-I",
                "-m",
                "pytest",
                "--collect-only",
                "-q",
                "-p",
                "no:cacheprovider",
                "--",
                *plan.test_directories,
            ],
        )
    for number, command in enumerate(plan.test_commands):
        yield f"test_{number}", command


def build_environment(
    profile,
    snapshot,
    plan,
    output: Path,
    executor=None,
    *,
    network=True,
    timeout=600,
    smoke_timeout=120,
    deadline=None,
    install_timeout=None,
    project_build_timeout=None,
    verification_config=None,
):
    """BuildResult is a candidate result; READY is deliberately never produced."""
    from .sandbox import DockerExecutor, DockerOperationError

    output = Path(output)
    _check_output(output, snapshot)
    output.mkdir(parents=True, exist_ok=True)
    task_id = str(uuid.uuid4())
    result = BuildResult(
        task_id=task_id,
        commit_sha=profile.commit_sha,
        snapshot_digest=plan.snapshot_digest,
        plan_digest=hashlib.sha256(plan.model_dump_json().encode()).hexdigest(),
        status="FAILED",
    )
    started = time.monotonic()
    stage = "validation"
    owns_executor = executor is None
    install_timeout = timeout if install_timeout is None else install_timeout
    project_build_timeout = timeout if project_build_timeout is None else project_build_timeout
    for value in (install_timeout, project_build_timeout):
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not __import__("math").isfinite(value)
            or value <= 0
        ):
            raise ValueError("Stage timeouts must be finite positive numbers")
    result.execution_config = {
        "install_timeout": install_timeout,
        "project_build_timeout": project_build_timeout,
        "deadline": deadline,
        "pip_cache_mode": "read_only" if plan.pip_cache_dir else "disabled",
        "pip_cache_dir": plan.pip_cache_dir,
        "pip_cache_strategy": "read_only_seed_local_copy" if plan.pip_cache_dir else "disabled",
    }

    def trace(operation, **details):
        with (output / "trace.jsonl").open("a") as stream:
            stream.write(
                json.dumps(
                    {
                        "task_id": task_id,
                        "event_id": str(uuid.uuid4()),
                        "timestamp": datetime.now(UTC).isoformat(),
                        "commit_sha": profile.commit_sha,
                        "phase": "BUILDING",
                        "operation": operation,
                        **details,
                    }
                )
                + "\n"
            )

    try:
        validate_plan(plan, profile, snapshot)
        if plan.pip_cache_dir:
            cache = Path(plan.pip_cache_dir)
            if cache.resolve().is_relative_to(snapshot.root.resolve()) or (
                "://" not in snapshot.source
                and cache.resolve().is_relative_to(Path(snapshot.source).resolve())
            ):
                raise ValueError("Cache must be outside source and snapshot")
            cache.mkdir(parents=True, exist_ok=True)
            (cache / "wheels").mkdir(exist_ok=True)
        if executor:
            task_id = executor.task_id
            result.task_id = task_id
        _json(output / "repository_profile.json", profile.model_dump(mode="json"))
        _json(output / "environment_plan.json", plan.model_dump(mode="json"))
        if verification_config is not None:
            from .verifier import verification_config_hash

            result.verification_config_hash = verification_config_hash(verification_config)
            _json(output / "verification_config.json", verification_config.model_dump(mode="json"))
        context = build_context(snapshot, profile, plan, output)
        trace("plan_validated", plan_digest=result.plan_digest, build_network=network)
        executor = executor or DockerExecutor(
            output,
            timeout=timeout,
            task_id=task_id,
            deadline=deadline,
        )
        stage = "docker"
        executor.available()
        stage = "bootstrap"
        bootstrap = executor.prepare_image(context)
        result.base_image_id = getattr(executor, "base_image_id", None)
        result.image_digests = list(getattr(executor, "image_digests", ()))
        stage = "system"
        if plan.system_packages:
            bootstrap, system_results = executor.prepare_system_image(
                bootstrap, plan.system_packages, network=network
            )
            for execution in system_results:
                result.executions.append(execution)
                trace("execute", result=execution.model_dump())
                if execution.status != "SUCCESS":
                    result.status, result.failure_stage = execution.status, stage
                    return result
        container = executor.create(
            bootstrap,
            network=network,
            **({"pip_cache_dir": plan.pip_cache_dir} if plan.pip_cache_dir else {}),
        )
        for stage, command, user in installation_commands(plan):
            execution = executor.execute(
                container,
                command,
                stage=stage,
                user=user,
                environment=plan.build_environment,
                timeout=project_build_timeout if stage in {"project", "wheel"} else install_timeout,
            )
            result.executions.append(execution)
            trace("execute", result=execution.model_dump())
            if execution.status != "SUCCESS":
                result.status, result.failure_stage = execution.status, stage
                return result
        stage = "commit"
        result.image_id = executor.commit(container)
        if not executor.remove(container):
            result.cleanup_pending.append(container)
            raise DockerOperationError("Installer container removal is unconfirmed", stage="cleanup")
        trace("candidate_image", image_id=result.image_id)
        for stage, command in smoke_commands(plan):
            check = executor.create(result.image_id, readonly=True)
            try:
                execution = executor.execute(check, command, stage=stage, timeout=smoke_timeout)
                result.executions.append(execution)
                trace("execute", image_id=result.image_id, result=execution.model_dump())
            finally:
                # execute() may already have confirmed removal after a timeout or transport error.
                pending = set(getattr(executor, "cleanup_pending", [check]))
                if check in pending and not executor.remove(check):
                    result.cleanup_pending.append(check)
                    raise DockerOperationError("Check container removal is unconfirmed", stage="cleanup")
            if execution.status != "SUCCESS":
                result.status, result.failure_stage = execution.status, stage
                return result
            if stage == "python":
                actual = json.loads(execution.stdout)
                if not actual["version"].startswith(plan.python_version + ".") or (
                    profile.python_requires
                    and Version(actual["version"]) not in SpecifierSet(profile.python_requires)
                ):
                    raise ValueError("Actual Python version violates the plan or repository constraint")
                if actual["executable"] != VENV_PYTHON:
                    raise ValueError("Unexpected Python interpreter")
        result.status = "SUCCESS"
        return result
    except ValueError as exc:
        result.status = getattr(exc, "status", "DENIED" if stage == "validation" else "FAILED")
        result.failure_stage, result.error = getattr(exc, "stage", stage), redact_text(str(exc))
        return result
    except Exception as exc:
        # A transport loss may hide a completed daemon-side action; no blind retry.
        result.status, result.failure_stage = "UNKNOWN_OUTCOME", stage
        result.error = redact_text(f"{type(exc).__name__}: {exc}")
        return result
    finally:
        if executor and owns_executor:
            try:
                executor.close()
            except Exception as exc:
                result.status = "UNKNOWN_OUTCOME"
                result.error = redact_text(f"Resource cleanup could not be confirmed: {exc}")
        if executor:
            result.cleanup_pending = sorted(
                set(result.cleanup_pending) | set(getattr(executor, "cleanup_pending", []))
            )
        if result.cleanup_pending and result.status == "SUCCESS":
            result.status, result.failure_stage = "UNKNOWN_OUTCOME", "cleanup"
        result.duration = time.monotonic() - started
        _json(output / "build_result.json", result.model_dump(mode="json"))
        trace(
            "build_result", status=result.status, failure_stage=result.failure_stage, image_id=result.image_id
        )
