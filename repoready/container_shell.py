"""Phase 05 downstream CoreCoder container execution adapter (ContainerShell & ContainerBashTool)."""

from __future__ import annotations

import json
import threading
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path

import docker
from corecoder.tools.base import Tool

from .environment import VENV_PYTHON
from .schemas import WorkspaceManifest

_MAX_OUTPUT_CHARS = 16_000
_CONTAINER_WORKDIR = "/workspace/repository"
_VENV_BIN = str(Path(VENV_PYTHON).parent)


class ContainerShell:
    """Manage a sandboxed Docker container mounted to a workspace for downstream CoreCoder runs."""

    def __init__(
        self,
        workspace_dir: Path,
        image: str,
        *,
        network: bool = False,
        timeout: int = 120,
        memory_mb: int = 2048,
        cpus: float = 2.0,
        pids: int = 256,
        user: str | None = "10001:10001",
        extra_env: dict[str, str] | None = None,
        trace_path: Path | None = None,
        task_id: str | None = None,
        client=None,
    ):
        self.workspace_dir = Path(workspace_dir).resolve()
        if not self.workspace_dir.is_dir():
            raise ValueError(f"Workspace directory does not exist: {self.workspace_dir}")
        self.image = image
        self.network = network
        self.timeout = int(timeout)
        self.memory_mb = int(memory_mb)
        self.cpus = float(cpus)
        self.pids = int(pids)
        self.user = user
        self.extra_env = dict(extra_env or {})
        self.trace_path = Path(trace_path) if trace_path else None
        self.task_id = task_id or f"downstream-{uuid.uuid4().hex[:10]}"
        self._client = client
        self._owns_client = client is None
        self._container = None
        self._seq = 0

    @classmethod
    def from_workspace(
        cls,
        workspace_dir: Path,
        *,
        network: bool = False,
        timeout: int = 120,
        user: str | None = "10001:10001",
        extra_env: dict[str, str] | None = None,
        trace_path: Path | None = None,
        task_id: str | None = None,
        client=None,
    ) -> ContainerShell:
        """Create a ContainerShell backed by the verified candidate image in manifest.json."""
        ws = Path(workspace_dir).resolve()
        manifest_path = ws / ".repoready" / "manifest.json"
        if not manifest_path.is_file():
            raise ValueError(f"Missing workspace manifest: {manifest_path}")
        manifest = WorkspaceManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))
        if not manifest.image_id:
            raise ValueError("Workspace manifest does not specify an image_id")
        return cls(
            ws,
            manifest.image_id,
            network=network,
            timeout=timeout,
            user=user,
            extra_env=extra_env,
            trace_path=trace_path,
            task_id=task_id,
            client=client,
        )

    @classmethod
    def from_blank_image(
        cls,
        workspace_dir: Path,
        *,
        base_image: str = "python:3.12-slim-bookworm",
        network: bool = True,
        timeout: int = 180,
        user: str | None = "10001:10001",
        extra_env: dict[str, str] | None = None,
        trace_path: Path | None = None,
        task_id: str | None = None,
        client=None,
    ) -> ContainerShell:
        """Create a non-privileged blank Python base container for Experiment 3 Raw Repository baseline."""
        return cls(
            Path(workspace_dir).resolve(),
            base_image,
            network=network,
            timeout=timeout,
            user=user,
            extra_env=extra_env,
            trace_path=trace_path,
            task_id=task_id,
            client=client,
        )

    @property
    def client(self):
        if self._client is None:
            self._client = docker.from_env(version="auto", timeout=15)
        return self._client

    def start(self) -> ContainerShell:
        if self._container is not None:
            return self
        env = {
            "HOME": "/tmp",
            "PATH": f"{_VENV_BIN}:/usr/local/bin:/usr/bin:/bin",
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONUNBUFFERED": "1",
        }
        env.update(self.extra_env)
        kwargs = dict(
            image=self.image,
            command=["/bin/sh", "-c", "sleep 86400"],
            entrypoint=[],
            working_dir=_CONTAINER_WORKDIR,
            environment=env,
            labels={"repoready.task": self.task_id, "repoready.role": "downstream"},
            mem_limit=self.memory_mb * 1024 * 1024,
            memswap_limit=self.memory_mb * 1024 * 1024,
            nano_cpus=int(self.cpus * 1_000_000_000),
            pids_limit=self.pids,
            network_mode="bridge" if self.network else "none",
            privileged=False,
            mounts=[
                docker.types.Mount(_CONTAINER_WORKDIR, str(self.workspace_dir), type="bind", read_only=False)
            ],
            stdin_open=False,
            tty=False,
            detach=True,
        )
        if self.user:
            kwargs["user"] = self.user
            kwargs["cap_drop"] = ["ALL"]
            kwargs["security_opt"] = ["no-new-privileges:true"]
        self._container = self.client.containers.run(**kwargs)
        return self

    def run(self, command: str, *, timeout: int | None = None) -> dict:
        if self._container is None:
            self.start()
        limit = int(timeout or self.timeout)
        started = time.monotonic()
        holder: dict = {}

        def _exec():
            try:
                res = self._container.exec_run(
                    ["/bin/sh", "-c", command],
                    workdir=_CONTAINER_WORKDIR,
                    demux=True,
                )
                stdout_b, stderr_b = res.output if isinstance(res.output, tuple) else (res.output, b"")
                holder["exit_code"] = res.exit_code
                holder["stdout"] = (stdout_b or b"").decode("utf-8", errors="replace")
                holder["stderr"] = (stderr_b or b"").decode("utf-8", errors="replace")
            except Exception as exc:
                holder["error"] = str(exc)

        thread = threading.Thread(target=_exec, daemon=True)
        thread.start()
        thread.join(limit)
        duration = round(time.monotonic() - started, 3)

        if thread.is_alive():
            result = {
                "exit_code": None,
                "stdout": "",
                "stderr": f"Command timed out after {limit}s",
                "timed_out": True,
                "duration_s": duration,
            }
        elif "error" in holder:
            result = {
                "exit_code": None,
                "stdout": "",
                "stderr": holder["error"],
                "timed_out": False,
                "duration_s": duration,
            }
        else:
            stdout = holder.get("stdout", "")
            stderr = holder.get("stderr", "")
            if len(stdout) > _MAX_OUTPUT_CHARS:
                stdout = stdout[:_MAX_OUTPUT_CHARS] + "\n...[truncated]"
            if len(stderr) > _MAX_OUTPUT_CHARS:
                stderr = stderr[:_MAX_OUTPUT_CHARS] + "\n...[truncated]"
            result = {
                "exit_code": holder.get("exit_code"),
                "stdout": stdout,
                "stderr": stderr,
                "timed_out": False,
                "duration_s": duration,
            }

        self._record_trace(command, result)
        return result

    def _record_trace(self, command: str, result: dict) -> None:
        if self.trace_path is None:
            return
        self._seq += 1
        self.trace_path.parent.mkdir(parents=True, exist_ok=True)
        entry = {
            "task_id": self.task_id,
            "sequence": self._seq,
            "timestamp": datetime.now(UTC).isoformat(),
            "event_type": "container_shell_exec",
            "command": command,
            "exit_code": result["exit_code"],
            "timed_out": result["timed_out"],
            "duration_s": result["duration_s"],
            "stdout_preview": result["stdout"][:500],
            "stderr_preview": result["stderr"][:500],
        }
        with self.trace_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def close(self) -> None:
        if self._container is not None:
            try:
                self._container.remove(force=True)
            except Exception:
                pass
            self._container = None
        if self._owns_client and self._client is not None:
            try:
                self._client.close()
            except Exception:
                pass
            self._client = None

    def __enter__(self) -> ContainerShell:
        return self.start()

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


class ContainerBashTool(Tool):
    """CoreCoder-compatible bash tool that executes inside a ContainerShell."""

    name = "bash"
    description = (
        "Run a shell command inside the verified Docker workspace container at /workspace/repository."
    )
    parameters = {
        "type": "object",
        "properties": {
            "command": {"type": "string", "description": "Shell command to execute inside container"},
            "timeout": {"type": "integer", "description": "Optional timeout in seconds"},
        },
        "required": ["command"],
    }

    def __init__(self, shell: ContainerShell):
        self.shell = shell

    def execute(self, command: str, timeout: int | None = None, **kwargs) -> str:
        res = self.shell.run(command, timeout=timeout)
        parts = [f"exit_code: {res['exit_code']}"]
        if res["stdout"]:
            parts.append(f"stdout:\n{res['stdout']}")
        if res["stderr"]:
            parts.append(f"stderr:\n{res['stderr']}")
        return "\n".join(parts)
