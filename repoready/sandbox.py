"""Task-owned Docker execution; target code never runs on the controller host."""

from __future__ import annotations

import json
import math
import re
import tarfile
import threading
import time
import uuid
from pathlib import Path, PurePosixPath

import docker
from docker.auth import AuthConfig
from docker.errors import NotFound
from docker.utils.proxy import ProxyConfig

from .environment import BUILD_VARIABLES, SYSTEM_PACKAGES, BuildExecutionResult

_IMAGE_ID = re.compile(r"sha256:[0-9a-f]{64}\Z")
_SAFE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}\Z")
_USER = "10001:10001"
_ENV = {
    "HOME": "/tmp",
    "PATH": "/workspace/state/venv/bin:/usr/local/bin:/usr/bin:/bin",
    "LANG": "C.UTF-8",
    "PYTHONDONTWRITEBYTECODE": "1",
    "PYTHONUNBUFFERED": "1",
    "PIP_DISABLE_PIP_VERSION_CHECK": "1",
    "PIP_NO_INPUT": "1",
    "SOURCE_DATE_EPOCH": "1704067200",
    "COVERAGE_FILE": "/tmp/.coverage",
}
_IDLE = ["/usr/local/bin/python", "-I", "-c", "import time; time.sleep(86400)"]
_APT_CAPABILITIES = ["CHOWN", "DAC_OVERRIDE", "FOWNER", "SETUID", "SETGID"]
_ROOT_ENV = {
    "HOME": "/tmp",
    "PATH": "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
    "LANG": "C.UTF-8",
    "DEBIAN_FRONTEND": "noninteractive",
}


class DockerUnavailable(ValueError):
    """Docker is required; host execution is never a fallback."""


class DockerOperationError(ValueError):
    def __init__(self, message, *, status="UNKNOWN_OUTCOME", stage="image", log_ref=None):
        super().__init__(message)
        self.status, self.stage, self.log_ref = status, stage, log_ref


class _LogLimit(ValueError):
    pass


class _AnonymousAuthConfig(AuthConfig):
    """An intentionally anonymous configuration must never trigger SDK reload.

    docker-py's build API treats an empty AuthConfig as uninitialized and reads
    the user's credential store again. This initialized empty configuration
    keeps the SDK header builder credential-free, including credential helpers.
    """

    @property
    def is_empty(self):
        return False


def _positive(value, name, maximum):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite positive number")
    if not math.isfinite(value) or value <= 0 or value > maximum:
        raise ValueError(f"{name} must be finite and within (0, {maximum}]")
    return value


class DockerExecutor:
    """An executor owns only its uniquely labelled containers and images.

    ``client`` is an injectable Docker SDK transport, not a target-controlled
    option. Builds only copy the trusted snapshot; downloads happen in explicitly
    network-enabled, non-root containers. ``close`` retains committed images.
    """

    MAX_LOG_BYTES = 128 * 1024 * 1024
    MAX_EXCERPT_BYTES = 1024 * 1024

    def __init__(
        self,
        output: Path,
        *,
        timeout: float = 600,
        memory_mb: int = 4096,
        cpus: float = 2,
        pids: int = 256,
        task_id: str | None = None,
        client=None,
        deadline=None,
        commit_timeout: float = 300.0,
    ):
        self.timeout = float(_positive(timeout, "timeout", 86400))
        if deadline is not None and (
            isinstance(deadline, bool)
            or not isinstance(deadline, (int, float))
            or not math.isfinite(deadline)
        ):
            raise ValueError("Deadline must be finite monotonic time")
        self.deadline = deadline
        self.memory_mb = _positive(memory_mb, "memory_mb", 1048576)
        self.cpus = float(_positive(cpus, "cpus", 1024))
        if int(self.cpus * 1_000_000_000) < 1:
            raise ValueError("cpus must produce a nonzero Docker CPU limit")
        self.pids = _positive(pids, "pids", 1048576)
        if not isinstance(memory_mb, int) or not isinstance(pids, int):
            raise ValueError("memory_mb and pids must be integers")
        self.task_id = task_id or uuid.uuid4().hex
        if not isinstance(self.task_id, str) or not _SAFE_NAME.fullmatch(self.task_id):
            raise ValueError("Invalid task ID")
        output = Path(output)
        if output.is_symlink():
            raise ValueError("Output directory must not be a symlink")
        output.mkdir(parents=True, exist_ok=True)
        self.output = output.resolve()
        self.labels = {"repoready.task": self.task_id, "repoready.owner": uuid.uuid4().hex}
        self._client = client
        self._containers = {}
        self._cache_mounts = {}
        self._preparation = set()
        self._root_commands = {}
        self._images = set()
        self.commit_timeout = float(_positive(commit_timeout, "commit_timeout", 86400))
        self._retained = set()
        self._commit_attempted: set[str] = set()
        self._external_candidates: dict[str, str] = {}
        self._closed = False
        self._lock = threading.RLock()
        self._log_bytes = 0
        self._sequence = 0
        self.base_image_id = None
        self.image_digests = []
        self._sanitize_client()

    def _sanitize_client(self):
        if self._client is not None:
            api = self._client.api
            # The SDK otherwise loads registry credentials and proxy buildargs
            # from ~/.docker/config.json, even when the caller supplies none.
            api._auth_configs = _AnonymousAuthConfig({})
            api._proxy_configs = ProxyConfig.from_dict({})
            api._general_configs = {}
            api.trust_env = False

    @property
    def client(self):
        if self._client is None:
            try:
                self._client = docker.from_env(version="auto", timeout=10)
                self._sanitize_client()
            except Exception as exc:
                raise DockerUnavailable(f"Docker is unavailable: {exc}") from exc
        return self._client

    def available(self) -> None:
        try:
            result = self._worker(lambda cancelled: self.client.ping(), self._remaining())
            if result.get("timeout"):
                raise DockerOperationError("Docker ping deadline exceeded", stage="docker")
            if "error" in result:
                raise result["error"]
            if not result.get("value"):
                raise DockerUnavailable("Docker daemon did not answer ping")
        except (DockerUnavailable, DockerOperationError):
            raise
        except Exception as exc:
            raise DockerUnavailable(f"Docker is unavailable: {exc}") from exc

    def _remaining(self, requested=None):
        remaining = self.timeout if requested is None else requested
        if self.deadline is not None:
            remaining = min(remaining, self.deadline - time.monotonic())
        if remaining <= 0:
            raise DockerOperationError("Total execution deadline exceeded", status="TIMEOUT", stage="budget")
        return remaining

    def _owned(self, resource):
        labels = resource.attrs.get("Config", {}).get("Labels") or {}
        return all(labels.get(key) == value for key, value in self.labels.items())

    def _open_log(self, name):
        path = self.output / name
        if path.is_symlink():
            raise ValueError("Log path must not be a symlink")
        # Only controller-owned files live in output; target has no bind mount.
        return path

    def _log(self, path, data):
        if not data:
            return
        if isinstance(data, str):
            data = data.encode("utf-8", errors="replace")
        with self._lock:
            destinations = [path]
            aggregate = self._open_log("build.log")
            if path != aggregate:
                destinations.append(aggregate)
            remaining = max(0, (self.MAX_LOG_BYTES - self._log_bytes) // len(destinations))
            payload = data[:remaining]
            for target in destinations:
                self._open_log(target.name)
                with target.open("ab") as stream:
                    stream.write(payload)
                self._log_bytes += len(payload)
            if len(payload) != len(data):
                raise _LogLimit("Task log disk budget exceeded; execution was stopped")

    @staticmethod
    def _worker(action, timeout):
        finished, cancelled = threading.Event(), threading.Event()
        result = {}

        def run():
            try:
                result["value"] = action(cancelled)
            except Exception as exc:
                result["error"] = exc
            finally:
                finished.set()

        threading.Thread(target=run, daemon=True, name="repoready-docker").start()
        if not finished.wait(timeout):
            cancelled.set()
            return {"timeout": True}
        return result

    def _dockerfile(self, context, dockerfile):
        member = PurePosixPath(dockerfile)
        if member.is_absolute() or ".." in member.parts or not member.parts:
            raise ValueError("Unsafe Dockerfile path")
        if context.is_file():
            if context.is_symlink():
                raise ValueError("Unsafe context tar")
            with tarfile.open(context, "r:*") as archive:
                names = set()
                for item in archive.getmembers():
                    name = PurePosixPath(item.name)
                    if name.is_absolute() or ".." in name.parts or not (item.isfile() or item.isdir()):
                        raise ValueError("Unsafe context tar member")
                    if item.name in names:
                        raise ValueError("Duplicate context tar member")
                    names.add(item.name)
                item = archive.getmember(dockerfile)
                if not item.isfile() or item.size > 65536:
                    raise ValueError("Invalid Dockerfile")
                stream = archive.extractfile(item)
                text = stream.read().decode("utf-8")
        else:
            root = context.resolve()
            if context.is_symlink() or not root.is_dir():
                raise ValueError("Build context must be a trusted directory or tar")
            if any(path.is_symlink() for path in root.rglob("*")):
                raise ValueError("Symlinks are forbidden in build context")
            target = root / dockerfile
            if not target.resolve().is_relative_to(root) or target.stat().st_size > 65536:
                raise ValueError("Invalid Dockerfile")
            text = target.read_text(encoding="utf-8")
        instructions = []
        for line in text.splitlines():
            line = line.strip()
            if line.startswith("#"):
                if re.match(r"#\s*(?:syntax|escape|check)\s*=", line, re.IGNORECASE):
                    raise ValueError("Dockerfile parser directives are forbidden")
                continue
            if not line:
                continue
            parts = line.split(None, 1)
            if len(parts) != 2 or "\\" in line or "\x00" in line or "<<" in line:
                raise ValueError("Unsupported Dockerfile syntax")
            opcode, argument = parts
            if opcode not in {"FROM", "COPY", "ENV", "USER", "WORKDIR", "CMD"}:
                raise ValueError("Unsupported Dockerfile instruction")
            instructions.append((opcode, argument))
        if not instructions or instructions[0][0] != "FROM":
            raise ValueError("Dockerfile must start with FROM")
        bases = [argument for opcode, argument in instructions if opcode == "FROM"]
        if len(bases) != 1 or not re.fullmatch(r"python:3\.(?:10|11|12|13)-slim(?:-bookworm)?", bases[0]):
            raise ValueError("Dockerfile must use one supported Python base")
        for opcode, argument in instructions:
            if opcode == "USER" and argument != _USER:
                raise ValueError("Dockerfile USER must be the sandbox user")
            if opcode == "WORKDIR" and argument != "/workspace/repository":
                raise ValueError("Dockerfile WORKDIR must be the task repository")
            if opcode == "ENV":
                key, separator, value = argument.partition("=")
                if not separator or key not in _ENV or value.strip('"') != _ENV[key]:
                    raise ValueError("Dockerfile ENV must use the trusted environment")
            if opcode == "COPY" and not re.fullmatch(
                r"--chown=10001:10001 (?:repository/ /workspace/repository/|state/ /workspace/state/)",
                argument,
            ):
                raise ValueError("Dockerfile COPY must use trusted task directories")
            if opcode == "CMD":
                try:
                    if json.loads(argument) != _IDLE:
                        raise ValueError("Dockerfile CMD must use the trusted idle command")
                except json.JSONDecodeError as exc:
                    raise ValueError("Dockerfile CMD must use structured arguments") from exc
        return bases[0]

    def prepare_image(self, context: Path, dockerfile: str = "Dockerfile") -> str:
        self._remaining()
        if self._closed:
            raise ValueError("Executor is closed")
        context = Path(context)
        base = self._dockerfile(context, dockerfile)
        self.available()
        path = self._open_log("build.log")
        tag = f"repoready/{self.task_id.lower()}:{self.labels['repoready.owner']}"

        def build(cancelled):
            kwargs = dict(
                tag=tag,
                dockerfile=dockerfile,
                decode=True,
                rm=True,
                forcerm=True,
                labels=self.labels,
                buildargs={},
                use_config_proxy=False,
                network_mode="none",
                timeout=self.timeout,
                container_limits={
                    "memory": self.memory_mb * 1024 * 1024,
                    "memswap": self.memory_mb * 1024 * 1024,
                },
            )
            stream, handle = None, None
            try:
                if context.is_file():
                    handle = context.open("rb")
                    kwargs.update(fileobj=handle, custom_context=True)
                else:
                    kwargs["path"] = str(context.resolve())
                stream = self.client.api.build(**kwargs)
                identity = None
                for event in stream:
                    self._log(path, event.get("stream") or json.dumps(event) + "\n")
                    if event.get("error") or event.get("errorDetail"):
                        raise DockerOperationError(
                            str(event.get("error") or event["errorDetail"]),
                            status="FAILED",
                            log_ref=str(path),
                        )
                    if event.get("aux", {}).get("ID"):
                        identity = event["aux"]["ID"]
                image = self.client.images.get(identity or tag)
                if not _IMAGE_ID.fullmatch(image.id) or not self._owned(image):
                    raise ValueError("Docker did not return a task-owned immutable image")
                with self._lock:
                    self._images.add(image.id)
                if cancelled.is_set() or self._closed:
                    self._remove_image(image.id)
                    return None
                try:
                    base_image = self.client.images.get(base)
                    self.base_image_id = base_image.id
                    self.image_digests = list(base_image.attrs.get("RepoDigests") or [])
                except Exception:
                    # Never reuse another build's optional base metadata.
                    self.base_image_id = None
                    self.image_digests = []
                return image.id
            finally:
                if stream is not None and hasattr(stream, "close"):
                    stream.close()
                if handle is not None:
                    handle.close()

        result = self._worker(build, self._remaining())
        if result.get("timeout"):
            self._cleanup_labelled()
            raise DockerOperationError(
                "Image build deadline exceeded; daemon outcome is unknown", log_ref=str(path)
            )
        if "error" in result:
            error = result["error"]
            if isinstance(error, DockerOperationError):
                raise error
            raise DockerOperationError(f"Image build failed: {error}", log_ref=str(path)) from error
        return result["value"]

    def register_candidate_image(self, image_id: str, expected_task_id: str) -> None:
        """Allow read-only offline verification against a RepoReady-built candidate image."""
        self._remaining()
        if self._closed or not isinstance(image_id, str) or not _IMAGE_ID.fullmatch(image_id):
            raise ValueError("An immutable candidate image ID is required")
        if image_id in self._images | self._retained:
            return
        image = self.client.images.get(image_id)
        config = image.attrs.get("Config") or {}
        labels = config.get("Labels") or {}
        if (
            labels.get("repoready.task") != expected_task_id
            or not labels.get("repoready.owner")
            or config.get("Volumes")
            or config.get("OnBuild")
        ):
            raise ValueError("Candidate image does not match expected RepoReady task ownership")
        self._external_candidates[image_id] = expected_task_id

    def read_file_from_container(
        self, container_id: str, container_path: str, *, max_bytes: int = 2_000_000
    ) -> bytes | None:
        """Safely read a small artifact file under /tmp (including tmpfs) from a running container."""
        self._remaining()
        if not isinstance(container_path, str) or not container_path.startswith("/tmp/"):
            raise ValueError("Container artifact reads are restricted to /tmp/")
        if ".." in container_path.split("/"):
            raise ValueError("Path traversal is forbidden")
        if container_id not in self._containers:
            raise ValueError("Unknown container")
        import base64
        import json

        script = (
            f"import base64,pathlib,sys; p=pathlib.Path({json.dumps(container_path)}); "
            f"data=p.read_bytes() if p.is_file() else None; "
            f"sys.exit(1) if (data is None or len(data)>{int(max_bytes)}) else "
            f"sys.stdout.write(base64.b64encode(data).decode('ascii'))"
        )
        res = self.execute(
            container_id,
            ["/usr/local/bin/python", "-I", "-c", script],
            stage="read_artifact",
            timeout=15,
        )
        if res.status != "SUCCESS" or not res.stdout.strip():
            return None
        try:
            return base64.b64decode(res.stdout.strip().encode("ascii"))
        except Exception:
            return None

    def create(
        self,
        image_id: str,
        *,
        network: bool = False,
        readonly: bool = False,
        pip_cache_dir=None,
        workspace_mount=None,
    ) -> str:
        return self._create(
            image_id,
            network=network,
            readonly=readonly,
            pip_cache_dir=pip_cache_dir,
            workspace_mount=workspace_mount,
        )

    def _create(
        self,
        image_id,
        *,
        network=False,
        readonly=False,
        system_preparation=False,
        pip_cache_dir=None,
        workspace_mount=None,
    ):
        self._remaining()
        if self._closed or not isinstance(image_id, str) or not _IMAGE_ID.fullmatch(image_id):
            raise ValueError("An immutable task-owned image ID is required")
        is_external = image_id in self._external_candidates
        if image_id not in self._images | self._retained and not is_external:
            raise ValueError("Image is not owned by this executor")
        if not isinstance(network, bool) or not isinstance(readonly, bool):
            raise ValueError("Network and readonly must be explicit booleans")
        if is_external and (not readonly or network or system_preparation or pip_cache_dir):
            raise ValueError("External candidate images may only run read-only without network")
        image = self.client.images.get(image_id)
        config = image.attrs.get("Config") or {}
        if is_external:
            labels = config.get("Labels") or {}
            owned_ok = labels.get("repoready.task") == self._external_candidates[image_id] and bool(
                labels.get("repoready.owner")
            )
        else:
            owned_ok = self._owned(image)
        if not owned_ok or config.get("Volumes") or config.get("OnBuild"):
            raise ValueError("Unsafe image configuration")
        environment = {entry.split("=", 1)[0]: "" for entry in config.get("Env", [])}
        environment.update(_ROOT_ENV if system_preparation else _ENV)
        kwargs = dict(
            image=image_id,
            command=["/bin/sleep", "86400"] if system_preparation else _IDLE,
            entrypoint=[],
            user="0:0" if system_preparation else _USER,
            environment=environment,
            working_dir="/tmp" if system_preparation else "/workspace/repository",
            labels=self.labels,
            cap_drop=["ALL"],
            security_opt=["no-new-privileges:true"],
            mem_limit=self.memory_mb * 1024 * 1024,
            memswap_limit=self.memory_mb * 1024 * 1024,
            nano_cpus=int(self.cpus * 1_000_000_000),
            pids_limit=self.pids,
            network_mode="bridge" if network else "none",
            privileged=False,
            read_only=readonly,
            volumes={},
            ports={},
            stdin_open=False,
            tty=False,
            use_config_proxy=False,
            healthcheck={"test": ["NONE"]},
            log_config=docker.types.LogConfig(type="none"),
        )
        if system_preparation:
            kwargs["cap_add"] = _APT_CAPABILITIES.copy()
        if readonly:
            kwargs["tmpfs"] = {"/tmp": "rw,noexec,nosuid,nodev,size=268435456,mode=1777"}
        if pip_cache_dir:
            if readonly or system_preparation:
                raise ValueError("Pip cache is only allowed in the installation container")
            from .environment import EnvironmentPlan, validate_download_config

            dummy = EnvironmentPlan.model_construct(
                pip_index_url=None,
                pip_extra_index_url=None,
                pip_trusted_host=None,
                pip_cache_dir=str(pip_cache_dir),
            )
            validate_download_config(dummy)
            cache = Path(pip_cache_dir)
            if not cache.is_dir():
                raise ValueError("Cache directory must exist before Docker creation")
            kwargs.setdefault("mounts", []).append(
                docker.types.Mount("/workspace/pip-cache", str(cache), type="bind", read_only=True)
            )
        if workspace_mount:
            if system_preparation:
                raise ValueError("Workspace mount is forbidden during system preparation")
            ws = Path(workspace_mount).resolve()
            if not ws.is_dir():
                raise ValueError("Workspace mount directory must exist")
            kwargs.setdefault("mounts", []).append(
                docker.types.Mount("/workspace/repository", str(ws), type="bind", read_only=readonly)
            )

        def create(cancelled):
            self._remaining()
            container = self.client.containers.create(**kwargs)
            self._containers[container.id] = container
            if pip_cache_dir:
                self._cache_mounts[container.id] = str(Path(pip_cache_dir))
            if system_preparation:
                self._preparation.add(container.id)
            if cancelled.is_set() or self._closed:
                self.remove(container.id)
                return None
            try:
                self._remaining()
                container.start()
            except Exception:
                self.remove(container.id)
                raise
            if cancelled.is_set() or self._closed:
                self.remove(container.id)
                return None
            return container.id

        result = self._worker(create, self._remaining())
        if result.get("timeout"):
            raise DockerOperationError(
                "Container create/start deadline exceeded; outcome unknown", stage="create"
            )
        if "error" in result:
            raise result["error"]
        return result["value"]

    def prepare_system_image(
        self, image_id: str, packages: list[str], *, network: bool = True
    ) -> tuple[str, list[BuildExecutionResult]]:
        """Prepare allowlisted distro packages before any target code can run.

        Only this separate container receives the five package-manager caps.
        Its commands and PATH are fixed; public execute cannot enter it. The
        resulting image has a non-root config and remains a temporary image.
        """
        self._validate_packages(packages)
        if not isinstance(network, bool):
            raise ValueError("Network must be an explicit boolean")
        if image_id not in self._images or image_id in self._retained:
            raise ValueError("System preparation requires an owned bootstrap image")
        if not packages:
            return image_id, []
        container_id = self._create(image_id, network=network, system_preparation=True)
        self._root_commands[container_id] = self._system_commands(packages)
        result_image = image_id
        try:
            results = self.install_system_packages(container_id, packages)
            if all(result.status == "SUCCESS" for result in results):
                result_image = self._commit(container_id, retain=False)
        finally:
            if container_id in self._containers and not self.remove(container_id):
                raise DockerOperationError(
                    "System preparation container removal is unconfirmed", stage="system"
                )
        return result_image, results

    def execute(
        self,
        container_id: str,
        command: list[str],
        *,
        stage: str,
        timeout: float | None = None,
        user: str = _USER,
        environment: dict | None = None,
        workdir: str = "/workspace/repository",
    ) -> BuildExecutionResult:
        return self._execute(
            container_id,
            command,
            stage=stage,
            timeout=timeout,
            user=user,
            environment=environment,
            workdir=workdir,
        )

    def _execute(
        self,
        container_id,
        command,
        *,
        stage,
        timeout=None,
        user=_USER,
        environment=None,
        workdir="/workspace/repository",
        trusted_root=False,
    ):
        start = time.monotonic()
        logged_command = (
            command if isinstance(command, list) and all(isinstance(x, str) for x in command) else []
        )
        with self._lock:
            self._sequence += 1
            path = self._open_log(f"exec-{self._sequence:04d}.log")
            try:
                with path.open("xb"):
                    pass
            except FileExistsError as exc:
                raise ValueError("Execution log already exists") from exc
        stdout, stderr = bytearray(), bytearray()

        def record(status, *, error="", code=None):
            out = stdout.decode("utf-8", errors="replace")
            err = stderr.decode("utf-8", errors="replace")
            if error:
                err += ("\n" if err else "") + error
                try:
                    self._log(path, error + "\n")
                except _LogLimit:
                    pass
            return BuildExecutionResult(
                command=logged_command,
                stage=str(stage),
                status=status,
                exit_code=code,
                stdout=out,
                stderr=err,
                duration=time.monotonic() - start,
                log_ref=str(path),
            )

        try:
            timeout = self.timeout if timeout is None else _positive(timeout, "timeout", 86400)
            if self._closed or container_id not in self._containers:
                raise ValueError("Container is not owned by this executor")
            container = self._containers[container_id]
            if not self._owned(container):
                raise ValueError("Container ownership labels do not match")
            if not isinstance(stage, str) or not _SAFE_NAME.fullmatch(stage):
                raise ValueError("Invalid execution stage")
            if not isinstance(command, list) or not command or len(command) > 4096:
                raise ValueError("Command must be structured argv")
            if any(
                not isinstance(item, str)
                or len(item) > 65536
                or any(ord(char) < 32 or ord(char) == 127 for char in item)
                for item in command
            ):
                raise ValueError("Command arguments must contain no control characters")
            if not command[0] or sum(map(len, command)) > 262144:
                raise ValueError("Command exceeds argv budget")
            if trusted_root:
                if (
                    user != "0:0"
                    or workdir != "/tmp"
                    or container_id not in self._preparation
                    or command not in self._root_commands.get(container_id, [])
                ):
                    raise ValueError("Invalid trusted package installation")
            else:
                if container_id in self._preparation:
                    raise ValueError("Public execution is forbidden in system preparation containers")
                if not isinstance(user, str) or not re.fullmatch(r"[1-9][0-9]*:[1-9][0-9]*", user):
                    raise ValueError("Only numeric non-root users are allowed")
            if workdir != "/workspace/repository" and not (trusted_root and workdir == "/tmp"):
                raise ValueError("Working directory must be the task repository")
            env = dict(_ROOT_ENV if trusted_root else _ENV)
            if environment is not None:
                if not isinstance(environment, dict):
                    raise ValueError("Environment must be a controlled mapping")
                for key, value in environment.items():
                    if key not in BUILD_VARIABLES or not isinstance(value, str) or len(value) > 300:
                        raise ValueError("Unsupported build environment variable")
                    if not re.fullmatch(r"[-A-Za-z0-9_., =+/]*", value):
                        raise ValueError("Unsafe build environment value")
                    env[key] = value
        except (ValueError, TypeError) as exc:
            return record("DENIED", error=str(exc))

        def run(cancelled):
            execution = self.client.api.exec_create(
                container_id,
                cmd=command,
                stdout=True,
                stderr=True,
                stdin=False,
                tty=False,
                privileged=False,
                user=user,
                environment=env,
                workdir=workdir,
            )
            stream = self.client.api.exec_start(execution["Id"], stream=True, demux=True, tty=False)
            try:
                for out, err in stream:
                    if cancelled.is_set():
                        return None
                    for chunk, buffer in ((out, stdout), (err, stderr)):
                        if chunk:
                            if isinstance(chunk, str):
                                chunk = chunk.encode("utf-8", errors="replace")
                            self._log(path, chunk)
                            buffer.extend(chunk[: max(0, self.MAX_EXCERPT_BYTES - len(buffer))])
                info = self.client.api.exec_inspect(execution["Id"])
                if info.get("Running") or not isinstance(info.get("ExitCode"), int):
                    raise DockerOperationError("Docker did not confirm an execution exit code")
                return info["ExitCode"]
            finally:
                if hasattr(stream, "close"):
                    stream.close()

        try:
            timeout = self._remaining(timeout)
        except DockerOperationError:
            removed = self.remove(container_id)
            return record(
                "TIMEOUT" if removed else "UNKNOWN_OUTCOME", error="Total execution deadline exceeded"
            )
        result = self._worker(run, timeout)
        if result.get("timeout"):
            removed = self.remove(container_id)
            return record(
                "TIMEOUT" if removed else "UNKNOWN_OUTCOME",
                error="Execution deadline exceeded; container removal "
                + ("confirmed" if removed else "could not be confirmed"),
            )
        if "error" in result:
            error = result["error"]
            if isinstance(error, _LogLimit):
                removed = self.remove(container_id)
                return record("FAILED" if removed else "UNKNOWN_OUTCOME", error=str(error))
            # The exec may have started before a transport error. Stop the whole
            # task container, and preserve uncertainty even after removal.
            self.remove(container_id)
            return record("UNKNOWN_OUTCOME", error=f"Docker execution outcome is unknown: {error}")
        code = result.get("value")
        return record("SUCCESS" if code == 0 else "FAILED", code=code)

    @staticmethod
    def _validate_packages(packages):
        if (
            not isinstance(packages, list)
            or any(not isinstance(x, str) or x not in SYSTEM_PACKAGES for x in packages)
            or len(packages) > 30
        ):
            raise ValueError("Unsupported system packages")

    _ALLOWED_APT_MIRRORS = frozenset(
        {
            "http://mirrors.tuna.tsinghua.edu.cn/debian",
            "https://mirrors.tuna.tsinghua.edu.cn/debian",
            "http://mirrors.aliyun.com/debian",
            "https://mirrors.aliyun.com/debian",
            "http://mirrors.ustc.edu.cn/debian",
        }
    )

    @classmethod
    def _system_commands(cls, packages):
        import os

        prefix = [
            "/usr/bin/apt-get",
            "-o",
            "APT::Sandbox::User=root",
            "-o",
            "DPkg::Options::=--force-confold",
        ]
        commands = []
        mirror = (os.environ.get("REPOREADY_APT_MIRROR") or "").strip().rstrip("/")
        if mirror:
            if mirror not in cls._ALLOWED_APT_MIRRORS:
                raise ValueError("Unsupported REPOREADY_APT_MIRROR")
            commands.append(
                [
                    "/usr/bin/sed",
                    "-i",
                    f"s|http://deb.debian.org/debian|{mirror}|g",
                    "/etc/apt/sources.list.d/debian.sources",
                ]
            )
        commands.append([*prefix, "update"])
        commands.append([*prefix, "install", "-y", "--no-install-recommends", *packages])
        return commands

    def install_system_packages(self, container_id: str, packages: list[str]) -> list[BuildExecutionResult]:
        """Fixed apt commands are available only within prepare_system_image."""
        self._validate_packages(packages)
        if container_id not in self._preparation:
            raise ValueError("System packages require a separate preparation container")
        if not packages:
            return []
        results = []
        cmds = self._system_commands(packages)
        stages = (
            ("system-mirror", "system-update", "system") if len(cmds) == 3 else ("system-update", "system")
        )
        for command, stage in zip(cmds, stages, strict=True):
            result = self._execute(
                container_id, command, stage=stage, user="0:0", workdir="/tmp", trusted_root=True
            )
            results.append(result)
            if result.status != "SUCCESS":
                break
        return results

    def commit(self, container_id: str, *, timeout: float | None = None) -> str:
        return self._commit(container_id, retain=True, timeout=timeout)

    def _commit(self, container_id, *, retain, timeout: float | None = None):
        self._remaining()
        if self._closed or container_id not in self._containers:
            raise ValueError("Container is not owned by this executor")
        container = self._containers[container_id]
        container.reload()
        host = container.attrs.get("HostConfig") or {}
        if container_id in self._preparation and retain:
            raise ValueError("System preparation cannot be retained as a candidate")
        mounts = host.get("Mounts") or []
        valid_mounts = not mounts or (
            container_id in self._cache_mounts
            and len(mounts) == 1
            and mounts[0].get("Type") == "bind"
            and mounts[0].get("Source") == self._cache_mounts[container_id]
            and mounts[0].get("Target") == "/workspace/pip-cache"
            and mounts[0].get("ReadOnly") is True
        )
        if (
            not self._owned(container)
            or host.get("Privileged")
            or host.get("Binds")
            or not valid_mounts
            or host.get("Devices")
        ):
            raise ValueError("Unsafe container configuration")
        allowed_caps = set(_APT_CAPABILITIES) if container_id in self._preparation else set()
        if set(host.get("CapAdd") or []) - allowed_caps:
            raise ValueError("Unsafe container capabilities")
        conf = {
            "User": _USER,
            "Env": [f"{k}={v}" for k, v in _ENV.items()],
            "Entrypoint": [],
            "Cmd": _IDLE,
            "WorkingDir": "/workspace/repository",
            "Labels": self.labels,
            "Volumes": {},
            "OnBuild": [],
            "Healthcheck": {"Test": ["NONE"]},
        }

        if container_id in self._commit_attempted:
            raise DockerOperationError(
                "Duplicate commit refused for container with prior commit attempt",
                status="UNKNOWN_OUTCOME",
                stage="commit",
            )
        self._commit_attempted.add(container_id)
        requested_timeout = (
            self.commit_timeout if timeout is None else float(_positive(timeout, "timeout", 86400))
        )
        eff_timeout = min(requested_timeout, self._remaining(requested_timeout))

        def commit(cancelled):
            self._remaining(eff_timeout)
            isolated_client = None
            try:
                if isinstance(self.client, docker.DockerClient):
                    # Use a dedicated client for commit so shared self.client.api.timeout is never mutated.
                    isolated_client = docker.from_env(version="auto", timeout=eff_timeout)
                    api = isolated_client.api
                    api._auth_configs = _AnonymousAuthConfig({})
                    api._proxy_configs = ProxyConfig.from_dict({})
                    api._general_configs = {}
                    api.trust_env = False
                    image = isolated_client.containers.get(container_id).commit(conf=conf)
                else:
                    image = container.commit(conf=conf)
            except TimeoutError as exc:
                raise DockerOperationError(
                    "Image commit read timeout; daemon outcome unknown",
                    status="UNKNOWN_OUTCOME",
                    stage="commit",
                ) from exc
            except Exception as exc:
                if "ReadTimeout" in type(exc).__name__ or "Read timed out" in str(exc):
                    raise DockerOperationError(
                        "Image commit read timeout; daemon outcome unknown",
                        status="UNKNOWN_OUTCOME",
                        stage="commit",
                    ) from exc
                raise
            finally:
                if isolated_client is not None:
                    try:
                        isolated_client.close()
                    except Exception:
                        pass
            if not _IMAGE_ID.fullmatch(image.id) or not self._owned(image):
                raise DockerOperationError(
                    "Commit did not return a task-owned immutable image", stage="commit"
                )
            if retain and not cancelled.is_set() and not self._closed:
                self._retained.add(image.id)
            else:
                self._images.add(image.id)
                if cancelled.is_set() or self._closed:
                    self._remove_image(image.id)
            return image.id

        result = self._worker(commit, eff_timeout)
        if result.get("timeout"):
            raise DockerOperationError(
                "Image commit deadline exceeded; daemon outcome unknown",
                status="UNKNOWN_OUTCOME",
                stage="commit",
            )
        if "error" in result:
            raise result["error"]
        return result["value"]

    def remove(self, container_id: str) -> bool:
        container = self._containers.get(container_id)
        if container is None or not self._owned(container):
            return False
        try:
            container.remove(force=True, v=True)
            try:
                self.client.containers.get(container_id)
            except NotFound:
                self._containers.pop(container_id, None)
                self._preparation.discard(container_id)
                self._root_commands.pop(container_id, None)
                return True
        except NotFound:
            self._containers.pop(container_id, None)
            self._preparation.discard(container_id)
            self._root_commands.pop(container_id, None)
            return True
        except Exception:
            pass
        return False

    @property
    def cleanup_pending(self) -> list[str]:
        """Owned temporary resources whose removal has not been confirmed."""
        return sorted(set(self._containers) | (self._images - self._retained))

    def _remove_image(self, image_id):
        if image_id in self._retained:
            return
        try:
            image = self.client.images.get(image_id)
            if self._owned(image):
                self.client.images.remove(image_id, force=False, noprune=True)
                self._images.discard(image_id)
        except Exception:
            pass

    def _cleanup_labelled(self):
        if self._client is None:
            return
        filters = {"label": [f"{key}={value}" for key, value in self.labels.items()]}
        try:
            for container in self.client.containers.list(all=True, filters=filters):
                if self._owned(container):
                    self._containers[container.id] = container
        except Exception:
            pass
        for identity in list(self._containers):
            self.remove(identity)
        try:
            for image in self.client.images.list(all=True, filters=filters):
                if self._owned(image):
                    self._images.add(image.id)
        except Exception:
            pass
        for identity in list(self._images):
            self._remove_image(identity)

    def close(self) -> None:
        self._closed = True
        self._cleanup_labelled()
        if self._client is not None:
            self._client.close()

    def __enter__(self):
        self.available()
        return self

    def __exit__(self, *_):
        self.close()
