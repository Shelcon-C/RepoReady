"""Bounded Git object snapshots. No checkout, filters, hooks or target execution."""

from __future__ import annotations

import math
import os
import re
import shutil
import signal
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

from .paths import redact_text, safe_path


class RepositoryError(ValueError):
    pass


@dataclass(frozen=True)
class RepositorySnapshot:
    root: Path
    source: str
    repository_url: str | None
    commit_sha: str
    requested_ref: str
    files: tuple[str, ...]
    exclusions: tuple[str, ...] = ()
    max_file_bytes: int = 1_048_576

    @property
    def work_dir(self) -> str:
        return str(self.root)

    def read(self, path: str) -> str:
        if not safe_path(path) or path not in self.files:
            raise RepositoryError("Path is outside the readable committed file set")
        target = self.root / path
        if target.is_symlink() or not target.resolve().is_relative_to(self.root.resolve()):
            raise RepositoryError("Symlinks and paths outside snapshot are forbidden")
        try:
            with target.open("rb") as stream:
                data = stream.read(self.max_file_bytes + 1)
            if len(data) > self.max_file_bytes:
                raise RepositoryError("File exceeds read size budget")
            if b"\0" in data:
                raise RepositoryError("Binary file is not readable text")
            return redact_text(data.decode("utf-8-sig"))
        except (OSError, UnicodeError) as exc:
            raise RepositoryError(f"Unreadable text file: {path}") from exc


class RepositoryLoader:
    def __init__(
        self,
        workspace: Path,
        *,
        allowed_roots: list[Path] | None = None,
        max_bytes: int = 50 * 1024 * 1024,
        max_files: int = 10_000,
        max_file_bytes: int = 1024 * 1024,
        timeout: float = 60,
    ):
        self.workspace = Path(workspace).resolve()
        self.allowed_roots = [Path(p).resolve() for p in (allowed_roots or [Path.cwd()])]
        if min(max_bytes, max_files, max_file_bytes, timeout) <= 0 or not all(
            math.isfinite(v) for v in (max_bytes, max_files, max_file_bytes, timeout)
        ):
            raise ValueError("Repository budgets must be positive")
        self.max_bytes, self.max_files = max_bytes, max_files
        self.max_file_bytes, self.timeout = max_file_bytes, timeout

    def load(self, source: str, ref: str = "HEAD") -> RepositorySnapshot:
        if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_./@{}~^+-]*", ref) or ".." in ref:
            raise RepositoryError("Invalid Git ref")
        remote = "://" in source or source.startswith("git@")
        if remote:
            if not re.fullmatch(r"https://github\.com/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+/?", source):
                raise RepositoryError("Only public GitHub HTTPS repository URLs are allowed")
            if any(p in {".", ".."} for p in source.rstrip("/").split("/")[-2:]):
                raise RepositoryError("Invalid GitHub repository URL")
        else:
            local = Path(source).resolve()
            if not any(local.is_relative_to(root) for root in self.allowed_roots):
                raise RepositoryError("Local repository is outside allowed roots")
            if not local.is_dir():
                raise RepositoryError("Local repository does not exist")
            if self.workspace.is_relative_to(local):
                raise RepositoryError("Snapshot workspace must be outside the original repository")
            source = str(local)

        self.workspace.mkdir(parents=True, exist_ok=True)
        # Transfer metadata is discarded. Only the committed file snapshot survives.
        root = Path(tempfile.mkdtemp(prefix="snapshot-", dir=self.workspace))
        deadline = time.monotonic() + self.timeout
        try:
            with tempfile.TemporaryDirectory(prefix="fetch-", dir=self.workspace) as scratch:
                scratch = Path(scratch)
                env = self._environment(scratch)
                if remote:
                    origin = scratch / "repo.git"
                    self._git([], ["init", "--bare", str(origin)], env, deadline, scratch)
                    base = ["--git-dir", str(origin)]
                    self._git(base, ["fetch", "--no-tags", "--depth=1", source, ref], env, deadline, scratch)
                    revision = "FETCH_HEAD"
                else:
                    base = ["-C", source]
                    top = (
                        self._git(base, ["rev-parse", "--show-toplevel"], env, deadline, scratch)
                        .decode()
                        .strip()
                    )
                    if Path(top).resolve() != Path(source):
                        raise RepositoryError("Source must be the Git repository root")
                    revision = ref
                sha = (
                    self._git(base, ["rev-parse", "--verify", revision + "^{commit}"], env, deadline, scratch)
                    .decode()
                    .strip()
                )
                if not re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", sha):
                    raise RepositoryError("Cannot resolve commit SHA")
                tree = self._git(base, ["ls-tree", "-rlz", sha], env, deadline, scratch)
                files, exclusions, objects = [], [], []
                total = 0
                entries = [entry for entry in tree.split(b"\0") if entry]
                if len(entries) > self.max_files:
                    raise RepositoryError("Repository file count budget exceeded")
                for entry in entries:
                    metadata, raw_path = entry.split(b"\t", 1)
                    mode, kind, oid, size = metadata.split()
                    try:
                        path = raw_path.decode("utf-8")
                    except UnicodeError:
                        exclusions.append("Non-UTF-8 filename excluded")
                        continue
                    if not safe_path(path) or mode not in {b"100644", b"100755"} or kind != b"blob":
                        exclusions.append(f"Excluded unsafe path, symlink or submodule: {path}")
                        continue
                    total += int(size)
                    if total > self.max_bytes:
                        raise RepositoryError("Repository size budget exceeded")
                    if int(size) > self.max_file_bytes:
                        exclusions.append(f"Excluded oversized file: {path}")
                        continue
                    files.append(path)
                    objects.append((oid, int(size), mode))
                blob_data = self._git(
                    base,
                    ["cat-file", "--batch"],
                    env,
                    deadline,
                    scratch,
                    b"".join(oid + b"\n" for oid, _, _ in objects),
                )
                offset = 0
                for path, (oid, size, mode) in zip(files, objects, strict=True):
                    end = blob_data.index(b"\n", offset)
                    header = blob_data[offset:end].split()
                    if header != [oid, b"blob", str(size).encode()]:
                        raise RepositoryError("Unexpected Git blob metadata")
                    offset = end + 1
                    data = blob_data[offset : offset + size]
                    if len(data) != size:
                        raise RepositoryError("Truncated Git blob")
                    offset += size + 1
                    target = root / path
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(data)
                    target.chmod(0o755 if mode == b"100755" else 0o644)
                if time.monotonic() >= deadline:
                    raise RepositoryError("Repository time budget exceeded")
            return RepositorySnapshot(
                root,
                source,
                source if remote else None,
                sha,
                ref,
                tuple(files),
                tuple(exclusions),
                self.max_file_bytes,
            )
        except BaseException:
            shutil.rmtree(root)
            raise

    @staticmethod
    def _environment(scratch: Path) -> dict[str, str]:
        # Do not pass model keys, credential helpers, Git overrides or SSH config to Git.
        env = {
            key: os.environ[key]
            for key in (
                "PATH",
                "LANG",
                "LC_ALL",
                "SSL_CERT_FILE",
                "SSL_CERT_DIR",
                "GIT_SSL_CAINFO",
                "HTTP_PROXY",
                "HTTPS_PROXY",
                "ALL_PROXY",
                "NO_PROXY",
                "http_proxy",
                "https_proxy",
                "all_proxy",
                "no_proxy",
            )
            if key in os.environ
        }
        env.update(
            HOME=str(scratch),
            XDG_CONFIG_HOME=str(scratch),
            GIT_CONFIG_NOSYSTEM="1",
            GIT_CONFIG_GLOBAL=os.devnull,
            GIT_TERMINAL_PROMPT="0",
            GIT_ASKPASS="/bin/false",
            GIT_LFS_SKIP_SMUDGE="1",
            GIT_OPTIONAL_LOCKS="0",
            GIT_NO_REPLACE_OBJECTS="1",
            GIT_NO_LAZY_FETCH="1",
        )
        return env

    def _git(self, base, args, env, deadline, scratch, data=None) -> bytes:
        command = [
            "git",
            "--no-optional-locks",
            "-c",
            "core.hooksPath=/dev/null",
            "-c",
            "core.fsmonitor=false",
            "-c",
            "credential.helper=",
            "-c",
            "http.followRedirects=false",
            "-c",
            "protocol.allow=never",
            "-c",
            "protocol.https.allow=always",
            *base,
            *args,
        ]
        # File-backed output avoids unbounded pipe buffering; monitor transfer disk use too.
        with (
            tempfile.TemporaryFile(dir=scratch) as out,
            tempfile.TemporaryFile(dir=scratch) as err,
            tempfile.TemporaryFile(dir=scratch) as input_file,
        ):
            if data is not None:
                input_file.write(data)
                input_file.seek(0)
            process = subprocess.Popen(
                command,
                env=env,
                stdin=input_file,
                stdout=out,
                stderr=err,
                start_new_session=True,
            )
            try:
                while True:
                    used = sum(p.stat().st_size for p in scratch.rglob("*") if p.is_file())
                    if (
                        used + os.fstat(out.fileno()).st_size + os.fstat(err.fileno()).st_size
                        > self.max_bytes * 3 + 65536
                    ):
                        raise RepositoryError("Git transfer size budget exceeded")
                    if time.monotonic() >= deadline:
                        raise RepositoryError("Repository time budget exceeded")
                    if process.poll() is not None:
                        break
                    time.sleep(min(0.02, max(0, deadline - time.monotonic())))
                if process.returncode:
                    # Do not echo arbitrary Git diagnostics (URLs/config can carry credentials).
                    raise RepositoryError(
                        f"Git {args[0]} failed (exit {process.returncode}); check source and ref"
                    )
                out.seek(0)
                return out.read()
            finally:
                if process.poll() is None:
                    os.killpg(process.pid, signal.SIGKILL)
                process.wait()
