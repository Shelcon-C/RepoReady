import os
import shutil
import sys
import time
from pathlib import Path

import pytest
from conftest import git

from repoready.repository import RepositoryError, RepositoryLoader


def loader(tmp_path, **kwargs):
    return RepositoryLoader(tmp_path / "snapshots", allowed_roots=[tmp_path], **kwargs)


@pytest.mark.parametrize("ref", ["HEAD", "main", "v1"])
def test_snapshot_pins_committed_files_without_dirty_content(repo, tmp_path, ref):
    sha = git(repo, "rev-parse", "HEAD")
    (repo / "sample.py").write_text("raise RuntimeError('dirty')")
    (repo / "untracked.txt").write_text("untracked")
    before = git(repo, "status", "--porcelain")
    snapshot = loader(tmp_path).load(str(repo), ref)
    assert snapshot.commit_sha == sha
    assert snapshot.root != repo
    assert "import click" in snapshot.read("sample.py")
    assert "untracked.txt" not in snapshot.files
    assert git(repo, "status", "--porcelain") == before
    assert not (snapshot.root / ".git").exists()


def test_old_sha_is_preserved(repo, tmp_path):
    sha = git(repo, "rev-parse", "HEAD")
    (repo / "sample.py").write_text("# changed")
    git(repo, "commit", "-am", "second")
    assert "import click" in loader(tmp_path).load(str(repo), sha).read("sample.py")


def test_links_credentials_and_path_escapes_are_denied(repo, tmp_path):
    (repo / ".env").write_text("TOKEN=secret")
    (repo / "credentials.json").write_text('{"password":"secret"}')
    (repo / "link.py").symlink_to("/etc/passwd")
    git(repo, "add", ".")
    git(repo, "commit", "-m", "unsafe files")
    snapshot = loader(tmp_path).load(str(repo))
    for name in [".env", "credentials.json", "link.py", "../source/README.md", "/etc/passwd"]:
        with pytest.raises((RepositoryError, ValueError)):
            snapshot.read(name)
    assert not (snapshot.root / ".env").exists()
    (snapshot.root / "injected").symlink_to(repo / "README.md")
    with pytest.raises(RepositoryError):
        snapshot.read("injected")


@pytest.mark.parametrize(
    "source",
    [
        "https://github.com.evil/a/b",
        "https://user@github.com/a/b",
        "http://github.com/a/b",
        "https://github.com/a/b?x=1",
        "https://github.com/a/b/tree/main",
        "ssh://github.com/a/b",
    ],
)
def test_only_public_github_https_urls_are_accepted(tmp_path, source):
    with pytest.raises(RepositoryError):
        loader(tmp_path).load(source)


def test_path_and_ref_validation(repo, tmp_path):
    with pytest.raises(RepositoryError):
        RepositoryLoader(tmp_path / "out", allowed_roots=[tmp_path / "other"]).load(str(repo))
    for ref in ["--help", "HEAD:README.md", "missing"]:
        with pytest.raises(RepositoryError):
            loader(tmp_path).load(str(repo), ref)


def test_size_budget_cleans_partial_snapshot(repo, tmp_path):
    with pytest.raises(RepositoryError, match="size|budget"):
        loader(tmp_path, max_bytes=10).load(str(repo))
    assert not list((tmp_path / "snapshots").glob("snapshot-*"))


def test_file_count_and_timeout_budgets(repo, tmp_path):
    with pytest.raises(RepositoryError, match="file|budget"):
        loader(tmp_path, max_files=1).load(str(repo))
    with pytest.raises(RepositoryError, match="time|budget"):
        loader(tmp_path, timeout=0.000001).load(str(repo))


def test_original_git_filters_and_hooks_never_run(repo, tmp_path):
    marker = tmp_path / "executed"
    (repo / ".gitattributes").write_text("*.py filter=evil export-ignore\n")
    git(repo, "config", "filter.evil.smudge", f"touch {marker}")
    git(repo, "add", ".gitattributes")
    git(repo, "commit", "-m", "attributes")
    git(repo, "config", "core.fsmonitor", f"touch {marker}")
    snapshot = loader(tmp_path).load(str(repo))
    assert "import click" in snapshot.read("sample.py")
    assert not marker.exists()
    assert Path(snapshot.work_dir).is_dir()


def test_git_network_settings_are_explicit_and_model_keys_are_not_forwarded(tmp_path, monkeypatch):
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:9876")
    monkeypatch.setenv("OPENAI_API_KEY", "private-model-key")
    monkeypatch.setenv("GIT_CONFIG_COUNT", "1")
    env = RepositoryLoader._environment(tmp_path)
    assert env.get("HTTPS_PROXY") == "http://127.0.0.1:9876"
    assert "OPENAI_API_KEY" not in env
    assert "GIT_CONFIG_COUNT" not in env


def test_loader_itself_refuses_workspace_within_original_repository(repo):
    with pytest.raises(RepositoryError):
        RepositoryLoader(repo / "output", allowed_roots=[repo]).load(str(repo))
    assert not (repo / "output").exists()


def test_git_replace_refs_cannot_change_the_contents_bound_to_a_sha(repo, tmp_path):
    original = git(repo, "rev-parse", "HEAD")
    (repo / "sample.py").write_text("# replacement contents\n")
    git(repo, "commit", "-am", "replacement")
    replacement = git(repo, "rev-parse", "HEAD")
    git(repo, "replace", original, replacement)
    result = loader(tmp_path).load(str(repo), original)
    assert "import click" in result.read("sample.py")


def test_known_credential_files_and_inline_auth_are_not_exposed(repo, tmp_path):
    (repo / ".npmrc").write_text("//registry.example/:_authToken=synthetic-test-token")
    (repo / ".docker").mkdir()
    (repo / ".docker/config.json").write_text('{"auths": {"test": {"auth": "synthetic-test-auth"}}}')
    (repo / "requirements.txt").write_text("demo @ https://user:synthetic-password@example.org/demo.whl\n")
    git(repo, "add", ".")
    git(repo, "commit", "-m", "synthetic credential fixture")
    result = loader(tmp_path).load(str(repo))
    assert ".npmrc" not in result.files
    assert ".docker/config.json" not in result.files
    assert "synthetic-password" not in result.read("requirements.txt")


@pytest.mark.parametrize("timeout", [float("nan"), float("inf")])
def test_repository_timeout_must_be_finite(tmp_path, timeout):
    with pytest.raises(ValueError):
        loader(tmp_path, timeout=timeout)


def test_slow_git_reader_cannot_block_past_fetch_deadline(repo, tmp_path, monkeypatch):
    # More object IDs than a pipe buffer: the former blocking stdin.write would wait for the reader.
    for index in range(1800):
        (repo / f"extra-{index}.txt").touch()
    git(repo, "add", ".")
    git(repo, "commit", "-m", "many objects")
    real_git = shutil.which("git")
    commands = tmp_path / "commands"
    commands.mkdir()
    wrapper = commands / "git"
    wrapper.write_text(
        f"#!{sys.executable}\nimport os,sys,time\n"
        "if 'cat-file' in sys.argv: time.sleep(3)\n"
        f"os.execv({real_git!r}, [{real_git!r}, *sys.argv[1:]])\n"
    )
    wrapper.chmod(0o755)
    monkeypatch.setenv("PATH", str(commands) + os.pathsep + os.environ["PATH"])
    start = time.monotonic()
    with pytest.raises(RepositoryError, match="time budget"):
        loader(tmp_path, timeout=0.8).load(str(repo))
    assert time.monotonic() - start < 2
