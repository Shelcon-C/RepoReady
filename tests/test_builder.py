import json
import os
import tarfile

import pytest
from conftest import git

from repoready.analyzer import analyze_static
from repoready.builder import build_context, build_environment, smoke_commands
from repoready.environment import BuildExecutionResult
from repoready.planner import plan_environment
from repoready.repository import RepositoryLoader


def prepared(repo, tmp_path):
    snapshot = RepositoryLoader(tmp_path / "snapshots", allowed_roots=[tmp_path]).load(str(repo))
    profile = analyze_static(snapshot)
    return snapshot, profile, plan_environment(profile, snapshot)


def test_context_uses_only_safe_committed_files_and_no_target_run(repo, tmp_path):
    snapshot, profile, plan = prepared(repo, tmp_path)
    (snapshot.root / "untracked-secret.txt").write_text("do not upload")
    path = build_context(snapshot, profile, plan, tmp_path / "artifacts")
    with tarfile.open(path) as archive:
        names = archive.getnames()
        assert "repository/sample.py" in names
        assert "repository/untracked-secret.txt" not in names
        dockerfile = archive.extractfile("Dockerfile").read().decode()
        assert "RUN " not in dockerfile
        assert "USER 10001:10001" in dockerfile
        assert "COPY --chown=10001:10001 repository/ /workspace/repository/" in dockerfile
        assert all(not m.issym() and not m.islnk() for m in archive.getmembers())
    assert (tmp_path / "artifacts/Dockerfile").read_text() == dockerfile


def test_context_does_not_follow_replaced_snapshot_link(repo, tmp_path):
    snapshot, profile, plan = prepared(repo, tmp_path)
    (snapshot.root / "sample.py").unlink()
    (snapshot.root / "sample.py").symlink_to(repo / "sample.py")
    with pytest.raises(ValueError):
        build_context(snapshot, profile, plan, tmp_path / "artifacts")


def test_build_context_preserves_git_bytes_and_executable_mode(repo, tmp_path):
    content = b'\xef\xbb\xbfpassword = "public-test-fixture"\r\n'
    (repo / "sample.py").write_bytes(content)
    (repo / "sample.py").chmod(0o755)
    git(repo, "add", ".")
    git(repo, "commit", "-m", "Keep public fixture bytes and executable mode")
    snapshot, profile, plan = prepared(repo, tmp_path)
    path = build_context(snapshot, profile, plan, tmp_path / "artifacts")
    with tarfile.open(path) as archive:
        assert archive.extractfile("repository/sample.py").read() == content
        assert archive.getmember("repository/sample.py").mode == 0o755


@pytest.mark.parametrize("location", ["source", "snapshot"])
def test_build_output_cannot_modify_source_or_snapshot(repo, tmp_path, location):
    snapshot, profile, plan = prepared(repo, tmp_path)
    output = repo if location == "source" else snapshot.root
    with pytest.raises(ValueError, match="outside"):
        build_context(snapshot, profile, plan, output)
    assert not (output / "Dockerfile").exists()


def test_existing_temporary_json_link_cannot_overwrite_an_unrelated_file(repo, tmp_path):
    snapshot, profile, plan = prepared(repo, tmp_path)
    output = tmp_path / "artifacts"
    output.mkdir()
    protected = tmp_path / "unrelated.txt"
    protected.write_text("keep me")
    (output / "source_manifest.json.tmp").symlink_to(protected)
    build_context(snapshot, profile, plan, output)
    assert protected.read_text() == "keep me"


def test_snapshot_change_during_context_copy_is_detected_before_docker(repo, tmp_path, monkeypatch):
    snapshot, profile, plan = prepared(repo, tmp_path)
    read_bytes = type(snapshot.root).read_bytes

    def change_then_read(path):
        if path == snapshot.root / "sample.py":
            path.write_text("# changed after plan validation\n")
        return read_bytes(path)

    monkeypatch.setattr(type(snapshot.root), "read_bytes", change_then_read)
    with pytest.raises(ValueError, match="snapshot"):
        build_context(snapshot, profile, plan, tmp_path / "artifacts")


def test_pytest_directory_is_passed_after_end_of_options(repo, tmp_path):
    (repo / "--help").mkdir()
    (repo / "--help/test_real.py").write_text("def test_ok(): pass\n")
    (repo / "pytest.ini").write_text("[pytest]\ntestpaths = --help\n")
    git(repo, "add", ".")
    git(repo, "commit", "-m", "Directory resembles an option")
    snapshot, profile, plan = prepared(repo, tmp_path)
    command = dict(smoke_commands(plan))["pytest_collect"]
    assert "--" in command
    assert command.index("--") < command.index("--help")


def test_requirements_only_scripts_use_fixed_repository_import_path(repo, tmp_path):
    git(repo, "rm", "pyproject.toml")
    git(repo, "commit", "-m", "Script-only repository")
    snapshot, profile, plan = prepared(repo, tmp_path)
    assert not plan.install_project
    code = dict(smoke_commands(plan))["imports"][-1]
    assert "sys.path.insert(0, '/workspace/repository')" in code


def test_smoke_commands_cover_actual_environment_not_host(repo, tmp_path):
    snapshot, profile, plan = prepared(repo, tmp_path)
    commands = dict(smoke_commands(plan))
    assert commands["pip_check"] == ["/workspace/state/venv/bin/python", "-I", "-m", "pip", "check"]
    assert "--collect-only" in commands["pytest_collect"]
    assert commands["imports"][:3] == ["/workspace/state/venv/bin/python", "-I", "-c"]
    assert "sample" in commands["imports"][3]
    assert json.loads(commands["imports"][3].split("names = ", 1)[1].split(";", 1)[0]) == ["sample"]


def test_installation_failure_stops_builder_and_retains_execution_artifacts(repo, tmp_path):
    snapshot, profile, plan = prepared(repo, tmp_path)

    class FailedInstaller:
        task_id = "offline-orchestration-test"
        base_image_id = "sha256:" + "f" * 64
        image_digests = ["python@sha256:" + "d" * 64]

        def available(self):
            pass

        def prepare_image(self, context):
            return "sha256:" + "1" * 64

        def create(self, image_id, **kwargs):
            return "owned-container"

        def execute(self, container, command, **kwargs):
            return BuildExecutionResult(
                status="FAILED",
                command=command,
                stage=kwargs["stage"],
                exit_code=7,
                stderr="dependency installation failed",
                log_ref="test-transport.log",
            )

        def commit(self, container):
            pytest.fail("A failed installation must not commit an image")

    output = tmp_path / "failed-build"
    result = build_environment(profile, snapshot, plan, output, FailedInstaller())
    assert result.status == "FAILED"
    assert result.failure_stage == "venv"
    assert result.image_id is None
    assert result.executions[0].exit_code == 7
    saved = json.loads((output / "build_result.json").read_text())
    assert saved["readiness"] == "NOT_VERIFIED"
    assert saved["base_image_id"] == FailedInstaller.base_image_id
    assert saved["image_digests"] == FailedInstaller.image_digests
    assert saved["executions"][0]["stderr"] == "dependency installation failed"
    assert (output / "source_manifest.json").exists()
    assert (output / "trace.jsonl").exists()


def test_denied_plan_saves_result_before_executor_is_consulted(repo, tmp_path):
    snapshot, profile, plan = prepared(repo, tmp_path)
    plan.system_packages.append("evil")
    result = build_environment(profile, snapshot, plan, tmp_path / "denied", executor=object())
    assert result.status == "DENIED"
    assert result.failure_stage == "validation"


def test_unconfirmed_installer_removal_prevents_success_and_records_owned_id(repo, tmp_path):
    snapshot, profile, plan = prepared(repo, tmp_path)

    class UnconfirmedCleanup:
        task_id = "cleanup-transport-test"
        cleanup_pending = ["installer"]

        def available(self):
            pass

        def prepare_image(self, context):
            return "sha256:" + "1" * 64

        def create(self, image_id, **kwargs):
            return "installer"

        def execute(self, container, command, **kwargs):
            return BuildExecutionResult(
                status="SUCCESS",
                command=command,
                stage=kwargs["stage"],
                exit_code=0,
                stdout='{"version":"3.12.1","executable":"/workspace/state/venv/bin/python"}',
            )

        def commit(self, container):
            return "sha256:" + "2" * 64

        def remove(self, container):
            return False

    result = build_environment(profile, snapshot, plan, tmp_path / "uncertain", UnconfirmedCleanup())
    assert result.status == "UNKNOWN_OUTCOME"
    assert result.cleanup_pending == ["installer"]
    assert not any(e.stage == "python" for e in result.executions)


@pytest.mark.skipif(os.environ.get("REPOREADY_DOCKER_TESTS") != "1", reason="opt-in real Docker build")
def test_real_builder_installs_and_smoke_checks_a_committed_project(repo, tmp_path):
    # The shared static-parser fixture deliberately omits packaging version metadata.
    pyproject = repo / "pyproject.toml"
    pyproject.write_text(
        pyproject.read_text().replace('name = "sample"', 'name = "sample"\nversion = "0.1.0"')
    )
    git(repo, "add", ".")
    git(repo, "commit", "-m", "Complete packaging fixture")
    snapshot, profile, plan = prepared(repo, tmp_path)
    plan.pip_index_url = os.environ.get("REPOREADY_PIP_INDEX_URL") or None
    result = build_environment(profile, snapshot, plan, tmp_path / "real-build", timeout=180)
    assert result.status == "SUCCESS", result.model_dump_json()
    assert result.image_id.startswith("sha256:")
    assert result.readiness == "NOT_VERIFIED"
    assert [e.stage for e in result.executions][-4:] == ["python", "pip_check", "imports", "pytest_collect"]


@pytest.mark.skipif(os.environ.get("REPOREADY_DOCKER_TESTS") != "1", reason="opt-in real native build")
def test_real_builder_compiles_cython_with_controlled_system_dependencies(repo, tmp_path):
    pyproject = repo / "pyproject.toml"
    pyproject.write_text(
        pyproject.read_text()
        .replace('name = "sample"', 'name = "sample"\nversion = "0.1.0"')
        .replace('requires = ["setuptools>=77"]', 'requires = ["setuptools>=77", "Cython>=3,<4"]')
    )
    (repo / "native.pyx").write_text("def answer():\n    return 42\n")
    (repo / "setup.py").write_text(
        "from setuptools import setup\nfrom Cython.Build import cythonize\n"
        "setup(py_modules=['sample'], ext_modules=cythonize('native.pyx'))\n"
    )
    (repo / "sample.py").write_text("from native import answer\nassert answer() == 42\n")
    git(repo, "add", ".")
    git(repo, "commit", "-m", "Add native build fixture")
    snapshot, profile, plan = prepared(repo, tmp_path)
    plan.system_packages = ["build-essential"]
    plan.build_environment = {"CFLAGS": "-O2"}
    plan.build_isolation = False
    plan.pip_index_url = os.environ.get("REPOREADY_PIP_INDEX_URL") or None
    result = build_environment(profile, snapshot, plan, tmp_path / "native-build", timeout=240)
    assert result.status == "SUCCESS", result.model_dump_json()
    assert any(e.stage == "system" for e in result.executions)


@pytest.mark.skipif(
    os.environ.get("REPOREADY_DOCKER_TESTS") != "1", reason="opt-in real offline script build"
)
def test_real_builder_handles_uninstalled_scripts_with_network_disabled(repo, tmp_path):
    git(repo, "rm", "pyproject.toml", "tests/test_sample.py")
    (repo / "sample.py").write_text("def answer():\n    return 42\n")
    (repo / "requirements.txt").write_text("# stdlib only\n")
    git(repo, "add", ".")
    git(repo, "commit", "-m", "Script-only offline fixture")
    snapshot, profile, plan = prepared(repo, tmp_path)
    assert not plan.install_project
    result = build_environment(profile, snapshot, plan, tmp_path / "offline-build", network=False, timeout=60)
    assert result.status == "SUCCESS", result.model_dump_json()
    assert [e.stage for e in result.executions] == ["venv", "python", "pip_check", "imports"]
