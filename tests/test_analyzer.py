import pytest
from conftest import git

from repoready.analyzer import analyze_static
from repoready.repository import RepositoryLoader
from repoready.schemas import RepositoryProfile, SourceReference, validate_sources


def analyze(repo, tmp_path):
    git(repo, "add", ".")
    git(repo, "commit", "--allow-empty", "-m", "fixture")
    snapshot = RepositoryLoader(tmp_path / "snapshots", allowed_roots=[tmp_path]).load(str(repo))
    return snapshot, analyze_static(snapshot)


def test_metadata_ast_dependencies_and_candidate_commands(repo, tmp_path):
    snapshot, profile = analyze(repo, tmp_path)
    assert profile.project_name == "sample"
    assert profile.project_summary == "A sample library"
    assert profile.python_requires == ">=3.11"
    assert profile.dependencies == ["click>=8"]
    assert profile.dependency_groups["optional:test"] == ["pytest>=8"]
    assert profile.dependency_groups["build"] == ["setuptools>=77"]
    assert profile.entry_points == ["sample = sample:main"]
    assert "tests" in profile.test_directories
    module = next(m for m in profile.module_map if m.path == "sample.py")
    assert module.classes == ["App"]
    assert module.functions == ["main"]
    assert module.imports == ["click"]
    assert "pip install -e ." in profile.install_commands
    assert "pytest tests" in profile.test_commands
    assert all(c.status == "candidate" for c in profile.command_candidates)
    assert profile.fact_sources["python_requires"][0].path == "pyproject.toml"
    assert profile.semantic_analysis is None
    assert RepositoryProfile.model_validate_json(profile.model_dump_json()) == profile
    validate_sources(profile, snapshot)


def test_requirements_includes_constraints_and_secrets(repo, tmp_path):
    (repo / "requirements.txt").write_text(
        "requests>=2\n-r requirements-dev.txt\n-c constraints.txt\n"
        "-r ../../credentials.txt\nhttps://user:pass@example.org/x.whl\n"
    )
    (repo / "requirements-dev.txt").write_text("pytest>=8\n-r requirements.txt\n")
    (repo / "constraints.txt").write_text("urllib3<3\n")
    _, profile = analyze(repo, tmp_path)
    assert "requests>=2" in profile.dependencies
    assert "pytest>=8" in profile.dependency_groups["test"]
    assert "urllib3<3" in profile.dependency_groups["constraints"]
    assert "urllib3<3" not in profile.dependencies
    assert "user:pass" not in profile.model_dump_json()
    assert any("include" in u.lower() for u in profile.uncertainties)


def test_setup_cfg_and_literal_setup_py_are_read_without_execution(repo, tmp_path):
    (repo / "pyproject.toml").unlink()
    marker = tmp_path / "executed"
    (repo / "setup.py").write_text(f"""from setuptools import setup
from pathlib import Path
Path({str(marker)!r}).touch()
setup(name="legacy", python_requires=">=3.9", install_requires=["httpx>=0.27"],
      entry_points={{"console_scripts": ["legacy=legacy:main"]}})
""")
    (repo / "setup.cfg").write_text(
        "[options]\ninstall_requires =\n    click>=8\n[tool:pytest]\ntestpaths = tests\n"
    )
    _, profile = analyze(repo, tmp_path)
    assert profile.project_name == "legacy"
    assert profile.python_requires == ">=3.9"
    assert set(profile.dependencies) == {"click>=8", "httpx>=0.27"}
    assert "legacy=legacy:main" in profile.entry_points
    assert not marker.exists()


def test_malformed_and_dynamic_files_preserve_partial_facts(repo, tmp_path):
    (repo / "pyproject.toml").write_text("not [valid toml")
    (repo / "broken.py").write_text("def broken(:")
    (repo / "setup.py").write_text("setup(name=get_name(), install_requires=load_requirements())")
    _, profile = analyze(repo, tmp_path)
    assert any("pyproject.toml" in u for u in profile.uncertainties)
    assert any("broken.py" in u for u in profile.uncertainties)
    assert any("dynamic" in u.lower() for u in profile.uncertainties)
    assert any(m.path == "sample.py" for m in profile.module_map)


def test_ci_lock_pytest_and_uv_are_static_hints(repo, tmp_path):
    (repo / "uv.lock").write_text('version = 1\nrequires-python = ">=3.11"\n')
    (repo / ".github/workflows").mkdir(parents=True)
    (repo / ".github/workflows/tests.yml").write_text(
        "jobs:\n  test:\n    steps:\n      - run: python -m pytest tests\n"
    )
    (repo / "pytest.ini").write_text("[pytest]\ntestpaths = tests\naddopts = -q\n")
    _, profile = analyze(repo, tmp_path)
    assert profile.package_manager == "uv"
    assert "uv.lock" in profile.dependency_files
    assert "python -m pytest tests" in profile.test_commands
    assert profile.pytest_config["pytest.ini"]["addopts"] == "-q"


def test_source_validator_rejects_nonexistent_paths_and_lines(repo, tmp_path):
    snapshot, profile = analyze(repo, tmp_path)
    for reference in [SourceReference(path="invented.py"), SourceReference(path="sample.py", line_start=999)]:
        profile.source_refs = [reference]
        with pytest.raises(ValueError):
            validate_sources(profile, snapshot)


def test_invalid_metadata_types_are_unknown_not_invalid_profile_fields(repo, tmp_path):
    (repo / "pyproject.toml").write_text(
        '[project]\nname = 123\ndescription = 2026-01-01\nrequires-python = ["3.11"]\n'
    )
    _, profile = analyze(repo, tmp_path)
    assert isinstance(profile.project_name, str)
    assert profile.project_summary is None
    assert profile.python_requires is None
    assert profile.uncertainties
    RepositoryProfile.model_validate_json(profile.model_dump_json())


def test_nested_test_directory_and_quoted_commands_are_preserved(repo, tmp_path):
    (repo / "src/pkg/tests").mkdir(parents=True)
    (repo / "src/pkg/tests/test_nested.py").write_text("def test_ok(): pass\n")
    (repo / "README.md").write_text('pip install ".[test]"\n')
    _, profile = analyze(repo, tmp_path)
    assert "src/pkg/tests" in profile.test_directories
    assert "src" not in profile.test_directories
    assert profile.install_commands == ['pip install ".[test]"']


def test_requirement_includes_are_loaded_on_demand(repo, tmp_path):
    (repo / "requirements").mkdir()
    (repo / "requirements.txt").write_text("-r requirements/base.txt\n")
    (repo / "requirements/base.txt").write_text("requests>=2\n")
    _, profile = analyze(repo, tmp_path)
    assert "requests>=2" in profile.dependencies
    assert "requirements/base.txt" in profile.dependency_files


@pytest.mark.parametrize(
    "code,expected",
    [
        ('NAME="before"\nsetup(name=NAME)\nNAME="after"\n', "before"),
        ('NAME="before"\nNAME=compute()\nsetup(name=NAME)\n', "source"),
    ],
)
def test_setup_names_use_only_preceding_provable_constants(repo, tmp_path, code, expected):
    (repo / "pyproject.toml").unlink()
    (repo / "setup.py").write_text(code)
    _, profile = analyze(repo, tmp_path)
    assert profile.project_name == expected


def test_conventional_src_layout_does_not_become_part_of_import_name(repo, tmp_path):
    (repo / "src/library").mkdir(parents=True)
    (repo / "src/library/__init__.py").write_text("class Library: pass\n")
    _, profile = analyze(repo, tmp_path)
    assert next(m for m in profile.module_map if m.path == "src/library/__init__.py").module_name == "library"


def test_unreadable_requirements_include_preserves_available_facts(repo, tmp_path):
    (repo / "requirements.txt").write_text("requests>=2\n-r opaque.txt\n")
    (repo / "opaque.txt").write_bytes(b"\0\xff")
    _, profile = analyze(repo, tmp_path)
    assert "requests>=2" in profile.dependencies
    assert any("include" in value.lower() for value in profile.uncertainties)


def test_relative_path_requirement_recorded_as_uncertainty(tmp_path):
    repo = tmp_path / "relreq"
    (repo / "example").mkdir(parents=True)
    (repo / "pyproject.toml").write_text(
        '[project]\nname = "relreq"\nversion = "0.1.0"\ndependencies = ["click>=8.1"]\n',
        encoding="utf-8",
    )
    (repo / "example" / "requirements.txt").write_text("../../\npytest>=8\n", encoding="utf-8")
    from repoready.analyst import analyze_static
    from repoready.planner import plan_environment
    from repoready.repository import RepositorySnapshot

    snap = RepositorySnapshot(
        repo, str(repo), None, "a" * 40, "HEAD", ("pyproject.toml", "example/requirements.txt")
    )
    profile = analyze_static(snap)
    assert "../../" not in profile.dependencies
    assert "click>=8.1" in profile.dependencies
    assert "pytest>=8" in profile.dependencies
    assert any("example/requirements.txt" in u for u in profile.uncertainties)
    plan = plan_environment(profile, snap, None)
    assert "click>=8.1" in plan.runtime_dependencies
