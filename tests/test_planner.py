import json

import pytest
from conftest import git
from corecoder.llm import LLMResponse
from test_runtime import ScriptedModel

from repoready.analyzer import analyze_static
from repoready.environment import EnvironmentPlan, installation_commands, validate_plan
from repoready.planner import PlanningError, plan_environment
from repoready.repository import RepositoryLoader
from repoready.runtime import AgentRuntime


def inputs(repo, tmp_path):
    snapshot = RepositoryLoader(tmp_path / "snapshots", allowed_roots=[tmp_path]).load(str(repo))
    return analyze_static(snapshot), snapshot


def test_rule_plan_preserves_dependency_roles_and_executes_supported_order(repo, tmp_path):
    profile, snapshot = inputs(repo, tmp_path)
    profile.python_requires = ">=3.11,<3.12"
    plan = plan_environment(profile, snapshot)
    assert plan.python_version == "3.11"
    assert plan.base_image == "python:3.11-slim-bookworm"
    assert plan.runtime_dependencies == ["click>=8"]
    assert plan.build_dependencies == ["setuptools>=77"]
    assert plan.test_dependencies == ["pytest>=8"]
    assert plan.build_backend == "setuptools.build_meta"
    assert plan.import_targets == ["sample"]
    commands = installation_commands(plan)
    assert [stage for stage, _, _ in commands] == ["venv", "build", "runtime", "project", "test"]
    assert commands[3][1] == ["/workspace/state/venv/bin/python", "-m", "pip", "install", "--no-input", "."]
    validate_plan(plan, profile, snapshot)


@pytest.mark.parametrize(
    "field,value",
    [
        ("base_image", "attacker/image:latest"),
        ("commit_sha", "a" * 40),
        ("runtime_dependencies", ["pkg @ https://evil.invalid/pkg.whl"]),
        ("runtime_dependencies", ["--index-url=https://evil.invalid"]),
        ("system_packages", ["curl;id"]),
        ("build_environment", {"OPENAI_API_KEY": "secret"}),
        ("build_environment", {"PATH": "/tmp/evil"}),
        ("working_directory", "/etc"),
        ("import_targets", ["os;print(1)"]),
        ("test_commands", [["bash", "-c", "id"]]),
        ("install_steps", ["project", "venv"]),
        ("python_version", "3.8"),
    ],
)
def test_invalid_plan_rejected_before_execution(repo, tmp_path, field, value):
    profile, snapshot = inputs(repo, tmp_path)
    data = plan_environment(profile, snapshot).model_dump()
    data[field] = value
    with pytest.raises(ValueError):
        validate_plan(EnvironmentPlan.model_validate(data), profile, snapshot)


def test_changed_snapshot_and_impossible_python_fail_closed(repo, tmp_path):
    profile, snapshot = inputs(repo, tmp_path)
    plan = plan_environment(profile, snapshot)
    (snapshot.root / "sample.py").write_text("raise RuntimeError('tampered')")
    with pytest.raises(ValueError, match="snapshot"):
        validate_plan(plan, profile, snapshot)
    profile.python_requires = "<3.9"
    with pytest.raises(PlanningError, match="Python"):
        plan_environment(profile, snapshot)


def test_agent_proposal_uses_real_runtime_and_same_policy(repo, tmp_path):
    profile, snapshot = inputs(repo, tmp_path)
    proposal = {
        "assumptions": ["Compiler may be needed"],
        "system_packages": ["gcc"],
        "source_refs": [{"path": "pyproject.toml"}],
    }
    runtime = AgentRuntime(ScriptedModel([LLMResponse(content=json.dumps(proposal))]))
    plan = plan_environment(profile, snapshot, runtime)
    assert plan.system_packages == ["gcc"]
    assert plan.mode == "agent"
    assert plan.agent_result.status == "completed"
    proposal["build_environment"] = {"LD_PRELOAD": "/tmp/evil.so"}
    runtime = AgentRuntime(ScriptedModel([LLMResponse(content=json.dumps(proposal))]))
    with pytest.raises(PlanningError):
        plan_environment(profile, snapshot, runtime)


def test_no_build_isolation_installs_declared_backend_first(repo, tmp_path):
    profile, snapshot = inputs(repo, tmp_path)
    plan = plan_environment(profile, snapshot)
    plan.build_isolation = False
    validate_plan(plan, profile, snapshot)
    project = next(argv for stage, argv, _ in installation_commands(plan) if stage == "project")
    assert "--no-build-isolation" in project


def test_import_smoke_prefers_distribution_package_over_documentation(repo, tmp_path):
    (repo / "docs_src").mkdir()
    (repo / "docs_src/__init__.py").write_text("")
    git(repo, "add", ".")
    git(repo, "commit", "-m", "Add documentation package")
    profile, snapshot = inputs(repo, tmp_path)
    plan = plan_environment(profile, snapshot)
    assert plan.import_targets == ["sample"]


def test_patch_python_constraint_accepts_potentially_compatible_minor(repo, tmp_path):
    profile, snapshot = inputs(repo, tmp_path)
    profile.python_requires = ">=3.12.1,<3.13"
    assert plan_environment(profile, snapshot).python_version == "3.12"


def test_packaged_url_dependency_is_rejected_even_when_static_analyzer_omits_it(repo, tmp_path):
    path = repo / "pyproject.toml"
    path.write_text(path.read_text().replace('"click>=8"', '"example @ https://example.invalid/pkg.whl"'))
    git(repo, "add", ".")
    git(repo, "commit", "-m", "Unsupported direct package URL")
    profile, snapshot = inputs(repo, tmp_path)
    with pytest.raises(ValueError, match="URL"):
        plan_environment(profile, snapshot)


@pytest.mark.parametrize("kind", ["build", "setup_cfg", "setup_py", "dynamic_file", "poetry"])
def test_retained_package_inputs_cannot_reintroduce_unsupported_downloads(repo, tmp_path, kind):
    pyproject = repo / "pyproject.toml"
    if kind == "build":
        pyproject.write_text(
            pyproject.read_text().replace('"setuptools>=77"', '"evil @ https://example.invalid/a.whl"')
        )
    elif kind == "setup_cfg":
        (repo / "setup.cfg").write_text(
            "[options]\ninstall_requires = evil @ https://example.invalid/a.whl\n"
        )
    elif kind == "setup_py":
        (repo / "setup.py").write_text(
            "from setuptools import setup\nsetup(install_requires=['evil @ https://example.invalid/a.whl'])\n"
        )
    elif kind == "dynamic_file":
        pyproject.write_text(
            pyproject.read_text() + '\n[tool.setuptools.dynamic]\ndependencies = {file = "input.txt"}\n'
        )
        (repo / "input.txt").write_text("--index-url https://example.invalid/simple\n")
    else:
        pyproject.write_text(
            pyproject.read_text()
            + '\n[tool.poetry.dependencies]\nevil = {url = "https://example.invalid/a.whl"}\n'
        )
    git(repo, "add", ".")
    git(repo, "commit", "-m", "Unsupported retained input")
    profile, snapshot = inputs(repo, tmp_path)
    with pytest.raises(ValueError):
        plan_environment(profile, snapshot)
