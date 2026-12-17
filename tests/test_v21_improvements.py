"""Clean-checkout regression tests for Phase 07B audit corrections and v2.1 fixes.

All fixtures and mock Docker clients are independently synthesized; ZERO dependency
on gitignored benchmarks/results/raw/ data and ZERO hardcoded repo names.
"""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from benchmarks.audit_v2 import summarize_bm25_case, summarize_recovery_rows
from repoready.analyzer import _classify_requirements_group, analyze_static
from repoready.context import fit_messages
from repoready.diagnostic import (
    _compact_dep_list,
    _compact_diagnostic_plan,
    _compact_history_diff,
    diagnostic_tools,
)
from repoready.environment import (
    BuildExecutionResult,
    BuildResult,
    EnvironmentPlan,
    is_valid_import_target,
    validate_plan,
)
from repoready.planner import plan_environment
from repoready.repository import RepositoryLoader
from repoready.sandbox import _ENV, DockerExecutor, DockerOperationError


def _make_git_repo(tmp_path: Path, files: dict[str, str]) -> Path:
    repo = tmp_path / "synth_repo"
    repo.mkdir(parents=True, exist_ok=True)
    for rel, content in files.items():
        target = repo / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "Synth"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.email", "synth@local"], cwd=repo, check=True)
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=repo, check=True)
    return repo


# ---------------------------------------------------------------------------
# 1. Clean-checkout synthetic audit statistics tests (NO raw/ dependency)
# ---------------------------------------------------------------------------


def test_audit_false_recovery_separates_partial_blocked_and_zero_recovered():
    """False Recovery counts ONLY RECOVERED+(FAILED|NOT_VERIFIED); PARTIAL/BLOCKED tracked separately."""
    # Zero recovered -> N/A
    s_empty = summarize_recovery_rows(
        [
            {"recovery_status": "NOT_RECOVERED", "readiness": "NOT_VERIFIED"},
            {"recovery_status": "INITIAL_SUCCESS", "readiness": "PARTIAL"},
        ]
    )
    assert s_empty["recovered"] == 0
    assert s_empty["false_recovery_rate"] == "N/A"
    assert s_empty["false_recovery_count"] == 0

    # Mixed READY, PARTIAL, BLOCKED, FAILED, NOT_VERIFIED among RECOVERED rows
    s_mix = summarize_recovery_rows(
        [
            {"recovery_status": "RECOVERED", "readiness": "READY"},
            {"recovery_status": "RECOVERED", "readiness": "PARTIAL"},
            {"recovery_status": "RECOVERED", "readiness": "BLOCKED"},
            {"recovery_status": "RECOVERED", "readiness": "FAILED"},
            {"recovery_status": "RECOVERED", "readiness": "NOT_VERIFIED"},
        ]
    )
    assert s_mix["recovered"] == 5
    assert s_mix["false_recovery_count"] == 2
    assert s_mix["recovered_partial_count"] == 1
    assert s_mix["recovered_blocked_count"] == 1
    assert s_mix["false_recovery_rate"] == 0.4


def test_audit_bm25_separates_retrieval_hit_delivery_and_citation():
    """Distinguish retrieval Hit@3 (returned_ids), delivery (sent_ids), citation, and missing raw records."""
    # Case A: Hit + Delivered + Cited
    c_all = summarize_bm25_case(
        expected_direct_ids=["kb-1"],
        retrievals=[{"returned_ids": ["kb-1", "kb-2"], "injected_ids": ["kb-1"], "sent_ids": ["kb-1"]}],
        request_usage=[{"sent_ids": ["kb-1"]}],
        cited_ids=["kb-1"],
    )
    assert c_all["retrieval_hit_at_3"] is True
    assert c_all["delivered_expected"] is True
    assert c_all["cited_expected"] is True

    # Case B: Retrieval HIT, but NOT delivered (truncated by context budget -> sent_ids=[])
    c_dropped = summarize_bm25_case(
        expected_direct_ids=["kb-1"],
        retrievals=[{"returned_ids": ["kb-1", "kb-2"], "injected_ids": ["kb-1"], "sent_ids": []}],
        request_usage=[{"sent_ids": []}],
        cited_ids=[],
    )
    assert c_dropped["retrieval_hit_at_3"] is True
    assert c_dropped["delivered_expected"] is False
    assert c_dropped["delivered"] is False
    assert c_dropped["cited_expected"] is False

    # Case C: Raw retrievals missing returned_ids -> retrieval_hit_at_3 MUST be None (never inferred)
    c_missing = summarize_bm25_case(
        expected_direct_ids=["kb-1"],
        retrievals=[],
        request_usage=[{"sent_ids": ["kb-1"]}],
        cited_ids=[],
    )
    assert c_missing["retrieval_hit_at_3"] is None
    assert c_missing["delivered_expected"] is True


# ---------------------------------------------------------------------------
# 2. Large dependency compaction (850+ deps, protected/build_constraints, diffs, pagination)
# ---------------------------------------------------------------------------


def test_v21_large_deps_850_multi_round_diff_and_paginated_tool(tmp_path):
    """850+ deps across plan fields + multi-round history diffs fit context; tool pages full lists."""
    deps_850 = [f"synth-pkg-{i:04d}>=1.{i % 10}.0" for i in range(850)]
    deps_850.append("critical-missing-dep>=3.0")

    repo = _make_git_repo(
        tmp_path,
        {
            "requirements.txt": "\n".join(deps_850) + "\n",
            "mypkg/__init__.py": "X = 1\n",
            "tests/test_x.py": "def test_x(): assert True\n",
        },
    )
    snapshot = RepositoryLoader(tmp_path / "ws", allowed_roots=[tmp_path]).load(str(repo))
    profile = analyze_static(snapshot)
    plan = plan_environment(profile, snapshot)
    plan = plan.model_copy(
        update={
            "protected_requirements": list(deps_850),
            "build_constraints": list(deps_850[:300]),
        }
    )
    assert len(plan.runtime_dependencies) == 851
    assert len(plan.protected_requirements) == 851
    assert len(plan.build_constraints) == 300

    prio = {"critical-missing-dep"}
    compact_plan = _compact_diagnostic_plan(plan.model_dump(exclude={"agent_result"}), priority_tokens=prio)
    compact_decl, omitted_decl = _compact_dep_list(
        deps_850, priority_tokens=prio, limit=60, label="declared_dependencies"
    )
    assert compact_plan["runtime_dependencies_total"] == 851
    assert compact_plan["protected_requirements_total"] == 851
    assert compact_plan["build_constraints_total"] == 300
    assert "critical-missing-dep>=3.0" in compact_plan["protected_requirements"]
    assert omitted_decl == 851 - 60

    # Multi-round history diffs with 851-item before/after arrays must also compact cleanly
    raw_diff = {
        "runtime_dependencies": {"before": list(deps_850), "after": list(deps_850)},
        "protected_requirements": {"before": list(deps_850), "after": list(deps_850)},
    }
    compact_hist = [
        {"fingerprint": f"fp-{r}", "diff": _compact_history_diff(raw_diff, priority_tokens=prio, limit=20)}
        for r in range(2)
    ]
    messages = [
        {"role": "system", "content": "Diagnose build failure."},
        {
            "role": "user",
            "content": "Repository data:\n"
            + json.dumps(
                {
                    "current_plan": compact_plan,
                    "declared_dependencies": compact_decl,
                    "history": compact_hist,
                }
            ),
        },
    ]
    fitted = fit_messages(messages, [], context_tokens=16384, output_tokens=2048)
    assert len(fitted) == 2

    # Paginated get_environment_plan tool reads exact full slices on demand
    br = BuildResult(
        task_id="t1",
        commit_sha=snapshot.commit_sha,
        snapshot_digest=plan.snapshot_digest,
        plan_digest="d" * 64,
        status="FAILED",
        executions=[BuildExecutionResult(stage="runtime", command=["pip"], status="FAILED", exit_code=1)],
    )
    tools = {t.name: t for t in diagnostic_tools(profile, snapshot, plan, br, tmp_path, [], None)}
    page_json = json.loads(
        tools["get_environment_plan"].execute(section="protected_requirements", offset=800, limit=60)
    )
    assert page_json["total"] == 851
    assert page_json["offset"] == 800
    assert page_json["has_more"] is False
    assert len(page_json["items"]) == 51
    assert "critical-missing-dep>=3.0" in page_json["items"]


def test_declared_dependencies_default_and_paged(tmp_path):
    repo = _make_git_repo(tmp_path, {"requirements.txt": "requests>=2\nclick==8.1.0\nidna\n"})
    snapshot = RepositoryLoader(tmp_path / "ws", allowed_roots=[tmp_path]).load(str(repo))
    profile = analyze_static(snapshot)
    plan = plan_environment(profile, snapshot)
    tool = next(
        t
        for t in diagnostic_tools(profile, snapshot, plan, None, tmp_path, [], None)
        if t.name == "get_environment_plan"
    )
    expected = ["requests>=2", "click==8.1.0", "idna"]
    assert json.loads(tool.execute())["declared_dependencies"] == expected
    page = json.loads(tool.execute(section="declared_dependencies", offset=1, limit=1))
    assert page["items"] == expected[1:2]
    assert page["has_more"] and page["total"] == 3
    assert json.loads(tool.execute(section="declared_dependencies", offset=3))["items"] == []


@pytest.mark.parametrize("path", ["constraints/base.txt", "requirements/pins.in"])
def test_constraints_are_not_install_targets(tmp_path, path):
    repo = _make_git_repo(
        tmp_path,
        {
            "requirements.txt": f"requests\n-c {path}\n",
            path: "urllib3==2.0.0\n",
        },
    )
    snapshot = RepositoryLoader(tmp_path / "ws", allowed_roots=[tmp_path]).load(str(repo))
    plan = plan_environment(analyze_static(snapshot), snapshot)
    assert plan.constraints == ["urllib3==2.0.0"]
    assert plan.runtime_dependencies == ["requests"]
    assert "urllib3==2.0.0" not in plan.test_dependencies


def test_explicit_install_and_constraint_roles_survive_nested_includes(tmp_path):
    repo = _make_git_repo(
        tmp_path,
        {
            "requirements.txt": "--constraint requirements/pins.txt\n-r requirements/shared.txt\n",
            "requirements/pins.txt": "-r unused.txt\n-r shared.txt\n",
            "requirements/unused.txt": "idna==3.7\n",
            "requirements/shared.txt": "click==8.1.0\n",
        },
    )
    snapshot = RepositoryLoader(tmp_path / "ws", allowed_roots=[tmp_path]).load(str(repo))
    plan = plan_environment(analyze_static(snapshot), snapshot)
    assert set(plan.constraints) == {"idna==3.7", "click==8.1.0"}
    assert plan.runtime_dependencies == ["click==8.1.0"]


# ---------------------------------------------------------------------------
# 3. Requirements discovery: filename, directory semantics & explicit -r
# ---------------------------------------------------------------------------


def test_v21_requirements_discovery_dirs_filenames_and_explicit_includes(tmp_path):
    """analyze_static -> plan_environment handles docs/, examples/, requirements/*, and explicit -r."""
    assert _classify_requirements_group("docs/requirements.txt") == "optional"
    assert _classify_requirements_group("examples/requirements.txt") == "optional"
    assert _classify_requirements_group("requirements/test.txt") == "test"
    assert _classify_requirements_group("requirements/optional.txt") == "optional"
    assert _classify_requirements_group("requirements_ipu.txt") == "optional"
    assert _classify_requirements_group("requirements/base.txt") == "runtime"

    repo = _make_git_repo(
        tmp_path,
        {
            "requirements.txt": "-r extra/core_reqs.txt\nrequests>=2.31\n",
            "extra/core_reqs.txt": "pydantic>=2.0\n",
            "docs/requirements.txt": "sphinx>=7.0\n",
            "examples/requirements.txt": "matplotlib>=3.8\n",
            "requirements/test.txt": "pytest>=8.0\n",
            "requirements/optional.txt": "scipy >==1.4\n",
            "requirements_ipu.txt": "poptorch>=3.0\n",
            "mypkg/__init__.py": "VERSION = '0.1.0'\n",
            "tests/test_ok.py": "def test_ok(): assert True\n",
        },
    )
    snapshot = RepositoryLoader(tmp_path / "ws", allowed_roots=[tmp_path]).load(str(repo))
    profile = analyze_static(snapshot)
    plan = plan_environment(profile, snapshot)

    assert "requests>=2.31" in plan.runtime_dependencies
    assert "pydantic>=2.0" in plan.runtime_dependencies  # explicit -r from runtime inherited runtime
    assert "pytest>=8.0" in plan.test_dependencies
    for excluded in ("sphinx", "matplotlib", "scipy", "poptorch"):
        assert not any(excluded in dep for dep in plan.runtime_dependencies)


# ---------------------------------------------------------------------------
# 4. Unified illegal import target validation in final validate_plan() layer
# ---------------------------------------------------------------------------


def test_v21_validate_plan_enforces_legal_import_targets_for_static_and_agent(tmp_path):
    """validate_plan rejects __init__, __main__, dunders, setup, and conftest for all plans."""
    assert is_valid_import_target("realpkg") is True
    assert is_valid_import_target("realpkg.sub") is True
    for bad in ("__init__", "__main__", "pkg.__init__", "setup", "conftest", "tests", "not-valid"):
        assert is_valid_import_target(bad) is False

    repo = _make_git_repo(
        tmp_path,
        {
            "__init__.py": "# root init\n",
            "__main__.py": "print('hi')\n",
            "realpkg/__init__.py": "X = 1\n",
            "tests/test_ok.py": "def test_ok(): assert True\n",
        },
    )
    snapshot = RepositoryLoader(tmp_path / "ws", allowed_roots=[tmp_path]).load(str(repo))
    profile = analyze_static(snapshot)
    static_plan = plan_environment(profile, snapshot)
    assert static_plan.import_targets == ["realpkg"]
    validate_plan(static_plan, profile, snapshot)  # valid passes

    # Agent-proposed plan attempting illegal import_targets must be rejected by validate_plan()
    for bad_target in ("__init__", "__main__", "realpkg.__init__", "conftest"):
        bad_plan = EnvironmentPlan.model_validate(
            {**static_plan.model_dump(), "mode": "agent", "import_targets": [bad_target]}
        )
        with pytest.raises(ValueError, match="illegal import target"):
            validate_plan(bad_plan, profile, snapshot)


# ---------------------------------------------------------------------------
# 5. Read-only container COVERAGE_FILE & Docker commit isolated timeout
# ---------------------------------------------------------------------------


def test_v21_coverage_file_env_targets_tmp():
    """Sandbox _ENV sets COVERAGE_FILE=/tmp/.coverage while keeping repo mount read-only."""
    assert _ENV.get("COVERAGE_FILE") == "/tmp/.coverage"
    assert _ENV.get("HOME") == "/tmp"


def test_v21_commit_isolated_timeout_global_deadline_and_duplicate_guard(tmp_path):
    """Commit never mutates shared client.api.timeout, respects deadline, and blocks duplicate commits."""

    class ReadTimeout(Exception):
        pass

    commit_calls = {"n": 0}
    api_obj = SimpleNamespace(timeout=10.0)

    class FakeContainer:
        id = "cid-1"

        def __init__(self, labels, *, hang: float = 0.0):
            self._hang = hang
            self.attrs = {
                "Config": {"Labels": dict(labels)},
                "HostConfig": {"Privileged": False, "Binds": None, "Devices": None, "CapAdd": None},
                "Mounts": [],
            }

        def reload(self):
            return None

        def commit(self, conf=None):
            commit_calls["n"] += 1
            assert api_obj.timeout == 10.0  # shared client timeout MUST NOT be mutated
            if self._hang:
                time.sleep(self._hang)
            raise ReadTimeout("UnixHTTPConnectionPool: Read timed out")

    client = SimpleNamespace(api=api_obj)
    executor = DockerExecutor(tmp_path / "out", timeout=600, commit_timeout=240.0, client=client)
    executor._containers["cid-1"] = FakeContainer(executor.labels)

    with pytest.raises(DockerOperationError) as exc1:
        executor.commit("cid-1")
    assert exc1.value.status == "UNKNOWN_OUTCOME"
    assert exc1.value.stage == "commit"
    assert api_obj.timeout == 10.0
    assert commit_calls["n"] == 1

    # Duplicate commit on same container is refused without calling daemon again
    with pytest.raises(DockerOperationError) as exc2:
        executor.commit("cid-1")
    assert exc2.value.status == "UNKNOWN_OUTCOME"
    assert "Duplicate commit" in str(exc2.value)
    assert commit_calls["n"] == 1

    # Background hang bounded by commit timeout / global deadline -> UNKNOWN_OUTCOME
    executor2 = DockerExecutor(
        tmp_path / "out2",
        timeout=600,
        commit_timeout=0.2,
        deadline=time.monotonic() + 0.2,
        client=client,
    )
    executor2._containers["cid-2"] = FakeContainer(executor2.labels, hang=1.5)
    with pytest.raises(DockerOperationError) as exc3:
        executor2.commit("cid-2")
    assert exc3.value.status == "UNKNOWN_OUTCOME"
    assert exc3.value.stage == "commit"
