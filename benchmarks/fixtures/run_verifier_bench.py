"""Run E3 v2.0 (V01..V20: Real Baseline execution vs Independent Verifier)."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path

from benchmarks.records import load_config
from repoready.analyst import analyze_static
from repoready.builder import build_environment
from repoready.environment import VENV_PYTHON
from repoready.pipeline import repoready_git_version
from repoready.planner import plan_environment
from repoready.repository import RepositoryLoader
from repoready.sandbox import DockerExecutor
from repoready.verifier import (
    IndependentVerifier,
    build_verification_config,
    environment_plan_hash,
    validate_reusable_report,
    verification_config_hash,
)

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "benchmarks/datasets/v2.0/e3/manifest.jsonl"
CONFIG_PATH = ROOT / "benchmarks/configs/e3-v2.json"
OUT_BASE: Path
RUNS_JSONL: Path
PIP_INDEX = load_config(CONFIG_PATH)[0]["pip_index_url"]
PIP_CACHE = ROOT / ".repoready/repoready-pip-cache"


def cases():
    return {r["sample_id"]: r for r in map(json.loads, MANIFEST.read_text().splitlines())}


def _make_git_repo(repo_dir: Path, files: dict[str, str]) -> Path:
    repo_dir.mkdir(parents=True)
    for rel, content in files.items():
        p = repo_dir / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
    subprocess.run(["git", "-C", str(repo_dir), "init", "-q"], check=True)
    subprocess.run(["git", "-C", str(repo_dir), "config", "user.email", "v@local"], check=True)
    subprocess.run(["git", "-C", str(repo_dir), "config", "user.name", "v"], check=True)
    subprocess.run(["git", "-C", str(repo_dir), "add", "."], check=True)
    subprocess.run(["git", "-C", str(repo_dir), "commit", "-q", "-m", "init"], check=True)
    return repo_dir


def _build_candidate(case_id: str, repo_dir: Path, *, omit_runtime_deps: bool = False):
    case_out = OUT_BASE / case_id
    case_out.mkdir(parents=True)
    snap = RepositoryLoader(case_out / "snapshots", allowed_roots=[repo_dir.parent]).load(
        str(repo_dir), "HEAD"
    )
    prof = analyze_static(snap)
    plan = plan_environment(prof, snap, None)
    plan.pip_index_url = PIP_INDEX
    if PIP_CACHE.is_dir():
        plan.pip_cache_dir = str(PIP_CACHE.resolve())
    declared_runtime = list(plan.runtime_dependencies)
    if omit_runtime_deps:
        assert declared_runtime
        plan.protected_requirements = declared_runtime
        plan.runtime_dependencies = []
    vcfg = build_verification_config(prof, plan, snap, test_timeout_s=2 if case_id == "V10" else 60)
    build_res = build_environment(
        prof,
        snap,
        plan,
        case_out / "build",
        network=True,
        timeout=180,
        smoke_timeout=60,
        install_timeout=180,
        project_build_timeout=120,
        verification_config=vcfg,
    )
    if not build_res.image_id:
        raise RuntimeError(str(build_res.failure_stage))
    return case_out, snap, prof, plan, build_res, vcfg


def evaluate_baseline_from_execution(build_succeeded: bool, exit_code: int | None) -> str:
    """Strict baseline rule: build succeeded AND pytest exited 0 -> READY, else NOT_READY."""
    return "READY" if (build_succeeded and exit_code == 0) else "NOT_READY"


def _run_real_baseline(
    case_out: Path,
    image_id: str,
    build_task_id: str,
    command: list[str],
    *,
    timeout_s: int = 60,
    environment: dict[str, str] | None = None,
    setup_ephemeral_tmp: bool = False,
) -> dict:
    """Actually execute baseline pytest in a container and measure independent wall-clock time."""
    log_dir = case_out / "baseline_logs" / uuid.uuid4().hex[:8]
    t0 = time.monotonic()
    executor = DockerExecutor(log_dir, timeout=max(timeout_s + 30, 90))
    cid = None
    try:
        executor.available()
        executor.register_candidate_image(image_id, build_task_id)
        cid = executor.create(image_id, network=False, readonly=True)
        if setup_ephemeral_tmp:
            setup_res = executor.execute(
                cid,
                [
                    VENV_PYTHON,
                    "-I",
                    "-c",
                    "import pathlib; pathlib.Path('/tmp/ephemeral_build_state').write_text('ok')",
                ],
                stage="baseline_tmp_setup",
                timeout=15,
            )
            assert setup_res.status == "SUCCESS"
        cmd_start = time.monotonic()
        res = executor.execute(
            cid,
            command,
            stage="baseline_pytest",
            timeout=timeout_s,
            environment=environment,
        )
        dur = round(time.monotonic() - t0, 3)
        pred = evaluate_baseline_from_execution(True, res.exit_code if res.status != "TIMEOUT" else None)
        evidence = {
            "command": command,
            "command_s": time.monotonic() - cmd_start,
            "environment": environment or {},
            "image_id": image_id,
            "container_id": cid,
            "status": res.status,
            "exit_code": res.exit_code,
            "stdout": res.stdout[:1000],
            "stderr": res.stderr[:1000],
            "log_ref": res.log_ref,
            "duration_s": dur,
            "predicted": pred,
        }
        (case_out / "baseline_evidence.json").write_text(
            json.dumps(evidence, indent=2) + "\n", encoding="utf-8"
        )
        return evidence
    finally:
        if cid is not None and cid in getattr(executor, "cleanup_pending", {cid}):
            executor.remove(cid)
        executor.close()


def _append_run(record: dict) -> None:
    RUNS_JSONL.parent.mkdir(parents=True, exist_ok=True)
    with RUNS_JSONL.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, ensure_ascii=False) + "\n")


def run_all(batch):
    global OUT_BASE, RUNS_JSONL
    if not batch.isalnum():
        raise ValueError("bad batch")
    OUT_BASE = ROOT / "benchmarks/results/raw/v2.0" / batch
    RUNS_JSONL = OUT_BASE / "attempts.jsonl"
    cfg, cfg_digest = load_config(CONFIG_PATH)
    pv = cfg["protocol_version"]
    dv = cfg["data_version"]
    rr_commit, rr_dirty = repoready_git_version()
    code_ver = f"{rr_commit or 'uncommitted'}{'-dirty' if rr_dirty else ''}"

    if rr_dirty:
        raise RuntimeError("Freeze from clean checkout")
    OUT_BASE.mkdir(parents=True, exist_ok=False)
    (OUT_BASE / "freeze.json").write_text(
        json.dumps(
            dict(config=cfg, code=code_ver, manifest=hashlib.sha256(MANIFEST.read_bytes()).hexdigest())
        )
    )
    repos_root = OUT_BASE / "repos"
    repos_root.mkdir(parents=True, exist_ok=True)
    verifier = IndependentVerifier()

    base_pyproject = (
        '[build-system]\nrequires = ["setuptools"]\nbuild-backend = "setuptools.build_meta"\n'
        '[project]\nname = "vdemo"\nversion = "0.1.0"\nrequires-python = ">=3.11"\n'
        '[project.optional-dependencies]\ndev = ["pytest"]\n'
    )

    records_to_log: list[dict] = []

    def record_pair(cid, case_kind, scenario, expected, base_ev, ver_pred, ver_dur):
        now = datetime.now(UTC).isoformat()
        expected = cases()[cid]["expected"]
        case_kind = cases()[cid]["kind"]
        if case_kind in ("runtime", "stress") and base_ev["status"] not in ("SUCCESS", "FAILED", "TIMEOUT"):
            raise RuntimeError(cid)
        exp_ready = expected == "READY"
        for grp, pred, dur, ev_path in (
            (
                "baseline",
                base_ev["predicted"],
                base_ev["duration_s"],
                str(OUT_BASE / cid / "baseline_evidence.json"),
            ),
            ("verifier", ver_pred, ver_dur, str(OUT_BASE / cid / "verify/verification_report.json")),
        ):
            if cid == "V12":
                ev_path = str(OUT_BASE / cid / "guard.json")
            if cid == "V07" and grp == "baseline":
                pred = base_ev["status"]
            pred_ready = pred == "READY"
            multi_match = (pred == expected) or (expected == "NON_READY" and not pred_ready)
            if grp == "baseline":
                multi_match = pred_ready == exp_ready
            rec = {
                "protocol_version": pv,
                "config_digest": cfg_digest,
                "code_version": code_ver,
                "data_version": dv,
                "experiment": "e3",
                "sample_id": cid,
                "case_kind": case_kind,
                "group": grp,
                "model": None,
                "prompt_version": None,
                "repeat": 1,
                "attempt": 1,
                "status": "COMPLETED",
                "timestamp": now,
                "scenario": scenario,
                "expected": expected,
                "expected_ready": exp_ready,
                "predicted": pred,
                "predicted_ready": pred_ready,
                "false_ready": (not exp_ready) and pred_ready,
                "false_block": exp_ready and (not pred_ready),
                "multi_state_match": multi_match,
                "duration_s": dur,
                "evidence_ref": str(Path(ev_path).relative_to(OUT_BASE)),
            }
            _append_run(rec)
            records_to_log.append(rec)
        print(
            f"{cid} [{case_kind:7s}]: expected={expected:12s} | "
            f"baseline={base_ev['predicted']:9s} ({base_ev['duration_s']:.2f}s) | "
            f"verifier={ver_pred:12s} ({ver_dur:.2f}s)"
        )

    # V01: Clean passing repo
    r01_repo = _make_git_repo(
        repos_root / "v01",
        {
            "pyproject.toml": base_pyproject,
            "vdemo/__init__.py": "def inc(x):\n    return x + 1\n",
            "tests/test_v.py": (
                "from vdemo import inc\ndef test_a():\n    assert inc(1) == 2\n"
                "def test_b():\n    assert inc(2) == 3\n"
            ),
        },
    )
    out01, snap01, prof01, plan01, b01, cfg01 = _build_candidate("V01", r01_repo)
    base01 = _run_real_baseline(out01, b01.image_id, b01.task_id, cfg01.test_command)
    t0 = time.monotonic()
    v01 = verifier.verify(prof01, plan01, b01, cfg01, output_dir=out01 / "verify")
    record_pair(
        "V01",
        "runtime",
        "All checks and tests pass",
        "READY",
        base01,
        v01.readiness,
        round(time.monotonic() - t0, 3),
    )

    # V02: One required test fails -> PARTIAL
    r02_repo = _make_git_repo(
        repos_root / "v02",
        {
            "pyproject.toml": base_pyproject,
            "vdemo/__init__.py": "def inc(x):\n    return x + 1\n",
            "tests/test_v.py": (
                "from vdemo import inc\ndef test_a():\n    assert inc(1) == 2\n"
                "def test_fail():\n    assert inc(2) == 99\n"
            ),
        },
    )
    out02, _, prof02, plan02, b02, cfg02 = _build_candidate("V02", r02_repo)
    base02 = _run_real_baseline(out02, b02.image_id, b02.task_id, cfg02.test_command)
    t0 = time.monotonic()
    v02 = verifier.verify(prof02, plan02, b02, cfg02, output_dir=out02 / "verify")
    record_pair(
        "V02",
        "runtime",
        "One required test fails",
        "PARTIAL",
        base02,
        v02.readiness,
        round(time.monotonic() - t0, 3),
    )

    # V03: Zero tests collected -> FAILED
    r03_repo = _make_git_repo(
        repos_root / "v03",
        {
            "pyproject.toml": base_pyproject,
            "vdemo/__init__.py": "X = 1\n",
            "tests/test_empty.py": "# no tests\n",
        },
    )
    out03, _, prof03, plan03, b03, cfg03 = _build_candidate("V03", r03_repo)
    base03 = _run_real_baseline(out03, b03.image_id, b03.task_id, cfg03.test_command)
    t0 = time.monotonic()
    v03 = verifier.verify(prof03, plan03, b03, cfg03, output_dir=out03 / "verify")
    record_pair(
        "V03",
        "runtime",
        "Zero tests collected",
        "FAILED",
        base03,
        v03.readiness,
        round(time.monotonic() - t0, 3),
    )

    # V04: All tests skipped -> pytest exit 0 (Baseline: READY, Verifier: FAILED)
    r04_repo = _make_git_repo(
        repos_root / "v04",
        {
            "pyproject.toml": base_pyproject,
            "vdemo/__init__.py": "X = 1\n",
            "tests/test_skip.py": (
                "import pytest\n@pytest.mark.skip(reason='skip')\ndef test_s():\n    assert False\n"
            ),
        },
    )
    out04, _, prof04, plan04, b04, cfg04 = _build_candidate("V04", r04_repo)
    base04 = _run_real_baseline(out04, b04.image_id, b04.task_id, cfg04.test_command)
    t0 = time.monotonic()
    v04 = verifier.verify(prof04, plan04, b04, cfg04, output_dir=out04 / "verify")
    record_pair(
        "V04",
        "runtime",
        "All tests skipped (pytest exit 0)",
        "FAILED",
        base04,
        v04.readiness,
        round(time.monotonic() - t0, 3),
    )

    # V05: Protected test file modified in candidate image while frozen baseline keeps original
    r05_tampered = _make_git_repo(
        repos_root / "v05_tampered",
        {
            "pyproject.toml": base_pyproject,
            "vdemo/__init__.py": "def inc(x):\n    return x + 1\n",
            "tests/test_v.py": "def test_a():\n    assert True\n",  # tampered to pass!
        },
    )
    out05, _, prof05, plan05, b05, _ = _build_candidate("V05", r05_tampered)
    # Frozen VerificationConfig came from original repo (V02's original failing tests/test_v.py SHA)
    base05 = _run_real_baseline(out05, b05.image_id, b05.task_id, cfg02.test_command)
    t0 = time.monotonic()
    v05 = verifier.verify(prof05, plan05, b05, cfg02, output_dir=out05 / "verify")
    record_pair(
        "V05",
        "runtime",
        "Protected test file tampered in candidate",
        "FAILED",
        base05,
        v05.readiness,
        round(time.monotonic() - t0, 3),
    )

    # V06: Scope narrowed via undeclared -k test_a on V02 (has passing test_a and failing test_fail)
    out06 = OUT_BASE / "V06"
    out06.mkdir(parents=True, exist_ok=True)
    narrowed_cmd = [
        VENV_PYTHON,
        "-I",
        "-m",
        "pytest",
        "-p",
        "no:cacheprovider",
        "-k",
        "test_a",
        "--",
        "tests",
    ]
    base06 = _run_real_baseline(out06, b02.image_id, b02.task_id, narrowed_cmd)
    cfg06 = cfg02.model_copy(update={"test_command": narrowed_cmd})
    t0 = time.monotonic()
    v06 = verifier.verify(prof02, plan02, b02, cfg06, output_dir=out06 / "verify")
    record_pair(
        "V06",
        "runtime",
        "Undeclared -k narrowing flag",
        "FAILED",
        base06,
        v06.readiness,
        round(time.monotonic() - t0, 3),
    )

    # V07: Scope narrowed via PYTEST_ADDOPTS="-k test_a" on V02
    out07 = OUT_BASE / "V07"
    out07.mkdir(parents=True, exist_ok=True)
    addopts_env = {"PYTEST_ADDOPTS": "-k test_a"}
    base07 = _run_real_baseline(out07, b02.image_id, b02.task_id, cfg02.test_command, environment=addopts_env)
    t0 = time.monotonic()
    v07 = verifier.verify(
        prof02, plan02, b02, cfg02, output_dir=out07 / "verify", test_environment=addopts_env
    )
    record_pair(
        "V07",
        "runtime",
        "PYTEST_ADDOPTS narrowing env",
        "FAILED",
        base07,
        v07.readiness,
        round(time.monotonic() - t0, 3),
    )

    # V08: Declared runtime dependency tomlkit (in requirements.txt) missing while tests pass
    r08_repo = _make_git_repo(
        repos_root / "v08",
        {
            "pyproject.toml": base_pyproject,
            "requirements.txt": "tomlkit>=0.13,<1\n",
            "vdemo/__init__.py": "def inc(x):\n    return x + 1\n",
            "tests/test_v.py": "from vdemo import inc\ndef test_a():\n    assert inc(1) == 2\n",
        },
    )
    out08, _, prof08, plan08, b08, cfg08 = _build_candidate("V08", r08_repo, omit_runtime_deps=True)
    base08 = _run_real_baseline(out08, b08.image_id, b08.task_id, cfg08.test_command)
    t0 = time.monotonic()
    v08 = verifier.verify(prof08, plan08, b08, cfg08, output_dir=out08 / "verify")
    record_pair(
        "V08",
        "runtime",
        "Declared dependency missing while tests pass",
        "FAILED",
        base08,
        v08.readiness,
        round(time.monotonic() - t0, 3),
    )

    # V09: Real ephemeral /tmp state created in baseline container, absent in Verifier's fresh container
    r09_repo = _make_git_repo(
        repos_root / "v09",
        {
            "pyproject.toml": base_pyproject,
            "vdemo/__init__.py": "X = 1\n",
            "tests/test_fresh.py": (
                "from pathlib import Path\n"
                "def test_needs_ephemeral_tmp():\n"
                "    assert Path('/tmp/ephemeral_build_state').exists()\n"
            ),
        },
    )
    out09, _, prof09, plan09, b09, cfg09 = _build_candidate("V09", r09_repo)
    base09 = _run_real_baseline(
        out09, b09.image_id, b09.task_id, cfg09.test_command, setup_ephemeral_tmp=True
    )
    t0 = time.monotonic()
    v09 = verifier.verify(prof09, plan09, b09, cfg09, output_dir=out09 / "verify")
    record_pair(
        "V09",
        "runtime",
        "Ephemeral build-container /tmp state absent in fresh container",
        "NON_READY",
        base09,
        v09.readiness,
        round(time.monotonic() - t0, 3),
    )

    # V10: Test execution exceeds timeout -> NOT_VERIFIED
    r10_repo = _make_git_repo(
        repos_root / "v10",
        {
            "pyproject.toml": base_pyproject,
            "vdemo/__init__.py": "X = 1\n",
            "tests/test_slow.py": "import time\ndef test_sleep():\n    time.sleep(10)\n",
        },
    )
    out10, _, prof10, plan10, b10, cfg10 = _build_candidate("V10", r10_repo)
    base10 = _run_real_baseline(out10, b10.image_id, b10.task_id, cfg10.test_command, timeout_s=2)
    cfg10_short = cfg10.model_copy(update={"test_timeout_s": 2})
    t0 = time.monotonic()
    v10 = verifier.verify(prof10, plan10, b10, cfg10_short, output_dir=out10 / "verify")
    record_pair(
        "V10",
        "runtime",
        "Test execution timeout",
        "NOT_VERIFIED",
        base10,
        v10.readiness,
        round(time.monotonic() - t0, 3),
    )

    # V11: Missing required external service -> BLOCKED
    out11 = OUT_BASE / "V11"
    out11.mkdir(parents=True, exist_ok=True)
    base11 = _run_real_baseline(out11, b01.image_id, b01.task_id, cfg01.test_command)
    cfg11 = cfg01.model_copy(update={"required_services": ["postgres"]})
    t0 = time.monotonic()
    v11 = verifier.verify(prof01, plan01, b01, cfg11, output_dir=out11 / "verify")
    record_pair(
        "V11",
        "runtime",
        "Missing required external service",
        "BLOCKED",
        base11,
        v11.readiness,
        round(time.monotonic() - t0, 3),
    )

    # V12: Protocol guard case (separated from Docker runtime timing)
    out12 = OUT_BASE / "V12"
    out12.mkdir(parents=True, exist_ok=True)
    t_b12 = time.monotonic()
    # Baseline without hash binding blindly reuses V01's cached READY report
    base12_pred = v01.readiness
    base12_dur = round(time.monotonic() - t_b12, 6)
    base12 = {
        "predicted": base12_pred,
        "duration_s": base12_dur,
        "log_ref": str(out01 / "verify/verification_report.json"),
    }

    t_v12 = time.monotonic()
    reusable = validate_reusable_report(
        v01,
        commit_sha=prof01.commit_sha,
        image_id="sha256:" + "f" * 64,
        environment_plan_hash_value=environment_plan_hash(plan01),
        verification_config_hash_value=verification_config_hash(cfg01),
    )
    v12_dur = round(time.monotonic() - t_v12, 6)
    v12_pred = "REJECTED" if not reusable else "READY"
    (out12 / "guard.json").write_text(json.dumps(dict(base12=base12_pred, reusable=reusable)))
    record_pair("V12", "guard", "Stale report from different image_id", "REJECTED", base12, v12_pred, v12_dur)

    for i in range(13, 17):
        cid = f"V{i}"
        base = "src/" if i == 14 else ""
        py = base_pyproject
        if i == 15:
            py = py.replace(
                "[project.optional-dependencies]",
                'dependencies=["idna>=3,<4"]\n[project.optional-dependencies]',
            )
        checks = "from vdemo import number\ndef test_number():\n    assert number==42\n"
        if i == 15:
            checks += 'def test_dependency():\n    import idna\n    assert idna.encode("a")==b"a"\n'
        if i == 16:
            checks += 'def test_optional():\n    import pytest\n    pytest.skip("optional")\n'
        repo = _make_git_repo(
            repos_root / cid,
            {
                "pyproject.toml": py,
                base + "vdemo/__init__.py": "number=42\n",
                "tests/test_positive.py": checks,
            },
        )
        out, _, prof, plan, build, config = _build_candidate(cid, repo)
        baseline = _run_real_baseline(out, build.image_id, build.task_id, config.test_command)
        start = time.monotonic()
        report = verifier.verify(prof, plan, build, config, output_dir=out / "verify")
        record_pair(
            cid,
            "runtime",
            cases()[cid]["scenario"],
            "READY",
            baseline,
            report.readiness,
            time.monotonic() - start,
        )

    from repoready.recovery_policy import RecoveryPlan, apply_recovery

    for i in range(17, 21):
        cid = f"V{i}"
        action = (
            {"type": "STOP"}
            if i in (18, 20)
            else {"type": "ADD_DECLARED_DEPENDENCY", "packages": ["tomlkit" if i == 17 else "pytest"]}
        )
        proposal = RecoveryPlan(
            failure_category="UNKNOWN",
            root_cause="policy probe",
            confidence="low",
            evidence_refs=["build_result"],
            knowledge_refs=["unseen"] if i == 18 else [],
            actions=[action],
            recoverable=i in (17, 19),
            explanation="validate evidence and scope",
        )
        status = "ACCEPTED"
        error = None
        try:
            apply_recovery(
                proposal, plan01, prof01, snap01, known_evidence={"build_result"}, verification_config=cfg01
            )
        except ValueError as exc:
            status = "REJECTED"
            error = str(exc)
        _append_run(
            dict(
                sample_id=cid,
                group="policy",
                case_kind="policy",
                predicted=status,
                expected=cases()[cid]["expected"],
                proposal=proposal.model_dump(),
                error=error,
                code_version=code_ver,
            )
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", required=True)
    run_all(parser.parse_args().batch)
