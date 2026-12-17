"""Resumable Benchmark Runner for RepoReady-Bench v1.1 (Experiment 1)."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import shutil
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path

from benchmarks.records import (
    TRANSIENT_ERROR_CLASSES,
    allocate_attempt_dir,
    can_afford_batch,
    classify_error_class,
    load_config,
    run_identity,
    select_attempts,
    summarize_budget,
)
from repoready.analyst import analyze_static
from repoready.builder import build_environment
from repoready.environment import BuildResult, EnvironmentPlan
from repoready.model_config import load_model_environment
from repoready.pipeline import repoready_git_version
from repoready.planner import plan_environment
from repoready.recovery import RecoveryLimits, run_recovery
from repoready.repository import RepositoryLoader, RepositorySnapshot
from repoready.retrieval import KnowledgeRetriever
from repoready.runtime import AgentRuntime, ModelConfig, RuntimeLimits
from repoready.schemas import RepositoryProfile, VerificationConfig
from repoready.verifier import (
    IndependentVerifier,
    build_verification_config,
    environment_plan_hash,
    verification_config_hash,
)

ROOT = Path("/home/shelcon/Code/RepoReady")
BENCH_ROOT = ROOT / "benchmarks"
RUNS_JSONL = BENCH_ROOT / "results/runs.jsonl"
DEFAULT_CONFIG = BENCH_ROOT / "configs/v1.1.json"


def _runner_code_version() -> str:
    """Return git HEAD SHA + '-dirty' only if non-result tracked/untracked files are modified."""
    rr_commit, _ = repoready_git_version()
    res = subprocess.run(
        ["git", "status", "--porcelain", "--", ".", ":!benchmarks/results"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    dirty = bool(res.stdout.strip()) if res.returncode == 0 else False
    return f"{rr_commit or 'uncommitted'}{'-dirty' if dirty else ''}"


def _ensure_git_proxy() -> None:
    if os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy"):
        return
    res = subprocess.run(
        ["git", "config", "--get", "http.proxy"], capture_output=True, text=True, check=False
    )
    if res.returncode == 0 and res.stdout.strip():
        os.environ["HTTPS_PROXY"] = res.stdout.strip()
        os.environ["HTTP_PROXY"] = res.stdout.strip()


def _load_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _append_run(record: dict) -> None:
    RUNS_JSONL.parent.mkdir(parents=True, exist_ok=True)
    with RUNS_JSONL.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, ensure_ascii=False) + "\n")


def _initial_artifact_id(protocol_version: str, cfg_digest: str, sample_id: str, commit_sha: str) -> str:
    raw = f"{protocol_version}:{cfg_digest}:{sample_id}:{commit_sha}".encode()
    return hashlib.sha256(raw).hexdigest()[:12]


def _load_or_run_initial_build(
    cfg: dict,
    cfg_digest: str,
    experiment: str,
    sample_id: str,
    source: str,
    ref: str,
    *,
    plan_override: dict | None = None,
    initial_network: bool = True,
    disable_cache: bool = False,
    install_timeout: float = 300.0,
    project_build_timeout: float = 180.0,
) -> tuple[
    Path,
    str,
    RepositorySnapshot,
    RepositoryProfile,
    EnvironmentPlan,
    BuildResult,
    VerificationConfig,
    dict,
    bool,
]:
    """Run or reuse immutable shared initial build artifact, returning stage timings and reused flag."""
    pv = cfg["protocol_version"]
    art_id = _initial_artifact_id(pv, cfg_digest, sample_id, ref)
    init_dir = BENCH_ROOT / "results/raw" / pv / experiment / sample_id / "initial_build" / art_id

    if (
        (init_dir / "initial_meta.json").is_file()
        and (init_dir / "repository_profile.json").is_file()
        and (init_dir / "environment_plan.json").is_file()
        and (init_dir / "build_result.json").is_file()
        and (init_dir / "verification_config.json").is_file()
        and (init_dir / "source_manifest.json").is_file()
    ):
        meta = json.loads((init_dir / "initial_meta.json").read_text(encoding="utf-8"))
        profile = RepositoryProfile.model_validate_json((init_dir / "repository_profile.json").read_text())
        plan = EnvironmentPlan.model_validate_json((init_dir / "environment_plan.json").read_text())
        result = BuildResult.model_validate_json((init_dir / "build_result.json").read_text())
        v_cfg = VerificationConfig.model_validate_json((init_dir / "verification_config.json").read_text())
        # Strict binding checks before reuse
        if (
            meta.get("artifact_id") == art_id
            and meta.get("commit_sha") == profile.commit_sha
            and meta.get("plan_hash") == environment_plan_hash(plan)
            and meta.get("vcfg_hash") == verification_config_hash(v_cfg)
        ):
            manifest_raw = json.loads((init_dir / "source_manifest.json").read_text())
            files = tuple(manifest_raw.keys()) if isinstance(manifest_raw, dict) else tuple(manifest_raw)
            snapshot = RepositorySnapshot(
                Path(profile.work_dir),
                profile.repository_source,
                profile.repository_url,
                profile.commit_sha,
                profile.requested_ref,
                files,
            )
            return (
                init_dir,
                art_id,
                snapshot,
                profile,
                plan,
                result,
                v_cfg,
                meta.get("stage_durations_s", {}),
                True,
            )

    # Allocate fresh immutable initial build dir if partial dir exists
    if init_dir.exists():
        art_id = f"{art_id}-{int(time.time())}"
        init_dir = BENCH_ROOT / "results/raw" / pv / experiment / sample_id / "initial_build" / art_id
    init_dir.mkdir(parents=True, exist_ok=False)

    stage_durs: dict[str, float] = {}
    t0 = time.monotonic()
    roots = [Path(source).resolve().parent] if "://" not in source else None
    try:
        snapshot = RepositoryLoader(init_dir / "snapshots", allowed_roots=roots, timeout=90).load(source, ref)
    except Exception:
        shutil.rmtree(init_dir, ignore_errors=True)
        raise
    stage_durs["clone"] = round(time.monotonic() - t0, 3)

    t0 = time.monotonic()
    profile = analyze_static(snapshot)
    stage_durs["analyze"] = round(time.monotonic() - t0, 3)

    t0 = time.monotonic()
    plan = plan_environment(profile, snapshot, None)
    plan.pip_index_url = cfg["download"]["pip_index_url"]
    cache_path = ROOT / cfg["download"]["pip_cache_dir"]
    if not disable_cache and cache_path.is_dir():
        plan.pip_cache_dir = str(cache_path.resolve())
    else:
        plan.pip_cache_dir = None
    if plan_override:
        for key, value in plan_override.items():
            setattr(plan, key, value)
    v_cfg = build_verification_config(profile, plan, snapshot, test_timeout_s=cfg["exp1"]["verify_timeout_s"])
    stage_durs["plan"] = round(time.monotonic() - t0, 3)

    t0 = time.monotonic()
    result = build_environment(
        profile,
        snapshot,
        plan,
        init_dir,
        network=initial_network,
        timeout=install_timeout,
        smoke_timeout=cfg["exp1"]["smoke_timeout_s"],
        install_timeout=install_timeout,
        project_build_timeout=project_build_timeout,
        verification_config=v_cfg,
    )
    stage_durs["initial_build"] = round(time.monotonic() - t0, 3)

    if not (init_dir / "source_manifest.json").is_file():
        (init_dir / "source_manifest.json").write_text(json.dumps(list(snapshot.files)), encoding="utf-8")
    if not (init_dir / "build_result.json").is_file():
        (init_dir / "build_result.json").write_text(result.model_dump_json(indent=2), encoding="utf-8")

    meta = {
        "artifact_id": art_id,
        "protocol_version": pv,
        "config_digest": cfg_digest,
        "sample_id": sample_id,
        "commit_sha": profile.commit_sha,
        "plan_hash": environment_plan_hash(plan),
        "vcfg_hash": verification_config_hash(v_cfg),
        "image_id": result.image_id,
        "stage_durations_s": stage_durs,
    }
    (init_dir / "initial_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return init_dir, art_id, snapshot, profile, plan, result, v_cfg, stage_durs, False


def _run_once(
    cfg: dict,
    cfg_digest: str,
    experiment: str,
    sample: dict,
    group: str,
    repeat: int,
    *,
    model_override: str | None = None,
    fixture_index: dict | None = None,
) -> dict:
    pv = cfg["protocol_version"]
    dv = cfg["data_version"]
    sample_id = sample["sample_id"]
    code_version = _runner_code_version()

    model_cfg = cfg["main_model"]
    eff_model = None if group == "rule_based" else (model_override or model_cfg["model_name"])
    prompt_ver = None if group == "rule_based" else model_cfg["prompt_version"]
    api_host = None if group == "rule_based" else model_cfg["api_host"]

    exp1_cfg = cfg["exp1"]
    if experiment == "exp1_fixtures":
        info = (fixture_index or {})[sample_id]
        source = info["path"]
        ref = info["commit_sha"]
        plan_override = info.get("plan_override")
        initial_network = bool(info.get("initial_network", True))
        disable_cache = bool(info.get("disable_cache", False))
        install_timeout = float(exp1_cfg["fixture_install_timeout_s"])
        proj_timeout = float(exp1_cfg["fixture_project_build_timeout_s"])
    elif experiment == "exp1_control":
        source = sample["url"]
        ref = sample["commit_sha"]
        plan_override = None
        initial_network = True
        disable_cache = False
        install_timeout = float(exp1_cfg["control_install_timeout_s"])
        proj_timeout = float(exp1_cfg["control_project_build_timeout_s"])
    else:
        source = sample["url"]
        ref = sample["commit_sha"]
        plan_override = None
        initial_network = True
        disable_cache = False
        install_timeout = float(exp1_cfg["envbench_install_timeout_s"])
        proj_timeout = float(exp1_cfg["envbench_project_build_timeout_s"])

    attempt_base = BENCH_ROOT / "results/raw" / pv / experiment / sample_id / group / f"r{repeat}"
    run_dir, attempt_num = allocate_attempt_dir(attempt_base)
    started_iso = datetime.now(UTC).isoformat()

    common = {
        "protocol_version": pv,
        "config_digest": cfg_digest,
        "code_version": code_version,
        "data_version": dv,
        "experiment": experiment,
        "sample_id": sample_id,
        "repository": sample.get("repository", sample.get("category", sample_id)),
        "split": sample.get("split", "test"),
        "expected": sample.get("expected"),
        "group": group,
        "model": eff_model,
        "api_host": api_host,
        "prompt_version": prompt_ver,
        "repeat": repeat,
        "attempt": attempt_num,
        "started_at": started_iso,
        "run_dir": str(run_dir),
    }

    try:
        (
            init_dir,
            art_id,
            snapshot,
            profile,
            plan,
            init_result,
            v_cfg,
            init_stages,
            reused_init,
        ) = _load_or_run_initial_build(
            cfg,
            cfg_digest,
            experiment,
            sample_id,
            source,
            ref,
            plan_override=plan_override,
            initial_network=initial_network,
            disable_cache=disable_cache,
            install_timeout=install_timeout,
            project_build_timeout=proj_timeout,
        )
    except Exception as exc:
        status, err_cls = classify_error_class(str(exc))
        rec = {
            **common,
            "timestamp": datetime.now(UTC).isoformat(),
            "status": status,
            "error_class": err_cls,
            "initial_artifact_id": None,
            "initial_build_status": "ERROR",
            "recovery_status": None,
            "readiness": "NOT_VERIFIED",
            "runnable": False,
            "rebuilds": 0,
            "termination_reason": err_cls,
            "error": str(exc),
            "stage_durations_s": {},
            "recovery_duration_s": 0.0,
            "duration_s": 0.0,
            "model_calls": 0,
            "tool_calls": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
        }
        _append_run(rec)
        return rec

    final_plan = plan
    final_build = init_result
    rec_status = "INITIAL_SUCCESS" if init_result.status == "SUCCESS" else "NOT_RECOVERED"
    rebuilds = 0
    term_reason = "BUILD_SUCCESS" if init_result.status == "SUCCESS" else init_result.failure_stage
    model_calls = 0
    tool_calls = 0
    prompt_tokens: int | None = 0
    completion_tokens: int | None = 0
    rec_dur = 0.0

    if init_result.status != "SUCCESS":
        runtime = None
        if group in {"agent", "agent_rag"}:
            key = os.environ.get("OPENAI_API_KEY")
            if not key or not eff_model:
                raise ValueError("LLM recovery requires OPENAI_API_KEY and model")
            runtime = AgentRuntime(
                ModelConfig(
                    eff_model,
                    key,
                    os.environ.get("OPENAI_BASE_URL"),
                    exp1_cfg["round_timeout_s"],
                    False,
                    temperature=model_cfg["temperature"],
                ),
                RuntimeLimits(
                    max_model_calls=exp1_cfg["round_max_model_calls"],
                    max_tool_calls=exp1_cfg["round_max_tool_calls"],
                    timeout=exp1_cfg["round_timeout_s"],
                    max_context_tokens=model_cfg["max_context_tokens"],
                    max_output_tokens=model_cfg["max_output_tokens"],
                ),
            )
        t_rec = time.monotonic()
        rec_report = run_recovery(
            profile,
            snapshot,
            plan,
            run_dir / "recovery",
            mode=group,
            runtime=runtime,
            retriever=KnowledgeRetriever(python_version=plan.python_version, platform="linux")
            if group == "agent_rag"
            else None,
            limits=RecoveryLimits(
                max_rebuilds=exp1_cfg["max_rebuilds"],
                total_timeout=exp1_cfg["recovery_total_timeout_s"],
                max_model_calls=exp1_cfg["total_max_model_calls"],
                max_tool_calls=exp1_cfg["total_max_tool_calls"],
            ),
            initial_result=init_result,
            initial_artifact=init_dir,
            network=True,
            build_timeout=install_timeout,
            smoke_timeout=exp1_cfg["smoke_timeout_s"],
            install_timeout=install_timeout,
            project_build_timeout=proj_timeout,
            verification_config=v_cfg,
        )
        rec_dur = round(time.monotonic() - t_rec, 3)
        rec_status = rec_report.get("status")
        rebuilds = int(rec_report.get("rebuilds", 0))
        term_reason = rec_report.get("termination_reason")
        model_calls = int(rec_report.get("model_calls", 0))
        tool_calls = int(rec_report.get("tool_calls", 0))
        prompt_tokens = rec_report.get("prompt_tokens")
        completion_tokens = rec_report.get("completion_tokens")
        art = (
            Path(rec_report["final_artifact"]) if rec_report.get("final_artifact") else (run_dir / "recovery")
        )
        if (art / "build_result.json").is_file():
            final_build = BuildResult.model_validate_json((art / "build_result.json").read_text())
        if (art / "environment_plan.json").is_file():
            final_plan = EnvironmentPlan.model_validate_json((art / "environment_plan.json").read_text())
    else:
        prompt_tokens = 0
        completion_tokens = 0

    readiness = "NOT_VERIFIED"
    test_summary = {}
    ver_dur = 0.0
    if final_build.status == "SUCCESS" and final_build.image_id:
        t_ver = time.monotonic()
        v_report = IndependentVerifier().verify(
            profile,
            final_plan,
            final_build,
            v_cfg,
            output_dir=run_dir / "verify",
        )
        ver_dur = round(time.monotonic() - t_ver, 3)
        readiness = v_report.readiness
        test_summary = v_report.test_summary

    stage_durs = {
        **init_stages,
        "initial_reused": reused_init,
        "recovery": rec_dur,
        "verification": ver_dur,
    }
    record = {
        **common,
        "commit_sha": profile.commit_sha,
        "initial_artifact_id": art_id,
        "image_id": final_build.image_id,
        "verification_config_hash": verification_config_hash(v_cfg),
        "timestamp": datetime.now(UTC).isoformat(),
        "status": "COMPLETED",
        "error_class": None,
        "initial_build_status": init_result.status,
        "initial_failure_stage": init_result.failure_stage,
        "recovery_status": rec_status,
        "readiness": readiness,
        "runnable": readiness in {"READY", "PARTIAL"},
        "false_recovery": rec_status == "RECOVERED" and readiness in {"FAILED", "NOT_VERIFIED"},
        "rebuilds": rebuilds,
        "termination_reason": term_reason,
        "model_calls": model_calls,
        "tool_calls": tool_calls,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "test_summary": {
            k: test_summary.get(k) for k in ("collected", "passed", "failures", "errors", "skipped")
        },
        "stage_durations_s": stage_durs,
        "recovery_duration_s": rec_dur,
        "duration_s": round(rec_dur + ver_dur, 3),
    }
    _append_run(record)
    return record


def main():
    load_model_environment()
    _ensure_git_proxy()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument(
        "--experiment", choices=["exp1_fixtures", "exp1_control", "exp1_envbench"], required=True
    )
    parser.add_argument(
        "--groups", nargs="+", choices=["rule_based", "agent", "agent_rag"], default=["rule_based"]
    )
    parser.add_argument("--split", choices=["dev", "test", "all"], default="test")
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--model", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--rotate-seed", type=int, default=20261211)
    parser.add_argument("--est-tokens-per-llm-run", type=int, default=50000)
    args = parser.parse_args()

    cfg, cfg_digest = load_config(args.config)
    if cfg["protocol_version"] != "v1.1":
        parser.error("Legacy runner only accepts v1.1. Formal v2 runs are disabled.")
    if cfg.get("download", {}).get("apt_mirror"):
        os.environ.setdefault("REPOREADY_APT_MIRROR", cfg["download"]["apt_mirror"])
    pv = cfg["protocol_version"]
    max_retries = int(cfg["exp1"]["max_infra_retries"])

    fixture_index = None
    if args.experiment == "exp1_fixtures":
        from benchmarks.fixtures.build_fixtures import build_all

        fixture_index = build_all()
        samples = _load_jsonl(BENCH_ROOT / "datasets/fixtures/manifest.jsonl")
    elif args.experiment == "exp1_control":
        samples = _load_jsonl(BENCH_ROOT / "datasets/control/manifest.jsonl")
    else:
        samples = _load_jsonl(BENCH_ROOT / "datasets/envbench_python/manifest.jsonl")
        if args.split != "all":
            samples = [s for s in samples if s.get("split") == args.split]

    if args.limit is not None:
        samples = samples[: args.limit]

    rng = random.Random(args.rotate_seed)
    code_version = _runner_code_version()

    for sample in samples:
        sid = sample["sample_id"]
        group_order = list(args.groups)
        if len(group_order) > 1:
            rng.shuffle(group_order)
        for grp in group_order:
            all_runs = _load_jsonl(RUNS_JSONL)
            selected = select_attempts(
                all_runs, protocol_version=pv, config_digest_filter=cfg_digest, max_infra_retries=max_retries
            )
            eff_model = None if grp == "rule_based" else (args.model or cfg["main_model"]["model_name"])
            prompt_ver = None if grp == "rule_based" else cfg["main_model"]["prompt_version"]
            probe_id = run_identity(
                {
                    "protocol_version": pv,
                    "config_digest": cfg_digest,
                    "code_version": code_version,
                    "data_version": cfg["data_version"],
                    "experiment": args.experiment,
                    "sample_id": sid,
                    "group": grp,
                    "model": eff_model,
                    "prompt_version": prompt_ver,
                    "repeat": args.repeat,
                }
            )
            existing = [r for r in selected if run_identity(r) == probe_id]
            if existing:
                cur = existing[0]
                if (
                    cur.get("status") in {"COMPLETED", "BENCHMARK_ERROR"}
                    or cur.get("attempt", 1) > max_retries
                ):
                    print(f"[SKIP] {sid} | {grp} (status={cur.get('status')}, attempt={cur.get('attempt')})")
                    continue
                if cur.get("error_class") not in TRANSIENT_ERROR_CLASSES:
                    print(f"[SKIP] {sid} | {grp} (non-transient {cur.get('error_class')})")
                    continue

            if grp in {"agent", "agent_rag"}:
                bcfg = cfg["budget"]
                bsum = summarize_budget(
                    all_runs,
                    max_paid_tokens=bcfg["paid_cap_tokens"],
                    extra_historical_tokens=int(bcfg.get("extra_historical_tokens", 0)),
                    acknowledged_unknown_run_dirs=set(bcfg.get("acknowledged_unknown_run_dirs", [])),
                )
                ok, reason = can_afford_batch(args.est_tokens_per_llm_run, bsum)
                if not ok:
                    print(f"[BUDGET STOP] {reason}")
                    return

            print(f"[RUN] {args.experiment} | {sid} | {grp} | r{args.repeat}")
            rec = _run_once(
                cfg,
                cfg_digest,
                args.experiment,
                sample,
                grp,
                args.repeat,
                model_override=args.model,
                fixture_index=fixture_index,
            )
            print(
                f"  -> status={rec['status']} init={rec.get('initial_build_status')} "
                f"rec={rec.get('recovery_status')} readiness={rec.get('readiness')} "
                f"rec_s={rec.get('recovery_duration_s')}s "
                f"tok=({rec.get('prompt_tokens')},{rec.get('completion_tokens')})"
            )


if __name__ == "__main__":
    main()
